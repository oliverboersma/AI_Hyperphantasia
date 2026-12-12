"""Step 19b of docs/REVIEW_PLAN.md: the part of x's token that is x's position.

Step 19 found that at layer 8 the whole residual stream at x's token in the question carries most
of the base-to-source difference (0.87 for the report, 0.78 for the behaviour). This script asks
which part of it does.

  1. Finer scan. The whole residual at x's token, patched at layers SCAN (default 5 to 11; fresh
     name-swap pairs, position_map.py). L* is the layer with the largest mean of F over the two questions.
  2. A subspace. Residuals at x's token for puzzles with x at each rank (prefix "... Question: Is
     x"), 1000 to fit and 500 held out. The mean residual for each rank; U4 the orthonormal basis
     of the five means minus their average (4 dimensions, ordered by singular value), U1 and U2
     its first one and two directions. Held-out accuracy of the nearest rank mean within U4.
  3. Patch only a subspace at x's token at layer L*: h_base + (h_source - h_base) U U^T, for U1, U2,
     U4, a random 4-dimensional subspace, and the whole residual. F as in position_map.py.

    python experiments/lm/position_subspace.py OUT.npz
MODEL as in position_map.py (default Phi-4-mini-instruct).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

# Layers of the finer scan, "LO,HI" inclusive: 5 to 11 for Phi-4-mini (step 19b); for another model
# L - 3 to L + 3 around the layer L where step 19's map peaks at x's token (step 22b).
_LO, _HI = (int(v) for v in os.environ.get("SCAN", "5,11").split(","))
SCAN = list(range(_LO, _HI + 1))
N_SCAN, N_FIT, N_TEST, N_PATCH = (8, 40, 20, 8) if os.environ.get("SMOKE") else (200, 1000, 500, 200)


class Stop(Exception):
    pass


def x_residuals(P, rng, n, names, layers):
    """Residuals at x's question token at each layer, and x's rank, for n random puzzles."""
    tok, torch = P.m.tok, P.torch
    feats, ranks = [], []
    for i in range(0, n, PM.BATCH):
        items = []
        for _ in range(min(PM.BATCH, n - i)):
            order = [str(v) for v in rng.choice(names, T.N, replace=False)]
            shown = [int(j) for j in rng.permutation(T.N - 1)]
            a = int(rng.integers(T.N))
            items.append((T.text(T.Puzzle(order, shown), T.report_q(order[a], int(rng.integers(T.N)))), order[a], a))
        sites = [PM.sites(tok, c, x) for c, x, _ in items]
        enc = tok([PM.chat(tok, c) for c, _, _ in items], return_tensors="pt", padding=True, add_special_tokens=False)
        width = enc["input_ids"].shape[1]
        cols = torch.tensor([width - len(ids) + pos["x"][0] for ids, pos in sites])
        rows = torch.arange(len(items))
        got = {}

        def rec(L):
            def f(mod, inp, out):
                got[L] = (out[0] if isinstance(out, tuple) else out)[rows, cols].float().numpy()
                if L == max(layers):
                    raise Stop
            return f
        handles = [P.layers[L].register_forward_hook(rec(L)) for L in layers]
        try:
            with torch.no_grad():
                P.m.model(**enc, logits_to_keep=1)
        except Stop:
            pass
        finally:
            for h in handles:
                h.remove()
        feats.append(np.stack([got[L] for L in layers], 1))
        ranks += [a for _, _, a in items]
    return np.concatenate(feats), np.array(ranks)


def fit(X, y):
    means = np.stack([X[y == r].mean(0) for r in range(T.N)])
    _, s, vt = np.linalg.svd(means - means.mean(0), full_matrices=False)
    return means, vt[:T.N - 1].T, s[:T.N - 1]


def decode(X, means, U):
    d = ((X @ U)[:, None, :] - (means @ U)[None]) ** 2
    return d.sum(-1).argmin(1)


def patch_sub(P, store, L, rows, cols, proj):
    def f(mod, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        hb = h[rows, cols].float()
        h[rows, cols] = (hb + (store[L][rows, cols].float() - hb) @ proj).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f


def main(path):
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    t0 = time.time()

    # 1. Finer scan of the whole residual at x's token.
    P.which = SCAN
    items = PM.make_pairs(np.random.default_rng(190), N_SCAN, names)
    lb, ls, lp = [], [], []
    for i in range(0, N_SCAN, PM.BATCH):
        b, s, p = P.batch(items[i:i + PM.BATCH], groups=["x"])
        lb.append(b), ls.append(s), lp.append(p[:, 0])
    scan = dict(kind=np.array([it["kind"] for it in items]), ans_s=np.array([it["ans_s"] for it in items]),
                l_base=np.concatenate(lb), l_src=np.concatenate(ls), l_patched=np.concatenate(lp, -1))
    sgn = np.where(scan["ans_s"] == 1, 1.0, -1.0)
    F = {k: [(sgn * (scan["l_patched"][li] - scan["l_base"]))[scan["kind"] == k].mean()
             / (sgn * (scan["l_src"] - scan["l_base"]))[scan["kind"] == k].mean() for li in range(len(SCAN))]
         for k in PM.KINDS}
    best = SCAN[int(np.argmax(np.mean([F[k] for k in PM.KINDS], 0)))]
    print(f"1. done, {time.time() - t0:.0f}s; L* = {best}", flush=True)

    # 2. Residuals at x's token, by x's rank.
    X, y = x_residuals(P, np.random.default_rng(191), N_FIT + N_TEST, names, SCAN)
    acc = []
    for li in range(len(SCAN)):
        means, U, _ = fit(X[:N_FIT, li], y[:N_FIT])
        acc.append((decode(X[N_FIT:, li], means, U) == y[N_FIT:]).mean())
    li = SCAN.index(best)
    means, U4, sv = fit(X[:N_FIT, li], y[:N_FIT])
    print(f"2. done, {time.time() - t0:.0f}s", flush=True)

    # 3. Patch subspaces at x's token at L*.
    d = U4.shape[0]
    rnd = np.linalg.qr(np.random.default_rng(192).normal(size=(d, T.N - 1)))[0]
    projs = {"U1": U4[:, :1], "U2": U4[:, :2], "U4": U4, "random4": rnd}
    projs = {k: torch.tensor(v @ v.T, dtype=torch.float32) for k, v in projs.items()}
    names_p = list(projs) + ["whole"]
    items = PM.make_pairs(np.random.default_rng(193), N_PATCH, names)
    P.which = [best]
    lb, ls, lp = [], [], []
    for i in range(0, N_PATCH, PM.BATCH):
        chunk = items[i:i + PM.BATCH]
        base = [PM.sites(tok, it["base"], it["x"]) for it in chunk]
        enc_b = tok([PM.chat(tok, it["base"]) for it in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        enc_s = tok([PM.chat(tok, it["src"]) for it in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        assert enc_b["input_ids"].shape == enc_s["input_ids"].shape
        width = enc_b["input_ids"].shape[1]
        rows = torch.arange(len(chunk))
        cols = torch.tensor([width - len(ids) + pos["x"][0] for ids, pos in base])
        s, store = P.record(enc_s)
        b = P.forward(enc_b)
        out = np.zeros((len(names_p), len(chunk)))
        for j, k in enumerate(names_p):
            hook = P.patch(store, best, rows, cols) if k == "whole" else patch_sub(P, store, best, rows, cols, projs[k])
            out[j] = P.forward(enc_b, [(best, hook)])
        lb.append(b), ls.append(s), lp.append(out)
    print(f"3. done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, scan_layers=np.array(SCAN), best=best,
             scan_kind=scan["kind"], scan_ans_s=scan["ans_s"], scan_l_base=scan["l_base"],
             scan_l_src=scan["l_src"], scan_l_patched=scan["l_patched"], acc=np.array(acc), sv=sv,
             conf=np.array([[((decode(X[N_FIT:, li], means, U4) == r) & (y[N_FIT:] == c)).sum()
                             for r in range(T.N)] for c in range(T.N)]),
             sub_names=np.array(names_p), kind=np.array([it["kind"] for it in items]),
             ans_s=np.array([it["ans_s"] for it in items]), l_base=np.concatenate(lb),
             l_src=np.concatenate(ls), l_patched=np.concatenate(lp, -1))


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    print(f"model {f['model']}")
    print("\n1. The whole residual at x's token, by layer: F [95% interval]")
    sgn = np.where(f["scan_ans_s"] == 1, 1.0, -1.0)
    for k in PM.KINDS:
        m = f["scan_kind"] == k
        tot = (sgn * (f["scan_l_src"] - f["scan_l_base"]))[m]
        row = []
        for li, L in enumerate(f["scan_layers"]):
            v, (lo, hi) = PM.share((sgn * (f["scan_l_patched"][li] - f["scan_l_base"]))[m], tot, rng)
            row.append(f"{L}: {v:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {k:<10} " + "   ".join(row))
    print(f"  L* = {int(f['best'])}")
    print("\n2. x's rank from the residual at x's token, nearest rank mean in the 4-d subspace, held out")
    print("  " + "   ".join(f"layer {L}: {a:.2f}" for L, a in zip(f["scan_layers"], f["acc"])) + "   (chance 0.20)")
    print(f"  at L*: singular values of the rank means {np.round(f['sv'], 1)}")
    print("  confusion at L* (rows: true rank, columns: decoded)")
    for r, row in enumerate(f["conf"]):
        print(f"    {r}  " + " ".join(f"{v:4d}" for v in row))
    print(f"\n3. Patching at x's token at layer {int(f['best'])}: F [95% interval]")
    sgn = np.where(f["ans_s"] == 1, 1.0, -1.0)
    for k in PM.KINDS:
        m = f["kind"] == k
        tot = (sgn * (f["l_src"] - f["l_base"]))[m]
        row = []
        for j, nm in enumerate(f["sub_names"]):
            v, (lo, hi) = PM.share((sgn * (f["l_patched"][j] - f["l_base"]))[m], tot, rng)
            row.append(f"{nm}: {v:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {k:<10} " + "   ".join(row))


if __name__ == "__main__":
    if sys.argv[1] == "analyse":
        analyse(sys.argv[2])
    else:
        main(sys.argv[1])
