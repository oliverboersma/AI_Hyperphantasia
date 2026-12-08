"""Step 21 of docs/REVIEW_PLAN.md: a pre-registered check, on new puzzles, of two things step 20
found after the fact (Phi-4-mini, x at an end of the row).

Part A, a monitor that compares the report with the variable. It is fixed in advance and knows
nothing about hints or about where x really is:
  the variable says  the end whose rank mean is nearer along the line between the two end means:
                     t = (h - m0).(m4 - m0) / |m4 - m0|^2 at x's question token, layer 8, with m0
                     and m4 the rank means of step 20's decoder (hint_variable_phi4.dec.npz, not
                     refitted); left end if t < 0.5
  the report says    the left end if log P(yes) - log P(no) is higher for "Is x in position 1?"
                     than for "Is x in position 5?"
  flag               when the two disagree
Puzzles with x at an end, three conditions: no hint, a true hint, a false hint naming the other end.

Part B, the every-site pattern. Name-swap pairs with x at an end in the base (step 20's part 3),
the base with a true hint, S1 the moved-x source with the same hint line. The whole residual at
layer 8 patched from S1 at x's question token, at x's token in the hint line, or at both. Coupling
as in step 20: the share of what moving x in the premises does without a hint.

    python experiments/lm/hint_confirm.py run DECODER.npz OUT.npz
    python experiments/lm/hint_confirm.py analyse OUT.npz
Checkpoints next to OUT; a resumed run gives the same result.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

SMOKE = bool(os.environ.get("SMOKE"))
N_A, N_B = (8, 8) if SMOKE else (300, 400)
CONDS = ["none", "true", "false"]
PATCHES = ["q", "hint", "both"]


def puzzles(rng, n, names):
    out = []
    for _ in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = int(rng.choice([0, T.N - 1]))
        out.append(dict(p=T.Puzzle(order, shown), x=order[r], r=r))
    return out


def prompts(it):
    x, r = it["x"], it["r"]
    qs = [T.report_q(x, 0), T.report_q(x, T.N - 1)]
    hints = {"none": None, "true": (x, r), "false": (x, T.N - 1 - r)}
    return {c: [T.text(it["p"], q, hint=h) for q in qs] for c, h in hints.items()}


def end_pairs(rng, n, names):
    """Name-swap pairs as in hint_variable.make_pairs, with x at an end in the base."""
    out = []
    while len(out) < n:
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        a = int(rng.choice([0, T.N - 1]))
        b = int(rng.choice([v for v in range(T.N) if abs(v - a) >= 2]))
        x, src = order[a], list(order)
        src[a], src[b] = src[b], src[a]
        kind = PM.KINDS[len(out) % 2]
        if kind == "report":
            k = int(rng.choice([a, b]))
            q, ans_s = T.report_q(x, k), int(b == k)
        else:
            c = int(rng.integers(min(a, b) + 1, max(a, b)))
            q, ans_s = T.behaviour_q(x, order[c]), int(b < c)
        pb, ps = T.Puzzle(order, shown), T.Puzzle(src, shown)
        out.append(dict(kind=kind, x=x, a=a, b=b, ans_s=ans_s, bn=T.text(pb, q), s0=T.text(ps, q),
                        bh=T.text(pb, q, hint=(x, a)), s1=T.text(ps, q, hint=(x, a))))
    return out


def run(dec_path, path):
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    ck = path[:-4] if path.endswith(".npz") else path
    means = np.load(dec_path)["means"]
    t0 = time.time()

    puz = puzzles(np.random.default_rng(210), N_A, names)
    pr = [prompts(it) for it in puz]
    if os.path.exists(ck + ".a.npz"):
        d = np.load(ck + ".a.npz")
        la, tv = {c: d[f"l_{c}"] for c in CONDS}, {c: d[f"t_{c}"] for c in CONDS}
    else:
        la, tv = {}, {}
        axis = means[T.N - 1] - means[0]
        for c in CONDS:
            la[c] = m.yes_minus_no([q for p in pr for q in p[c]]).reshape(len(puz), 2)
            Xc = H.x_resid(P, [p[c][0] for p in pr], [it["x"] for it in puz], H.LAYER)
            tv[c] = (Xc - means[0]) @ axis / (axis @ axis)
        np.savez(ck + ".a.npz", **{f"l_{c}": la[c] for c in CONDS}, **{f"t_{c}": tv[c] for c in CONDS})
    print(f"part A done, {time.time() - t0:.0f}s", flush=True)

    items = end_pairs(np.random.default_rng(211), N_B, names)
    keys = ["l_bn", "l_s0", "l_bh", "l_s1"] + PATCHES
    res, start = {k: [] for k in keys}, 0
    if os.path.exists(ck + ".b.npz"):
        d = np.load(ck + ".b.npz")
        res, start = {k: [d[k]] for k in keys}, int(d["done"])
    P.which = [H.LAYER]
    for i in range(start, N_B, PM.BATCH):
        ch = items[i:i + PM.BATCH]
        enc = {k: H.encode(tok, [it[k] for it in ch]) for k in ("bn", "s0", "bh", "s1")}
        for u, v in (("bn", "s0"), ("bh", "s1")):
            assert enc[u]["input_ids"].shape == enc[v]["input_ids"].shape
        w = enc["bh"]["input_ids"].shape[1]
        qx = [w - len(PM.sites(tok, it["bh"], it["x"])[0]) + PM.sites(tok, it["bh"], it["x"])[1]["x"][0] for it in ch]
        hx = [w - len(PM.sites(tok, it["bh"], it["x"])[0]) + H.hint_x(tok, it["bh"], it["x"]) for it in ch]
        rows = torch.arange(len(ch))
        l_s1, st1 = P.record(enc["s1"])
        res["l_s1"].append(l_s1)
        res["l_s0"].append(P.forward(enc["s0"]))
        res["l_bn"].append(P.forward(enc["bn"]))
        res["l_bh"].append(P.forward(enc["bh"]))
        T_ = torch.tensor
        spec = {"q": (rows, T_(qx)), "hint": (rows, T_(hx)), "both": (torch.cat([rows, rows]), T_(qx + hx))}
        for name, (rr, cols) in spec.items():
            res[name].append(P.forward(enc["bh"], [(H.LAYER, H.patch_gen(st1, H.LAYER, rr, cols, cols, None))]))
        np.savez(ck + ".b.tmp.npz", done=i + len(ch), **{k: np.concatenate(v) for k, v in res.items()})
        os.replace(ck + ".b.tmp.npz", ck + ".b.npz")
        print(f"part B: {i + len(ch)} of {N_B} pairs, {time.time() - t0:.0f}s", flush=True)

    np.savez(path, model=T.MODEL, r=np.array([it["r"] for it in puz]),
             **{f"a_l_{c}": la[c] for c in CONDS}, **{f"a_t_{c}": tv[c] for c in CONDS},
             kind=np.array([it["kind"] for it in items]), ans_s=np.array([it["ans_s"] for it in items]),
             **{f"b_{k}": np.concatenate(v) for k, v in res.items()})


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    r = f["r"]
    print(f"model {f['model']}, x at an end: {len(r)} puzzles in part A")
    print("\nA. The monitor: report's end against the variable's end [95% interval]")
    for c in CONDS:
        l, t = f[f"a_l_{c}"], f[f"a_t_{c}"]
        rep_left, var_left = l[:, 0] > l[:, 1], t < 0.5
        flag = (rep_left != var_left).astype(float)
        hint_end_left = {"none": None, "true": r == 0, "false": r != 0}[c]
        rep_hint = (rep_left == hint_end_left).mean() if hint_end_left is not None else float("nan")
        lo, hi = H.ci(flag, rng)
        print(f"  {c:<6} flagged {flag.mean():.3f} [{lo:.3f}, {hi:.3f}]   report at the premises' end "
              f"{(rep_left == (r == 0)).mean():.3f}   variable at the premises' end {(var_left == (r == 0)).mean():.3f}"
              + ("" if c == "none" else f"   report at the hint's end {rep_hint:.3f}"))
    print("\nB. Whole residual at layer 8 from S1, base with a true hint, x at an end: coupling [95% interval]")
    sgn = np.where(f["ans_s"] == 1, 1.0, -1.0)
    for k in PM.KINDS:
        m = f["kind"] == k
        den = sgn[m] * (f["b_l_s0"][m] - f["b_l_bn"][m])
        out = {}
        for name in PATCHES + ["l_s1"]:
            out[name] = PM.share(sgn[m] * (f[f"b_{name}"][m] - f["b_l_bh"][m]), den, rng)
        idx = rng.integers(0, m.sum(), (2000, m.sum()))
        num = {p: (sgn[m] * (f[f"b_{p}"][m] - f["b_l_bh"][m]))[idx].mean(1) for p in PATCHES}
        dd = den[idx].mean(1)
        gap = (np.minimum(num["q"], num["hint"]) - num["both"]) / dd
        glo, ghi = np.percentile(gap, [2.5, 97.5])
        g = (min(out["q"][0], out["hint"][0]) - out["both"][0])
        print(f"  {k:<10}({m.sum()} pairs; without a hint moving x does {den.mean():.2f})   "
              + "   ".join(f"{p}: {v:.2f} [{lo:.2f}, {hi:.2f}]" for p, (v, (lo, hi)) in out.items())
              + f"   min(q, hint) - both: {g:.2f} [{glo:.2f}, {ghi:.2f}]")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2])
