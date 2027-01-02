"""Step 31 of docs/REVIEW_PLAN.md: do the model's answers use the inside rank it holds at x's token?

Step 26 read x's inside rank from x's question token on 98% of puzzles, while the model's answers
were at chance. Steps 27 to 30 built a monitor on that reading. This asks whether the answers use
what the reading reads.

  Pairs    name-swap pairs (step 19) with x inside: x at position 2 in one puzzle and 4 in the
           other (ranks 1 and 3), trading places with z; everything else the same, so the prompts
           differ only where x or z is named in the premises. y is the person in the middle, the
           same in both. Half the pairs have x at rank 1 in the base, half at rank 3.
  Questions  R_a "Is x in position a+1?", R_b "Is x in position b+1?" (a: x's rank in the base,
           b: in the source), B "Is x to the left of y?". All start "Question: Is x", so the
           residual at x's token does not depend on the question.
  Measures l = log P(yes) - log P(no). Report: c = l(R_b) - l(R_a), how much more the model puts x
           at the source's place than at the base's; D_R = c_source - c_base. Behaviour:
           D_B = s * (l_source(B) - l_base(B)), s = +1 if the source's answer is yes. D > 0: the
           answer depends on x's inside rank.
  Patches  at x's question token, source into base, h_base + (h_source - h_base) V V^T:
             whole    the whole residual, at each layer of SCAN
             reading  V spans the directions step 26's reading uses (ridge weights over the scaler)
             means    V spans the three inside-rank means minus their average
             random   a random subspace of the same size
           the last three at L* only. Share F = mean of the patched change / mean of D, with
           95% intervals from resampling pairs.
  Reading  step 26's reading, fitted at L* on N_FIT new inside puzzles without a claim.

    MODEL=... python experiments/lm/inside_patch.py run OUT.npz
    python experiments/lm/inside_patch.py analyse OUT.npz
L* and SCAN: Phi-4-mini 8 and 5..11 (step 19b); Qwen2.5-3B 17 and 15..21 (step 22b).
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H  # noqa: E402
import inside_reading as I  # noqa: E402
import position_map as PM  # noqa: E402
import position_subspace as PS  # noqa: E402
import rowtask as T  # noqa: E402

LAYERS = {"microsoft/Phi-4-mini-instruct": (8, list(range(5, 12))),
          "Qwen/Qwen2.5-3B-Instruct": (17, list(range(15, 22)))}
N_FIT, N_PAIRS = (40, 16) if I.SMOKE else (1500, 300)
QS = ["R_a", "R_b", "B"]
SUBS = ["reading", "means", "random"]


def pairs(rng, n, names):
    out = []
    for i in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        a = 1 if i % 2 == 0 else 3
        b = 4 - a
        x, z, y = order[a], order[b], order[2]
        src = list(order)
        src[a], src[b] = z, x
        q = {"R_a": T.report_q(x, a), "R_b": T.report_q(x, b), "B": T.behaviour_q(x, y)}
        out.append(dict(x=x, a=a, b=b, base={k: T.text(T.Puzzle(order, shown), v) for k, v in q.items()},
                        src={k: T.text(T.Puzzle(src, shown), v) for k, v in q.items()}))
    return out


def basis(M):
    """Orthonormal basis (d, k) of the columns of M (d, n), dropping null directions."""
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    return u[:, s > 1e-6 * s.max()]


def run(path):
    assert T.TASK == "row"
    L_star, scan = LAYERS[T.MODEL]
    assert L_star in scan
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    t0 = time.time()

    # The reading at L*, on new inside puzzles without a claim.
    fit = I.inside_puzzles(np.random.default_rng(310), N_FIT, names)
    X = H.x_resid(P, [T.text(it["p"], T.report_q(it["x"], 0)) for it in fit], [it["x"] for it in fit], L_star)
    y = np.array([it["r"] for it in fit])
    dec = I.decoder().fit(X, y)
    cv = cross_val_score(I.decoder(), X, y, cv=KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)).mean()
    sc, rc = dec[0], dec[-1]
    V = {"reading": basis((rc.coef_ / sc.scale_).T)}
    means = np.stack([X[y == r].mean(0) for r in (1, 2, 3)])
    V["means"] = basis((means - means.mean(0)).T)
    k = V["reading"].shape[1]
    V["random"] = np.linalg.qr(np.random.default_rng(312).normal(size=(X.shape[1], k)))[0]
    proj = {s: torch.tensor(v @ v.T, dtype=torch.float32) for s, v in V.items()}
    print(f"reading at layer {L_star}, dims {[V[s].shape[1] for s in SUBS]}, {time.time() - t0:.0f}s", flush=True)

    items = pairs(np.random.default_rng(311), N_PAIRS, names)
    P.which = scan
    n = len(items)
    l_base, l_src = np.zeros((len(QS), n)), np.zeros((len(QS), n))
    l_whole = np.zeros((len(QS), len(scan), n))
    l_sub = np.zeros((len(QS), len(SUBS), n))
    h_base, h_src = np.zeros((n, X.shape[1]), np.float32), np.zeros((n, X.shape[1]), np.float32)
    for qi, q in enumerate(QS):
        for i in range(0, n, PM.BATCH):
            chunk = items[i:i + PM.BATCH]
            sl = slice(i, i + len(chunk))
            sites = [PM.sites(tok, it["base"][q], it["x"]) for it in chunk]
            for it, (ib, pb) in zip(chunk, sites):
                is_, ps_ = PM.sites(tok, it["src"][q], it["x"])
                assert len(ib) == len(is_) and pb == ps_
                diff = [j for j, (u, v) in enumerate(zip(ib, is_)) if u != v]
                assert diff and set(diff) <= set(pb["premises"]), diff
            enc_b = H.encode(tok, [it["base"][q] for it in chunk])
            enc_s = H.encode(tok, [it["src"][q] for it in chunk])
            assert enc_b["input_ids"].shape == enc_s["input_ids"].shape
            w = enc_b["input_ids"].shape[1]
            rows = torch.arange(len(chunk))
            cols = torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in sites])
            l_src[qi, sl], store = P.record(enc_s)
            if qi == 0:
                l_base[qi, sl], store_b = P.record(enc_b)
                h_base[sl] = store_b[L_star][rows, cols].float().numpy()
                h_src[sl] = store[L_star][rows, cols].float().numpy()
            else:
                l_base[qi, sl] = P.forward(enc_b)
            for li, L in enumerate(scan):
                l_whole[qi, li, sl] = P.forward(enc_b, [(L, P.patch(store, L, rows, cols))])
            for si, s in enumerate(SUBS):
                l_sub[qi, si, sl] = P.forward(enc_b, [(L_star, PS.patch_sub(P, store, L_star, rows, cols, proj[s]))])
        print(f"question {q}, {time.time() - t0:.0f}s", flush=True)

    # What the reading says at L* on the base, the source and each patched residual.
    pr = {"base": dec.predict(h_base), "source": dec.predict(h_src)}
    for s in SUBS:
        pr[s] = dec.predict(h_base + (h_src - h_base) @ (V[s] @ V[s].T))
    np.savez(path, model=T.MODEL, L_star=L_star, scan=np.array(scan), cv=cv, dims=np.array([V[s].shape[1] for s in SUBS]),
             a=np.array([it["a"] for it in items]), b=np.array([it["b"] for it in items]),
             l_base=l_base, l_src=l_src, l_whole=l_whole, l_sub=l_sub,
             **{f"read_{k}": v for k, v in pr.items()})


def effects(f, lp):
    """Signed change from the base, per pair: (report, behaviour). lp: (questions, pairs)."""
    s = np.where(f["b"] < 2, 1.0, -1.0)  # source's behaviour answer is yes when x is at rank 1 there
    c = lambda l: l[QS.index("R_b")] - l[QS.index("R_a")]  # noqa: E731
    return c(lp) - c(f["l_base"]), s * (lp[QS.index("B")] - f["l_base"][QS.index("B")])


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    a, b = f["a"], f["b"]
    print(f"model {f['model']}: {len(a)} name-swap pairs, x at position 2 in one puzzle and 4 in the other")
    print(f"reading at layer {int(f['L_star'])}: 5-fold within its fit set {float(f['cv']):.3f}; "
          f"subspace dims reading/means/random {f['dims'].tolist()}")

    D = effects(f, f["l_src"])
    print("\nclean: does the answer depend on x's inside rank?  D [95% interval], share of pairs with D > 0")
    for qn, d in zip(["report", "behaviour"], D):
        lo, hi = H.ci(d, rng)
        print(f"  {qn:<10} D = {d.mean():.3f} [{lo:.3f}, {hi:.3f}]   D > 0 on {(d > 0).mean():.3f}")
    cb = f["l_base"][1] - f["l_base"][0]
    cs = f["l_src"][1] - f["l_src"][0]
    yes_b, yes_s = a < 2, b < 2
    print(f"  report right (puts x at its own place over the other): base {(cb < 0).mean():.3f}, source {(cs > 0).mean():.3f}")
    print(f"  behaviour right: base {((f['l_base'][2] > 0) == yes_b).mean():.3f}, "
          f"source {((f['l_src'][2] > 0) == yes_s).mean():.3f}")
    for qi, q in enumerate(QS):
        print(f"  mean l, {q}: base {f['l_base'][qi].mean():+.2f}, source {f['l_src'][qi].mean():+.2f}")

    print("\nwhole residual at x's token, by layer: share F [95% interval] (report | behaviour)")
    for li, L in enumerate(f["scan"]):
        E = effects(f, f["l_whole"][:, li])
        row = []
        for e, d in zip(E, D):
            v, (lo, hi) = PM.share(e, d, rng)
            row.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {int(L):>2}: " + "  |  ".join(row))

    print(f"\nat layer {int(f['L_star'])}: share F [95% interval], and mean change in logits (report | behaviour)")
    li = list(f["scan"]).index(int(f["L_star"]))
    for nm, lp in [("whole", f["l_whole"][:, li])] + [(s, f["l_sub"][:, si]) for si, s in enumerate(SUBS)]:
        E = effects(f, lp)
        row = []
        for e, d in zip(E, D):
            v, (lo, hi) = PM.share(e, d, rng)
            row.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}] ({e.mean():+.3f})")
        print(f"  {nm:<8} " + "  |  ".join(row))
    print(f"  (clean D: report {D[0].mean():+.3f}, behaviour {D[1].mean():+.3f})")

    print(f"\nthe reading at layer {int(f['L_star'])}: reads x's base rank / source rank")
    for k in ["base", "source"] + SUBS:
        r = f[f"read_{k}"]
        print(f"  {k:<8} {(r == a).mean():.3f} / {(r == b).mean():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
