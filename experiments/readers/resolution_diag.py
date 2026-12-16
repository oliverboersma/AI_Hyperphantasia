"""Step 11b of docs/REVIEW_PLAN.md (exploratory): why is B7 flagged by the resolution check?

At x's site in block 3:
1. Interchange: the share of move-x pairs (answered correctly in both worlds) whose left-of answer
   follows the source under a patch of the network's coordinate (from resolution_check.py), and of
   the whole site, at layer 2.
2. Whole-site resolution: for every pair of ranks, a linear discriminant (shrunk pooled covariance)
   on all dimensions at x's site, two-fold cross-validated, balanced accuracy; at layers 2 and 3.
   Inputs as in resolution_check.py.

    python experiments/readers/resolution_diag.py CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
import resolution_check as CK  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N


def sites(net, probs, blocks, layers):
    cfg, params = net
    out = {L: [] for L in layers}
    for i in range(0, len(probs), 512):
        toks = jnp.asarray(nets._slotted(probs[i:i + 512], cfg, True, blocks[i:i + 512]))
        resid = nets.forward(params, toks, cfg)[1]
        for L in layers:
            out[L].append(np.asarray(resid[L][:, RC.POS]))
    return {L: np.concatenate(v) for L, v in out.items()}


def lda_balanced(X, y, rng):
    idx = rng.permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    accs = []
    for tr, te in (halves, halves[::-1]):
        m0, m1 = X[tr][y[tr] == 0].mean(0), X[tr][y[tr] == 1].mean(0)
        Xc = np.concatenate([X[tr][y[tr] == 0] - m0, X[tr][y[tr] == 1] - m1])
        S = Xc.T @ Xc / len(Xc)
        S += 1e-2 * np.trace(S) / len(S) * np.eye(len(S))
        w = np.linalg.solve(S, m1 - m0)
        pred = ((X[te] - (m0 + m1) / 2) @ w > 0).astype(int)
        accs.append(np.mean([(pred[y[te] == c] == c).mean() for c in (0, 1)]))
    return float(np.mean(accs))


def interchange(net, U, rng):
    d = net[0].d
    base, src = RC.move_x_pairs(rng, 3000)
    fills = [[RC.filler(p, rng), RC.filler(p, rng)] for p in base]
    toks_b, hb = RC.site(net, base, [f + [p.query] for f, p in zip(fills, base)])
    toks_s, hs = RC.site(net, src, [f + [p.query] for f, p in zip(fills, src)])
    yb, ys = np.array([p.answer for p in base]), np.array([s.answer for s in src])
    ok = (np.asarray(nets.forward(net[1], toks_b, net[0])[0]).argmax(-1) == yb) & \
         (np.asarray(nets.forward(net[1], toks_s, net[0])[0]).argmax(-1) == ys)
    out = {}
    for name, P in (("coordinate", U), ("whole site", jnp.eye(d))):
        follows = np.asarray(RC.patched(net, toks_b, hb, hs, P)).argmax(-1) == ys
        out[name] = follows[ok].mean()
    return out, int(ok.sum())


if __name__ == "__main__":
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        net = (cfg, params)
        U = CK.coordinate(net, Path(path).stem)
        print(f"\n=== {Path(path).name}")
        inter, n = interchange(net, U, np.random.default_rng(6))
        print(f"1. left-of follows the source ({n} pairs): coordinate {inter['coordinate']:.3f}   "
              f"whole site {inter['whole site']:.3f}")
        rng = np.random.default_rng(4)
        pools = {}
        for r in range(N):
            probs = RC.worlds(rng, 2 * RC.SIZE)
            xs = [p.order[r] for p in probs]
            b2 = [CK.ordinary_block2(cfg, p, x, rng) for p, x in zip(probs, xs)]
            pools[r] = sites(net, probs, [[p.query, b, ("pos", x, 0)] for p, b, x in zip(probs, b2, xs)], (2, 3))
        print("2. whole-site resolution (linear discriminant), by pair:   layer 2   layer 3")
        for a in range(N):
            for b in range(a + 1, N):
                y = np.r_[np.zeros(2 * RC.SIZE, int), np.ones(2 * RC.SIZE, int)]
                accs = [lda_balanced(np.concatenate([pools[a][L], pools[b][L]]), y, rng) for L in (2, 3)]
                print(f"   {a} and {b}{accs[0]:>42.3f}{accs[1]:>10.3f}")
        sys.stdout.flush()
