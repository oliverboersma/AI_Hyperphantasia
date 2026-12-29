"""Step 70, added after the results: does x's site hold x's place, or which letters stand left of it?

    python relation_check.py NAME...

1. Reading. For every letter z, a linear reader (ridge, yes/no) is fitted at x's site, layer 2: is z left of x? Scored on 5-letter
   worlds not used for fitting, only where x and z are the 2nd and 4th: no fact states that pair and neither is at an end.
   "place only": the same reader given nothing but x's true place and x's name. "surface": x's counts and name.
2. Moving. battery.controls' puzzles, whole site at layer 2, only x moves: share of answers that follow, apart for moves
   where x is at an end before or after and moves where it is in the middle both times.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import battery, nets, world as W
from hyperphantasia.detect.subjects import NeuralSubject, Patch

DIR, NW, FIT = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 24000, 18000
rng = np.random.default_rng(7171)
P = [W.sample(rng, 5) for _ in range(NW)]
X = np.array([p.query[0] for p in P])
R = np.full((NW, W.LETTERS), -9)
for i, p in enumerate(P):
    for z, r in p.rank.items():
        R[i, z] = r
rx, one = R[np.arange(NW), X], np.eye(W.LETTERS)[X]


def read(A):
    """Share right on (2nd, 4th) pairs, over all letters z."""
    A = A.astype(np.float64)
    A = (A - A[:FIT].mean(0)) / (A[:FIT].std(0) + 1e-6)
    A = np.concatenate([A, np.ones((NW, 1))], 1)
    ok = []
    for z in range(W.LETTERS):
        here = (R[:, z] >= 0) & (X != z)
        t = here & (np.arange(NW) < FIT)
        B = np.linalg.solve(A[t].T @ A[t] + 10 * np.eye(A.shape[1]), A[t].T @ np.where(R[t, z] < rx[t], 1., -1.))
        e = here & (np.arange(NW) >= FIT) & (((R[:, z] == 1) & (rx == 3)) | ((R[:, z] == 3) & (rx == 1)))
        ok.append(((A[e] @ B) > 0) == (R[e, z] < rx[e]))
    ok = np.concatenate(ok)
    return ok.mean(), len(ok)


F = np.array([W.surface_features(p)[p.query[0]] for p in P], dtype=float)
line = lambda n, A: print(f"{n:28s} z left of x, 2nd against 4th: {read(A)[0]:.3f} (of {read(A)[1]})", flush=True)
line("surface", np.concatenate([F, one], 1))
line("place only", np.concatenate([np.eye(5)[rx], one], 1))
base, cf = battery._pairs(51, 4000, W.rank_counterfactual)
end = np.array([a.rank[a.query[0]] in (0, 4) or b.rank[b.query[0]] in (0, 4) for a, b in zip(base, cf)])
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    s = NeuralSubject(cfg, params, name)
    line(f"{name}, untrained", NeuralSubject(cfg, nets.init(cfg, 123), name).run(P)[1][(2, "X")].reshape(NW, -1))
    line(name, s.run(P)[1][(2, "X")].reshape(NW, -1))
    pred, _ = s.run(base, Patch(2, "X", s.run(cf)[1][(2, "X")]))
    f = pred == W.labels(cf)
    print(f"{'':28s} follows: x at an end before or after {f[end].mean():.3f} (of {end.sum()}); in the middle both times {f[~end].mean():.3f} (of {(~end).sum()})", flush=True)
