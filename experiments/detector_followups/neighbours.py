"""Step 73, part B (fixed in docs/REVIEW_PLAN.md before the run): does x's site in layer 2 hold x's place or x's neighbours?

    python neighbours.py NAME...
"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import nets, world as W
from hyperphantasia.detect.subjects import NeuralSubject, Patch

DIR, NW, FIT = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 24000, 20000
rng = np.random.default_rng(7374)
P = []
while len(P) < NW:
    p = W.sample(rng, 5)
    if 0 < p.rank[p.query[0]] < 4:
        P.append(p)
near = {s: np.array([p.order[p.rank[p.query[0]] + d] for p in P]) for s, d in (("right", 1), ("left", -1))}


def read(A, y):
    A = A.astype(np.float64)
    A = (A - A[:FIT].mean(0)) / (A[:FIT].std(0) + 1e-6)
    A = np.concatenate([A, np.ones((NW, 1))], 1)
    B = np.linalg.solve(A[:FIT].T @ A[:FIT] + 10 * np.eye(A.shape[1]), A[:FIT].T @ np.eye(W.LETTERS)[y[:FIT]])
    return ((A[FIT:] @ B).argmax(1) == y[FIT:]).mean()


M = []
while len(M) < 800:
    p = W.sample(rng, 5)
    if p.needs_composition():
        M.append(p)


def renamed(p):
    """The same world, facts in the same layout, but the 3rd letter is one that is not in it."""
    old, new = p.order[2], int(rng.choice([c for c in range(W.LETTERS) if c not in p.order]))
    f = lambda t: new if t == old else t
    return replace(p, order=tuple(map(f, p.order)), premises=tuple((f(a), op, f(c)) for a, op, c in p.premises))


new, same = [renamed(p) for p in M], [W.reshuffle(p, rng) for p in M]
sign = 2. * W.labels(M) - 1
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    s = NeuralSubject(cfg, params, name)
    A, U = s.run(P)[1][(2, "X")].reshape(NW, -1), NeuralSubject(cfg, nets.init(cfg, 123), name).run(P)[1][(2, "X")].reshape(NW, -1)
    print(f"\n{name}: reading the neighbour at x's site, chance 0.04 | " + "; ".join(f"{k} {read(A, y):.3f} (untrained {read(U, y):.3f})" for k, y in near.items()))
    s.run(M); o = sign * s.logodds
    print(f"  middle questions right {(o > 0).mean():.3f}, log-odds of the right answer {np.median(o):.1f}")
    for role in ("X", "Y"):
        for what, D in (("same place, new neighbour", new), ("same world, other order of facts", same)):
            d = s.run(D)[1][(2, role)]
            s.run(M, Patch(2, role, d)); q = sign * s.logodds
            print(f"  {role.lower()}'s state, {what:34s}: right {(q > 0).mean():.3f}; share of log-odds left, median {np.median(q / o):.2f}", flush=True)
