"""Step 70, item 6: where a change comes from, and where it is put in (fixed in docs/REVIEW_PLAN.md before the run).

    python source_site.py NAME...
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import battery, nets, world as W
from hyperphantasia.detect.subjects import NeuralSubject, Patch

DIR, LAYER, DRAWS = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 2, 20
rng = np.random.default_rng(7272)
P = [W.sample(rng, 5) for _ in range(48000)]
base, cf = battery._pairs(73, 800, W.rank_counterfactual)
x = np.array([p.query[0] for p in base])
old, new = (np.array([p.rank[p.query[0]] for p in q]) for q in (base, cf))
target = W.labels(cf); sign = 2. * target - 1
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    s = NeuralSubject(cfg, params, name)
    sums = {r: np.zeros((W.LETTERS, 5, cfg.d)) for r in ("scene", "X")}
    n = {r: np.zeros((W.LETTERS, 5, 1)) for r in sums}
    for i in range(0, len(P), 8000):
        Q = P[i:i + 8000]
        a = s.run(Q)[1]
        S, A = a[(LAYER, "scene")][:, 0], a[(LAYER, "X")][:, 0]
        for k in range(5):                                             # the scene site: every letter of the world has its place
            z = np.array([p.order[k] for p in Q])
            np.add.at(sums["scene"], (z, k), S), np.add.at(n["scene"], (z, k), 1)
        z, k = np.array([p.query[0] for p in Q]), np.array([p.rank[p.query[0]] for p in Q])
        np.add.at(sums["X"], (z, k), A), np.add.at(n["X"], (z, k), 1)
    M = {r: sums[r] / n[r] for r in sums}
    p0, a0 = s.run(base); o0 = s.logodds.astype(float)
    _, a1 = s.run(cf); whole = float((sign * (s.logodds - o0)).mean())
    print(f"{name}: at least {int(min(v.min() for v in n.values()))} worlds per average")
    for site in ("X", "scene"):
        h = a0[(LAYER, site)][:, 0]
        D = (M[site] - M[site].mean(1, keepdims=True)).reshape(-1, cfg.d) if site == "scene" else \
            M[site].mean(0) - M[site].mean((0, 1))
        U = np.linalg.svd(D, full_matrices=False)[2][:4]                # the part: the four directions in which place varies most
        size = np.linalg.norm((a1[(LAYER, site)][:, 0] - h) @ U.T @ U, axis=1, keepdims=True)

        def moved(v):
            pred, _ = s.run(base, Patch(LAYER, site, (h + unit(v) * size)[:, None].astype(np.float32)))
            return (pred == target).mean(), (sign * (s.logodds - o0)).mean() / whole

        r = np.array([moved(rng.normal(size=h.shape)) for _ in range(DRAWS)]).mean(0)
        for source in ("X", "scene"):
            f, l = moved(M[source][x, new] - M[source][x, old])
            print(f"  from {'x' if source == 'X' else source:5s} into {'x' if site == 'X' else site:5s} (size {size.mean():.2f}): follows {f:.3f}, random {r[0]:.3f}; log-odds {l:.3f}, random {r[1]:.3f}; "
                  f"{'moves the answer' if f - r[0] >= .4 else 'does not'}", flush=True)
