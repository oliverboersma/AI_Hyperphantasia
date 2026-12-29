"""Step 70, added after the results: can x's place be read at x's site by a reader that does not miss the middle of a line?

The detector's probe is a ridge regression to five yes/no targets; the highest output wins. When five classes lie along one line,
the middle ones are rarely the highest ("masking"), though they are apart. Here the same activations are also read by
the nearest class mean, with the spread of the classes taken into account (LDA), fitted on 4,800 worlds and tested on 3,200 others.
Surface counts and an untrained copy get the same reader.

    python reader_check.py NAME...
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import nets, probes, world as W
from hyperphantasia.detect.subjects import NeuralSubject

DIR, N = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 4800


def lda(X, y, T):
    M = np.stack([X[y == c].mean(0) for c in range(5)])
    R = X - M[y]
    S = R.T @ R / len(X)
    A = np.linalg.solve(S + 1e-3 * np.trace(S) / len(S) * np.eye(len(S)), M.T)
    return (T @ A - .5 * (M.T * A).sum(0)).argmax(1)


def ridge(X, y, T):
    m, s = X.mean(0), X.std(0) + 1e-6
    Z = (X - m) / s
    B = np.linalg.solve(Z.T @ Z + 10 * np.eye(Z.shape[1]), Z.T @ (np.eye(5)[y] - np.eye(5)[y].mean(0)))
    return ((T - m) / s @ B + np.eye(5)[y].mean(0)).argmax(1)


rng = np.random.default_rng(7070)
P = [W.sample(rng, 5) for _ in range(8000)]
y = np.array([p.rank[p.query[0]] for p in P])
F = np.array([W.surface_features(p)[p.query[0]] for p in P], dtype=float)
F = np.concatenate([F, F ** 2, F[:, :1] * F[:, 1:]], 1)
sites = {"surface counts": F}
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    sites[f"{name}, layer 2"] = NeuralSubject(cfg, params, name).run(P)[1][(2, "X")].reshape(len(P), -1)
    sites[f"{name}, untrained"] = NeuralSubject(cfg, nets.init(cfg, 123), name).run(P)[1][(2, "X")].reshape(len(P), -1)
print("share right at x's place, by true place 1 to 5 (chance 0.20)")
for k, X in sites.items():
    X = X.astype(np.float64)
    for n, f in (("ridge", ridge), ("LDA", lda)):
        h = f(X[:N], y[:N], X[N:]) == y[N:]
        print(f"{k:28s} {n:6s} {h.mean():.3f}   " + " ".join(f"{h[y[N:] == c].mean():.2f}" for c in range(5)), flush=True)
    if "layer" in k:
        M = np.stack([X[:N][y[:N] == c].mean(0) for c in range(5)]); C = M - M.mean(0); u, s, v = np.linalg.svd(C, full_matrices=False)
        t = (M[4] - M[0]) / np.linalg.norm(M[4] - M[0]) ** 2
        print(f"{'':28s} class means: shares of their spread by direction {np.round(s**2 / (s**2).sum(), 2)[:4]}; along first-to-last: {np.round((M - M[0]) @ t, 2)}")
