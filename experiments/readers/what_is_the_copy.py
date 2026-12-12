"""Step 8c of docs/REVIEW_PLAN.md: what is the readable copy of rank that the answer does not use?

At x's site, layer 2, 7-letter worlds, the activations split into U2 (the two alignment-search
directions the answer uses) and its 62-dimensional complement. A ridge probe on the complement
alone reads x's rank as accurately as one on the whole site (step 6b). Here:

A. Rank accuracy by x's rank for four readers: the whole site, the complement, the used
   coordinate (U2), and surface features (one-hot: how often x is on the "smaller" and the
   "bigger" side of a premise, and where it is first mentioned). The coordinate merges ranks 2-4;
   does the complement?
B. Binary tests the left-of answer cannot pass from the coordinate: rank 2 versus rank 4, and
   rank 3 versus the other middle ranks, for each reader.
C. The same readers with surface features removed from the activations (each activation
   dimension regressed on the one-hot surface features, on the training split).

    python experiments/readers/what_is_the_copy.py CHECKPOINT
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("N_LETTERS", "7")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/readers"))
sys.path.insert(0, str(ROOT / "experiments/detector_followups"))

import numpy as np  # noqa: E402

import reader_family as RF  # noqa: E402  (loads the checkpoint named on the command line)
from hyperphantasia.detect import probes, world as W  # noqa: E402

N, d = RF.N, RF.d


def surface_onehot(probs):
    rows = []
    for p in probs:
        small, big, first, _ = W.surface_features(p)[p.query[0]]
        v = np.zeros(3 + 3 + 2 * W.MAX_N)
        v[int(small)] = 1
        v[3 + int(big)] = 1
        v[6 + int(first)] = 1
        rows.append(v)
    return np.array(rows)


def fit_ridge(X, y, tr, classes):
    """Ridge as in probes.fit, but on our own split so every reader shares it (light lambda)."""
    return RF.ridge(X, y, tr, 1e-2) if classes == N else _binary(X, y, tr)


def _binary(X, y, tr):
    mu = X[tr].mean(0)
    Y = np.eye(2)[y]
    scale = float((X[tr] - mu).var(0).sum()) or 1.0
    return RF.Linear(probes._ridge(X[tr] - mu, Y[tr] - Y[tr].mean(0), 1e-2 * scale * len(tr) / X.shape[1]), mu)


def residualise(X, F, tr):
    F1 = np.c_[F, np.ones(len(F))]
    B = np.linalg.lstsq(F1[tr], X[tr], rcond=None)[0]
    return X - F1 @ B


if __name__ == "__main__":
    print(f"{RF.DP.PATH.name}, {N}-letter worlds, x's site, layer {RF.LAYER}")
    U2 = RF.das(2)
    C2 = np.linalg.svd(np.eye(d) - U2 @ U2.T)[0][:, : d - 2]
    rng = np.random.default_rng(41)
    probs = [W.sample(rng, N) for _ in range(8000)]
    S = np.asarray(RF.DP.site(probs)[1], dtype=np.float64)
    xr = np.array([p.rank[p.query[0]] for p in probs])
    F = surface_onehot(probs)
    tr, te = RF.split(len(S))

    readers = {"whole site": S, "complement of U2": S @ C2, "used coordinate (U2)": S @ U2,
               "surface features": F}

    def report(title, feats):
        print(f"\n{title}")
        print(f"  {'reader':<24}{'rank acc':>9}  by x's rank " + " ".join(f"{r:>5}" for r in range(N))
              + f"{'2 vs 4':>9}{'3 vs 2,4':>10}")
        for name, X in feats.items():
            R = fit_ridge(X, xr, tr, N)
            pred = R.predict(X[te])
            ok = pred == xr[te]
            by = " ".join(f"{ok[xr[te] == r].mean():5.2f}" for r in range(N))
            out = []
            for pos, neg in (((2,), (4,)), ((3,), (2, 4))):
                m = np.isin(xr, pos + neg)
                yb = np.isin(xr, pos).astype(int)
                trm, tem = tr[m[tr]], te[m[te]]
                Rb = _binary(X, yb, trm)
                acc = (Rb.predict(X[tem]) == yb[tem])
                # balanced accuracy: the classes differ in size for "3 vs 2,4"
                out.append(np.mean([acc[yb[tem] == c].mean() for c in (0, 1)]))
            print(f"  {name:<24}{ok.mean():>9.3f}               {by}{out[0]:>9.3f}{out[1]:>10.3f}")

    report("A, B. Readers on the raw activations (balanced accuracy for the binary tests; chance 0.50)",
           readers)
    Sr = residualise(S, F, tr)
    report("C. Surface features regressed out of the activations first",
           {"whole site": Sr, "complement of U2": Sr @ C2, "used coordinate (U2)": Sr @ U2})
