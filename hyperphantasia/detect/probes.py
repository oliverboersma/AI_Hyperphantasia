"""Linear probes (ridge regression onto one-hot labels) and their subspaces.

A probe has two subspaces, and they differ:

* its *weight* subspace, the span of the directions it reads (``subspace()``). The weights also
  cancel noise and correlated features, so they can point away from where the decoded variable
  lives;
* its *pattern* subspace, the span of the training covariance times the weights (``pattern``;
  Haufe et al., 2014). This is where the activations vary with what the probe decodes.

Transplanting the weight subspace tests whether the network depends on what moves the probe.
Transplanting the pattern subspace tests whether it depends on the variable the probe decodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Probe:
    W: np.ndarray       # [d, C]
    mu: np.ndarray      # [d]
    classes: int
    acc: float          # held-out accuracy
    pattern: np.ndarray | None = None  # [d, k] orthonormal basis of the pattern subspace
    bias: np.ndarray | float = 0.0     # [C]; the "means" reader only

    def predict(self, X: np.ndarray) -> np.ndarray:
        return ((X.reshape(len(X), -1) - self.mu) @ self.W + self.bias).argmax(-1)

    def subspace(self, tol: float = 1e-6) -> np.ndarray:
        """Orthonormal basis [d, k] of the directions the probe reads."""
        Wc = self.W - self.W.mean(axis=1, keepdims=True)
        u, s, _ = np.linalg.svd(Wc, full_matrices=False)
        return u[:, s > tol * max(s.max(), 1e-12)]


def _orth(M: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    u, s, _ = np.linalg.svd(M, full_matrices=False)
    return u[:, s > tol * max(s.max(), 1e-12)]


def _ridge(X, Y, lam):
    d = X.shape[1]
    if X.shape[0] >= d:
        return np.linalg.solve(X.T @ X + lam * np.eye(d), X.T @ Y)
    return X.T @ np.linalg.solve(X @ X.T + lam * np.eye(X.shape[0]), Y)  # dual form for wide inputs


def fit(X: np.ndarray, y: np.ndarray, classes: int, seed: int = 0) -> Probe:
    """Fit on 60%, choose the ridge strength on 20%, report accuracy on the last 20%."""
    X = X.reshape(len(X), -1).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    mu = X[tr].mean(0)
    Y = np.eye(classes)[y]
    scale = max(float((X[tr] - mu).var(0).sum()), 1e-9)
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        Wt = _ridge(X[tr] - mu, Y[tr] - Y[tr].mean(0), lam * scale * len(tr) / X.shape[1])
        acc = float((((X[va] - mu) @ Wt).argmax(-1) == y[va]).mean())
        if best is None or acc > best[0]:
            best = (acc, Wt)
    Wt = best[1]
    test = float((((X[te] - mu) @ Wt).argmax(-1) == y[te]).mean())
    Xc = X[tr] - mu
    Wc = Wt - Wt.mean(axis=1, keepdims=True)
    pattern = _orth(Xc.T @ (Xc @ Wc) / len(tr))  # covariance times weights, without forming d x d
    return Probe(Wt, mu, classes, test, pattern)


def fit_means(X: np.ndarray, y: np.ndarray, classes: int, seed: int = 0) -> Probe:
    """Version 4's reader: the nearest class mean, in units of the spread within a class (linear discriminant analysis).

    Ridge regression onto one-hot labels cannot tell the middle classes apart when the means lie on one line: its scores are straight
    lines, and no straight line is highest in the middle. A plain number line is the simplest picture of an order, so that is the one
    case a detector of pictures must not miss. Same splits as ``fit``; the shrinkage is chosen on the second part."""
    X = X.reshape(len(X), -1).astype(np.float64)
    idx = np.random.default_rng(seed).permutation(len(X))
    a, b = int(0.6 * len(X)), int(0.8 * len(X))
    tr, va, te = idx[:a], idx[a:b], idx[b:]
    mu = X[tr].mean(0)
    M = np.stack([X[tr][y[tr] == c].mean(0) - mu if (y[tr] == c).any() else np.full(X.shape[1], 1e6) for c in range(classes)])
    R = X[tr] - mu - M[y[tr]]
    S = R.T @ R / len(tr)
    best = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1, 1.0):
        Wt = np.linalg.solve(S + lam * max(np.trace(S) / len(S), 1e-9) * np.eye(len(S)), M.T)
        bias = -0.5 * (M.T * Wt).sum(0)
        acc = float((((X[va] - mu) @ Wt + bias).argmax(-1) == y[va]).mean())
        if best is None or acc > best[0]:
            best = (acc, Wt, bias)
    _, Wt, bias = best
    test = float((((X[te] - mu) @ Wt + bias).argmax(-1) == y[te]).mean())
    return Probe(Wt, mu, classes, test, _orth((M - M.mean(0)).T), bias)


def random_subspace(d: int, k: int, rng) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(d, k)))
    return q
