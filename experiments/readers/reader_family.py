"""Step 6b of docs/REVIEW_PLAN.md: which readers of x's rank track the direction the answer uses?

Every reader below is fitted to the same activations (x's site, layer 2, 7-letter worlds) with the
same labels (x's rank). They differ only in how they are made:

  ridge, lambda = ...   ridge regression onto one-hot ranks, from almost none to heavy
                        regularisation (probes.fit picks from the first five on validation data).
                        As lambda grows, the weights tend to the difference of class means.
  class means           nearest class mean (Euclidean), i.e. difference-of-means directions.
  used coordinate       nearest class mean on the single number S @ u.
  complement            ridge fitted with the two alignment-search directions U2 removed, weights
                        projected off U2: a reader of the readable copy only.

For each reader: held-out accuracy, the share of u inside its weight span, and, under each patch
on held-out move-x pairs the network answers correctly in both worlds:
  follows  its reading equals its reading of the source (on pairs where those readings differ);
  agree    the rank it reports, compared with y's rank, gives the network's actual answer.

Patches: the used subspace U2 (alignment search, k=2), its complement (the other 62 dimensions),
a random 2-dim subspace, and the whole site.

    python experiments/readers/reader_family.py CHECKPOINT

The alignment-search directions are cached in .cache/readers/ (same seed and steps as das_plain.py).
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("N_LETTERS", "7")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments/detector_followups"))

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import das_plain as DP  # noqa: E402  (loads the checkpoint named on the command line)
from hyperphantasia.detect import probes, world as W  # noqa: E402

N, LAYER, d = DP.N, DP.LAYER, DP.D
CACHE = ROOT / ".cache/readers"


def das(k):
    path = CACHE / f"{DP.PATH.stem}_N{N}_L{LAYER}_das_k{k}.npy"
    if path.exists():
        return np.load(path)
    U = np.asarray(DP.train(k, "move_x", "relations"), dtype=np.float64)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(path, U)
    return U


def split(n, seed=0):
    idx = np.random.default_rng(seed).permutation(n)
    return idx[: int(0.6 * n)], idx[int(0.8 * n):]


class Linear:
    def __init__(self, W, mu):
        self.W, self.mu = W, mu

    def predict(self, X):
        return ((X - self.mu) @ self.W).argmax(-1)

    def span(self):
        Wc = self.W - self.W.mean(axis=1, keepdims=True)
        q, s, _ = np.linalg.svd(Wc, full_matrices=False)
        return q[:, s > 1e-6 * s.max()]


class Means:
    """Nearest class mean, on X @ P (P = identity for the full space)."""

    def __init__(self, X, y, P):
        self.P = P
        Z = X @ P
        self.M = np.stack([Z[y == r].mean(0) for r in range(N)])

    def predict(self, X):
        Z = X @ self.P
        return ((Z[:, None, :] - self.M[None]) ** 2).sum(-1).argmin(1)

    def span(self):
        Mc = self.P @ (self.M - self.M.mean(0)).T
        q, s, _ = np.linalg.svd(Mc, full_matrices=False)
        return q[:, s > 1e-6 * s.max()]


def ridge(X, y, tr, lam_mult):
    mu = X[tr].mean(0)
    Y = np.eye(N)[y]
    scale = float((X[tr] - mu).var(0).sum())
    Wt = probes._ridge(X[tr] - mu, Y[tr] - Y[tr].mean(0), lam_mult * scale * len(tr) / X.shape[1])
    return Linear(Wt, mu)


if __name__ == "__main__":
    print(f"{DP.PATH.name}, {N}-letter worlds, x's site, layer {LAYER}")
    U2 = das(2)
    u = das(1)[:, 0]
    C2 = np.linalg.svd(np.eye(d) - U2 @ U2.T)[0][:, : d - 2]   # orthonormal basis of the complement

    rng = np.random.default_rng(41)                              # same probe puzzles as probe_vs_used.py
    probs = [W.sample(rng, N) for _ in range(8000)]
    S = np.asarray(DP.site(probs)[1], dtype=np.float64)
    xr = np.array([p.rank[p.query[0]] for p in probs])
    tr, te = split(len(S))

    readers = {}
    for lam in (1e-4, 1e-2, 1, 1e2, 1e4):
        readers[f"ridge, lambda {lam:g}"] = ridge(S, xr, tr, lam)
    readers["class means"] = Means(S[tr], xr[tr], np.eye(d))
    readers["used coordinate (S @ u)"] = Means(S[tr], xr[tr], u[:, None])
    comp = ridge(S @ C2 @ C2.T, xr, tr, 1e-2)
    comp.W = C2 @ C2.T @ comp.W                                  # reads the complement only
    readers["complement of U2"] = comp

    base, src, tg = DP.EVAL["move_x"]
    toks, hb = DP.site(base)
    toks_s, hs = DP.site(src)
    zero = jnp.zeros((d, 1))
    ans_base, ans_src = tg["base"][0], tg["relations"][0]
    right = ((np.asarray(DP.run(toks, hb, hs, zero)).argmax(-1) == ans_base)
             & (np.asarray(DP.run(toks_s, hs, hs, zero)).argmax(-1) == ans_src))
    hb_np, hs_np = np.asarray(hb, np.float64), np.asarray(hs, np.float64)
    yr = np.array([p.rank[p.query[1]] for p in base])

    patches = {"U2 (used)": U2, "complement (62)": C2,
               "random (2)": probes.random_subspace(d, 2, np.random.default_rng(3)), "whole site": np.eye(d)}
    answer = {}
    for name, U in patches.items():
        ans = np.asarray(DP.run(toks, hb, hs, jnp.asarray(U, jnp.float32))).argmax(-1)
        answer[name] = ans
    print(f"\nHeld-out move-x pairs answered correctly in both worlds: {right.sum()} of {len(base)}.")
    print("Answer follows the source under each patch:")
    print("   " + "  ".join(f"{n} {(answer[n] == ans_src)[right].mean():.3f}" for n in patches))

    cols = list(patches)
    print(f"\n{'reader':<26}{'acc':>6}{'u share':>9} | follows: " + " ".join(f"{c[:10]:>10}" for c in cols)
          + " | agree: " + f"{'none':>6} " + " ".join(f"{c[:10]:>10}" for c in cols))
    for name, R in readers.items():
        acc = (R.predict(S[te]) == xr[te]).mean()
        sh = float(np.sum((R.span().T @ u) ** 2))
        rb, rs = R.predict(hb_np), R.predict(hs_np)
        fol, agr = [], []
        for c in cols:
            U = patches[c]
            reading = R.predict(hb_np + ((hs_np - hb_np) @ U) @ U.T)
            m = right & (rb != rs)
            fol.append((reading == rs)[m].mean())
            agr.append(((reading < yr).astype(int) == answer[c])[right].mean())
        agr0 = ((rb < yr).astype(int) == ans_base)[right].mean()
        print(f"{name:<26}{acc:>6.3f}{sh:>9.3f} |          " + " ".join(f"{v:>10.3f}" for v in fol)
              + f" |        {agr0:>6.3f} " + " ".join(f"{v:>10.3f}" for v in agr), flush=True)

    print("\nacc: held-out rank accuracy. u share: share of u inside the reader's weight span (random 2/64")
    print("to 6/64). follows: reading equals the reader's reading of the source, on pairs where the two")
    print("differ. agree: the reported rank, compared with y's rank, gives the network's answer.")
