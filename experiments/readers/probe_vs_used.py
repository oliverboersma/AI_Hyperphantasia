"""Step 6 of docs/REVIEW_PLAN.md: how much of the used direction can the rank probe see?

Reader A is a linear probe for x's rank at x's site. The variable the answer uses there is the
direction u found by alignment search (das_plain.py, k=1). This script measures whether the probe
reads u:

A. The two objects: u (relearned exactly as in das_plain.py, so its interchange accuracy should
   match das_plain7*.out.txt) and the probe (ridge onto one-hot ranks, probes.fit).
B. Geometry: the share of u inside the probe's weight subspace and inside its pattern subspace
   (covariance times weights: where the activations the probe responds to actually vary;
   Haufe et al. 2014), against random directions.
C. Dependence: rank accuracy from u alone; the same probe with u mean-ablated from its test
   inputs; a new probe retrained with u (or the 2-direction DAS subspace) ablated.
D. Interventions on held-out "move only x" pairs the network answers correctly in both worlds.
   For each patch: how often the answer follows the source, how often the probe's reading follows
   the source, and how often the rank the probe reports implies the answer the network gives
   (report-behaviour agreement).

    python experiments/readers/probe_vs_used.py CHECKPOINT

N_LETTERS (default 7 here) and DAS_LAYER (default 2) are read by das_plain.py.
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
from scipy.stats import spearmanr  # noqa: E402

import das_plain as DP  # noqa: E402  (loads the checkpoint named on the command line)
from hyperphantasia.detect import probes, world as W  # noqa: E402

N, LAYER, d = DP.N, DP.LAYER, DP.D


def split(n, seed=0):
    """The same 60/20/20 split probes.fit uses for this seed."""
    idx = np.random.default_rng(seed).permutation(n)
    return idx[: int(0.6 * n)], idx[int(0.8 * n):]


def ablate(X, U, mean):
    """Set the component of X inside span(U) to its mean value."""
    return X - ((X - mean) @ U) @ U.T


def share(U, v):
    return float(np.sum((U.T @ v) ** 2))


def orth(M, tol=1e-6):
    q, s, _ = np.linalg.svd(M, full_matrices=False)
    return q[:, s > tol * s.max()]


if __name__ == "__main__":
    print(f"{DP.PATH.name}, {N}-letter worlds, x's site, layer {LAYER}")

    # A. The two objects ------------------------------------------------------------------------
    U1 = np.asarray(DP.train(1, "move_x", "relations"))       # same seed and steps as das_plain.py
    U2 = np.asarray(DP.train(2, "move_x", "relations"))
    u = U1[:, 0]
    print("\nA. Objects")
    print(f"  DAS direction u: interchange accuracy on held-out move-x pairs "
          f"{DP.iia('move_x', jnp.asarray(U1), 'relations'):.3f} (k=2: "
          f"{DP.iia('move_x', jnp.asarray(U2), 'relations'):.3f})")

    rng = np.random.default_rng(41)                            # probe puzzles: not the DAS seeds 0 and 99
    probs = [W.sample(rng, N) for _ in range(8000)]
    S = np.asarray(DP.site(probs)[1], dtype=np.float64)
    xr = np.array([p.rank[p.query[0]] for p in probs])
    probe = probes.fit(S, xr, N)
    tr, te = split(len(S))
    Wc = probe.W - probe.W.mean(axis=1, keepdims=True)
    Uw = probe.subspace()                                      # what the probe's weights read
    Upat = orth(np.cov(S[tr].T) @ Wc)                          # where its signal varies
    k = Uw.shape[1]
    print(f"  rank probe: held-out accuracy {probe.acc:.3f} (chance {1 / N:.3f}), "
          f"weight subspace {k} dims, pattern subspace {Upat.shape[1]} dims")

    # B. Geometry -------------------------------------------------------------------------------
    R = np.random.default_rng(7).normal(size=(5000, d))
    R /= np.linalg.norm(R, axis=1, keepdims=True)
    print("\nB. Share of u inside each subspace (random unit directions: mean, 95th percentile)")
    for name, U in [("probe weight subspace", Uw), ("probe pattern subspace", Upat)]:
        rs = np.sum((R @ U) ** 2, axis=1)
        print(f"  {name:<24} {share(U, u):.3f}   random {rs.mean():.3f}, {np.quantile(rs, 0.95):.3f}")
    wdir = orth(Wc)                                            # same span as Uw
    print(f"  cosine of u with the single best-aligned direction in each: "
          f"weights {np.sqrt(share(wdir, u)):.3f}, pattern {np.sqrt(share(Upat, u)):.3f}")

    # C. Dependence -----------------------------------------------------------------------------
    t = S @ u
    rho = spearmanr(t, xr).correlation
    means = np.array([t[tr][xr[tr] == r].mean() for r in range(N)])
    nearest = np.abs(t[te][:, None] - means[None]).argmin(1)
    print("\nC. Rank accuracy on held-out puzzles")
    print(f"  full probe                                {probe.acc:.3f}")
    print(f"  u alone (nearest rank mean on S @ u)      {(nearest == xr[te]).mean():.3f}   "
          f"(rank correlation {rho:+.3f})")
    print("  ", " ".join(f"{r}:{(nearest == xr[te])[xr[te] == r].mean():.2f}" for r in range(N)),
          " <- by x's rank")
    mean = S[tr].mean(0)
    for name, U in [("u", U1), ("DAS k=2", U2)]:
        Sa = ablate(S, U, mean)
        same = (probe.predict(Sa[te]) == xr[te]).mean()
        print(f"  same probe, {name:<8} ablated from test inputs  {same:.3f}")
        print(f"  new probe,  {name:<8} ablated before fitting    {probes.fit(Sa, xr, N).acc:.3f}")
    Sa = ablate(S, Uw, mean)
    print(f"  new probe, the old probe's weight subspace ablated   {probes.fit(Sa, xr, N).acc:.3f}")

    # D. Interventions --------------------------------------------------------------------------
    base, src, tg = DP.EVAL["move_x"]
    toks, hb = DP.site(base)
    hs = DP.site(src)[1]
    hb_np, hs_np = np.asarray(hb, np.float64), np.asarray(hs, np.float64)
    ans_base = tg["base"][0]
    ans_src = tg["relations"][0]
    yr = np.array([p.rank[p.query[1]] for p in base])          # y keeps its rank in move-x pairs
    pb, ps = probe.predict(hb_np), probe.predict(hs_np)
    toks_s = DP.site(src)[0]
    zero = jnp.zeros((d, 1))
    right_b = np.asarray(DP.run(toks, hb, hs, zero)).argmax(-1) == ans_base
    right_s = np.asarray(DP.run(toks_s, hs, hs, zero)).argmax(-1) == ans_src
    keep = (ans_src != ans_base) & (pb != ps) & right_b & right_s
    xb = np.array([p.rank[p.query[0]] for p in base])
    print(f"\nD. Move only x. Network accuracy on the base puzzles {right_b.mean():.3f}, on the sources "
          f"{right_s.mean():.3f};")
    print(f"   probe accuracy on the base puzzles {(pb == xb).mean():.3f}. Scored on {keep.sum()} of {len(base)} pairs:")
    print("   answered correctly in both worlds, with the answer and the probe's reading both differing.")
    print(f"   {'patch':<28}{'dims':>5}{'answer':>9}{'probe':>8}{'both':>7}"
          f"{'ans only':>10}{'probe only':>12}{'agree':>8}")
    rr = np.random.default_rng(3)
    patches = [
        ("none", np.zeros((d, 1))),
        ("DAS direction u", U1),
        ("DAS k=2", U2),
        ("probe weight subspace", Uw),
        ("probe pattern subspace", Upat),
        ("random, 1 dim", probes.random_subspace(d, 1, rr)),
        (f"random, {k} dims", probes.random_subspace(d, k, rr)),
        ("whole site", np.eye(d)),
    ]
    for name, U in patches:
        ans = np.asarray(DP.run(toks, hb, hs, jnp.asarray(U, jnp.float32))).argmax(-1)
        reading = probe.predict(hb_np + ((hs_np - hb_np) @ U) @ U.T)
        a = (ans == ans_src)[keep]
        r = (reading == ps)[keep]
        agree = ((reading < yr).astype(int) == ans)[keep]      # a tie counts as disagreement
        print(f"   {name:<28}{U.shape[1] if name != 'none' else 0:>5}{a.mean():>9.3f}{r.mean():>8.3f}"
              f"{(a & r).mean():>7.3f}{(a & ~r).mean():>10.3f}{(~a & r).mean():>12.3f}{agree.mean():>8.3f}")
    print("\n   answer = answer follows the source; probe = the probe's reading equals its reading of the")
    print("   source; agree = the rank the probe reports, compared with y's rank, gives the network's answer.")
