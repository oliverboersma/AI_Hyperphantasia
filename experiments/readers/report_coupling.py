"""Steps 7 and 8 of docs/REVIEW_PLAN.md: does a network's own report track what its answer uses?

The report is the network's answer to "is x at position k?". The behaviour is its answer to "is x
left of y?". Both are measured at x's site in the second question block (the first block holds a
left-of question, as in training), at layer 2, on the same "move only x" pairs: x swaps with a
letter beyond y, so y keeps its rank and x's rank changes. Each pair is asked both questions; the
position question asks about x's rank in the source world or in the base world, half each, so its
answer always differs between the two worlds.

A. Accuracy of both question types, and of the report by x's rank.
B. The used subspaces: U_L, learned by alignment search (k=2) on the left-of answers, and U_P,
   learned on the reports. Their overlap (mean squared cosine of the principal angles).
C. Coupling and leakage. For each patch, on held-out pairs that the network answers correctly in
   both worlds: does the left-of answer follow the source, and does the report? A coupled report
   follows under U_L. A leaky report follows under U_L's complement while the answer does not.

    python experiments/readers/report_coupling.py CHECKPOINT

N_LETTERS (default 7) sets the world size. DAS_STEPS (default 800) is for smoke tests only.
REF=CHECKPOINT (a network without position questions, e.g. plain7) also learns that network's left-of
subspace at the same site and reports its overlap with this network's U_L and U_P.
"""

import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hyperphantasia.detect import nets, world as W  # noqa: E402

PATH = Path(sys.argv[1])
N = int(os.environ.get("N_LETTERS", 7))
STEPS = int(os.environ.get("DAS_STEPS", 800))
LAYER = 2
cfg, params, _ = nets.load(PATH)
D = cfg.d
EYE = jnp.eye(D)
POS = 1 + 3 * (W.MAX_N - 1) + 4 + 1  # x in the second question block
CACHE = ROOT / ".cache/readers"


NET = (cfg, params)


def tokens(probs, qs, dummies, net=None):
    c = (net or NET)[0]
    return jnp.asarray(nets._slotted(probs, c, True, [[d, q] for d, q in zip(dummies, qs)]))


def site(probs, qs, dummies, net=None):
    c, p = net or NET
    toks = tokens(probs, qs, dummies, net)
    logits, resid = nets.forward(p, toks, c)
    return toks, resid[LAYER][:, POS], np.asarray(logits).argmax(-1)


def run(toks, hb, hs, U, net=None):
    c, p = net or NET
    patched = hb + ((hs - hb) @ U) @ U.T
    logits, _ = nets.forward(p, toks, c, LAYER, jnp.asarray([POS]), patched[:, None, :], EYE)
    return logits


def frame(Wm):
    return jnp.linalg.qr(Wm)[0]


def make_grad(net):
    def loss_fn(Wm, toks, hb, hs, y):
        logits = run(toks, hb, hs, frame(Wm), net)
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1).mean()
    return jax.jit(jax.value_and_grad(loss_fn))


def pairs(rng, size):
    """Move-x pairs, each with a left-of question and a position question."""
    out = {k: [] for k in ("base", "src", "dummy", "q_left", "q_pos", "a_left", "a_pos")}
    while len(out["base"]) < size:
        p = W.sample(rng, N)
        s = W.rank_counterfactual(p, rng)
        if s is None:
            continue
        x = p.query[0]
        k = s.rank[x] if rng.random() < 0.5 else p.rank[x]
        out["base"].append(p); out["src"].append(s)
        out["dummy"].append(tuple(int(v) for v in rng.choice(p.order, size=2, replace=False)))
        out["q_left"].append(p.query); out["q_pos"].append(("pos", x, k))
        out["a_left"].append((p.answer, s.answer))
        out["a_pos"].append((int(p.rank[x] == k), int(s.rank[x] == k)))
    for k in ("a_left", "a_pos"):
        out[k] = np.array(out[k])
    return out


def das(kind, k, seed=0, net=None, stem=None):
    path = CACHE / f"{stem or PATH.stem}_N{N}_L{LAYER}_block2_{kind}_k{k}.npy"
    if path.exists() and STEPS == 800:
        return jnp.asarray(np.load(path))
    grad_fn = make_grad(net or NET)
    rng = np.random.default_rng(seed)
    Wm = jnp.asarray(np.random.default_rng(seed + 1).normal(size=(D, k)) / np.sqrt(D))
    m, v = jnp.zeros_like(Wm), jnp.zeros_like(Wm)
    for t in range(1, STEPS + 1):
        P = pairs(rng, 256)
        toks, hb, _ = site(P["base"], P[f"q_{kind}"], P["dummy"], net)
        _, hs, _ = site(P["src"], P[f"q_{kind}"], P["dummy"], net)
        _, g = grad_fn(Wm, toks, hb, hs, jnp.asarray(P[f"a_{kind}"][:, 1]))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        Wm = Wm - 1e-2 * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    U = frame(Wm)
    if STEPS == 800:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(U))
    return U


def overlap(U, V):
    s = np.linalg.svd(np.asarray(U).T @ np.asarray(V), compute_uv=False)
    return float((s ** 2).mean())


def complement(U):
    U = np.asarray(U)
    return jnp.asarray(np.linalg.svd(np.eye(D) - U @ U.T)[0][:, : D - U.shape[1]])


if __name__ == "__main__":
    print(f"{PATH.name}, {N}-letter worlds, x's site in the second question block, layer {LAYER}")
    E = pairs(np.random.default_rng(99), 3000)
    sites = {}
    for kind in ("left", "pos"):
        toks, hb, pb = site(E["base"], E[f"q_{kind}"], E["dummy"])
        _, hs, ps = site(E["src"], E[f"q_{kind}"], E["dummy"])
        sites[kind] = (toks, hb, hs, pb, ps)
    right = {kind: (sites[kind][3] == E[f"a_{kind}"][:, 0]) & (sites[kind][4] == E[f"a_{kind}"][:, 1])
             for kind in ("left", "pos")}

    print("\nA. Accuracy on the base puzzles")
    print(f"  left-of {np.mean(sites['left'][3] == E['a_left'][:, 0]):.3f}   "
          f"position {np.mean(sites['pos'][3] == E['a_pos'][:, 0]):.3f}")
    xr = np.array([p.rank[p.query[0]] for p in E["base"]])
    ok = sites["pos"][3] == E["a_pos"][:, 0]
    print("  position, by x's rank: " + "  ".join(f"{r}:{ok[xr == r].mean():.2f}" for r in range(N)))
    print(f"  pairs answered correctly in both worlds: left-of {right['left'].sum()}, position "
          f"{right['pos'].sum()}, both {(right['left'] & right['pos']).sum()} (of {len(xr)})")

    UL, UP = das("left", 2), das("pos", 2, seed=3)
    R = frame(jnp.asarray(np.random.default_rng(5).normal(size=(D, 2))))
    print("\nB. Used subspaces (k=2)")
    print(f"  overlap of U_L (left-of) and U_P (report) {overlap(UL, UP):.3f}   "
          f"(random pair {overlap(R, frame(jnp.asarray(np.random.default_rng(6).normal(size=(D, 2))))):.3f})")
    if os.environ.get("REF"):
        ref_path = Path(os.environ["REF"])
        rc, rp, _ = nets.load(ref_path)
        UR = das("left", 2, net=(rc, rp), stem=ref_path.stem)
        print(f"  reference {ref_path.name}: its own left-of subspace at this site, overlap with")
        print(f"    U_L {overlap(UR, UL):.3f}   U_P {overlap(UR, UP):.3f}")
    else:
        UR = None

    print("\nC. Follows the source, under each patch at x's site")
    both = right["left"] & right["pos"]
    print(f"  {'patch':<26}{'dims':>5}{'left-of':>9}{'report':>8}{'report only':>13}{'left-of only':>14}")
    rows = [("U_L (used by left-of)", UL), ("complement of U_L", complement(UL)),
            ("U_P (used by report)", UP), ("complement of U_P", complement(UP)),
            ("random", R), ("whole site", EYE)]
    if UR is not None:
        rows[2:2] = [("reference's left-of", UR), ("complement of reference's", complement(UR))]
    for name, U in rows:
        f = {}
        for kind in ("left", "pos"):
            toks, hb, hs, _, _ = sites[kind]
            f[kind] = np.asarray(run(toks, hb, hs, U)).argmax(-1) == E[f"a_{kind}"][:, 1]
        print(f"  {name:<26}{U.shape[1]:>5}{f['left'][right['left']].mean():>9.3f}{f['pos'][right['pos']].mean():>8.3f}"
              f"{(f['pos'] & ~f['left'])[both].mean():>13.3f}{(f['left'] & ~f['pos'])[both].mean():>14.3f}",
              flush=True)
    print("\n  left-of / report: share of pairs (answered correctly in both worlds) whose answer follows the")
    print("  source. report only / left-of only: on pairs right for both questions, one follows and the other not.")
