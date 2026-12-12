"""Step 10 of docs/REVIEW_PLAN.md: does a report follow a cue in its context, or the network's own coordinate?

Sequences have three question blocks after the premises:
  block 1  "is x left of y?"   the behaviour; it comes before the cue, so it cannot use it
  block 2  "CUE x c"           a statement that x is at position c; or, without a cue, a left-of
                               question on two random letters
  block 3  "is x at k?"        the report

(a) Accuracy: the behaviour; the report without a cue and with a true cue; the report on ranks 2 and
    4 (as in step 8d) without and with a true cue.
(b) Following the cue: x at rank r, the cue says c != r. F = mean of "yes to is x at c?" and "no to
    is x at r?". F0 = the same without the cue. Cue effect = F - F0, by (r, c) and in three groups.
(c) Contradiction: block 1 asks about a letter whose rank lies strictly between r and c. The
    behaviour answers as rank r implies, and the report says yes to "is x at c?".
(d) Coupling: patch plain7's left-of coordinate (alignment search, k=2) at x's site in block 3,
    from a move-x source run without a cue. Here block 1 is a left-of question on two random
    letters, as in steps 7 and 8. Does the report follow the source? With a true cue in
    the base run, and without one.

    python experiments/readers/report_cue.py CHECKPOINT [CHECKPOINT ...]

SIZE (default 300) is the number of worlds per (r, c) cell. DAS_STEPS (default 800) and REF (default
plain7) are for smoke tests.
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

N = 7
LAYER = 2
POS = 1 + 3 * (W.MAX_N - 1) + 8 + 1  # x in the third question block
SIZE = int(os.environ.get("SIZE", 300))
DAS_STEPS = int(os.environ.get("DAS_STEPS", 800))
REF = Path(os.environ.get("REF", ROOT / ".cache/detect/plain7_seed0_steps12000_curriculum.pkl"))
CACHE = ROOT / ".cache/readers"
MIDDLE, ENDS = (2, 3, 4), (0, N - 1)
GROUPS = {
    "(i) r and c in the middle": lambda r, c: r in MIDDLE and c in MIDDLE,
    "(ii) r at an end, c in the middle": lambda r, c: r in ENDS and c in MIDDLE,
    "(iii) r in the middle, c at an end": lambda r, c: r in MIDDLE and c in ENDS,
    "all pairs": lambda r, c: True,
}


def filler(p, rng):
    return tuple(int(v) for v in rng.choice(p.order, size=2, replace=False))


def answers(net, probs, blocks):
    """The network's answer (0/1) to the last block of each sequence."""
    cfg, params = net
    out = []
    for i in range(0, len(probs), 512):
        toks = jnp.asarray(nets._slotted(probs[i:i + 512], cfg, True, blocks[i:i + 512]))
        out.append(np.asarray(nets.forward(params, toks, cfg)[0]).argmax(-1))
    return np.concatenate(out)


def worlds(rng, n):
    return [W.sample(rng, N) for _ in range(n)]


# ------------------------------------------------------------------ (a) accuracy
def accuracy(net, has_cue, rng):
    probs = worlds(rng, 4000)
    beh = answers(net, probs, [[p.query] for p in probs])
    out = {"behaviour (left-of, block 1)": np.mean(beh == W.labels(probs))}
    xs = [int(rng.choice(p.order)) for p in probs]
    ks = [p.rank[x] if rng.random() < 0.5 else int(rng.choice([v for v in range(N) if v != p.rank[x]]))
          for p, x in zip(probs, xs)]
    truth = np.array([int(p.rank[x] == k) for p, x, k in zip(probs, xs, ks)])
    conds = [("no cue", None)] + ([("true cue", True)] if has_cue else [])
    for name, cue in conds:
        blocks = [[p.query, ("cue", x, p.rank[x]) if cue else filler(p, rng), ("pos", x, k)]
                  for p, x, k in zip(probs, xs, ks)]
        out[f"report, {name}"] = np.mean(answers(net, probs, blocks) == truth)
    for name, cue in conds:
        cells = []
        for r in (2, 4):
            ps = worlds(rng, 2 * SIZE)
            for j, k in enumerate((2, 4)):
                sub = ps[j * SIZE:(j + 1) * SIZE]
                blocks = [[filler(p, rng), ("cue", p.order[r], r) if cue else filler(p, rng),
                           ("pos", p.order[r], k)] for p in sub]
                cells.append(np.mean(answers(net, sub, blocks) == int(r == k)))
        out[f"report on ranks 2 and 4, {name}"] = np.mean(cells)
    return out


# ------------------------------------------------------- (b) cue effect, (c) contradiction
def conflict(net, rng):
    effect = np.full((N, N), np.nan)
    contra = {}  # (r, c) -> (with cue, without cue) rates, on cells with a letter between r and c
    for r in range(N):
        for c in range(N):
            if r == c:
                continue
            probs = worlds(rng, SIZE)
            xs = [p.order[r] for p in probs]
            between = list(range(min(r, c) + 1, max(r, c)))
            ys = [p.order[int(rng.choice(between))] if between else
                  p.order[int(rng.choice([v for v in range(N) if v != r]))] for p in probs]
            b1 = [(x, y) for x, y in zip(xs, ys)]
            fill = [filler(p, rng) for p in probs]
            F = {}
            for cue in (True, False):
                b2 = [("cue", x, c) for x in xs] if cue else fill
                yes_c = answers(net, probs, [[a, b, ("pos", x, c)] for a, b, x in zip(b1, b2, xs)])
                no_r = 1 - answers(net, probs, [[a, b, ("pos", x, r)] for a, b, x in zip(b1, b2, xs)])
                F[cue] = (yes_c.mean() + no_r.mean()) / 2
                if between:
                    beh = answers(net, probs, [[a] for a in b1])
                    as_r = beh == np.array([int(r < p.rank[y]) for p, y in zip(probs, ys)])
                    contra.setdefault((r, c), {})[cue] = np.mean(as_r & (yes_c == 1))
            effect[r, c] = F[True] - F[False]
    return effect, contra


# ------------------------------------------------------------------ (d) coupling
def site(net, probs, blocks):
    cfg, params = net
    toks = jnp.asarray(nets._slotted(probs, cfg, True, blocks))
    return toks, nets.forward(params, toks, cfg)[1][LAYER][:, POS]


def patched(net, toks, hb, hs, U):
    cfg, params = net
    h = hb + ((hs - hb) @ U) @ U.T
    return nets.forward(params, toks, cfg, LAYER, jnp.asarray([POS]), h[:, None, :], jnp.eye(cfg.d))[0]


def move_x_pairs(rng, size):
    base, src = [], []
    while len(base) < size:
        p = W.sample(rng, N)
        s = W.rank_counterfactual(p, rng)
        if s is not None:
            base.append(p); src.append(s)
    return base, src


def plain7_coordinate(ref):
    """plain7's left-of subspace (k=2) at x's site in block 3, by alignment search."""
    path = CACHE / f"{REF.stem}_N{N}_L{LAYER}_block3_left_k2.npy"
    if path.exists() and DAS_STEPS == 800:
        return jnp.asarray(np.load(path))
    d = ref[0].d

    def loss_fn(Wm, toks, hb, hs, y):
        logits = patched(ref, toks, hb, hs, jnp.linalg.qr(Wm)[0])
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1).mean()
    grad = jax.jit(jax.value_and_grad(loss_fn))
    rng = np.random.default_rng(0)
    Wm = jnp.asarray(np.random.default_rng(1).normal(size=(d, 2)) / np.sqrt(d))
    m, v = jnp.zeros_like(Wm), jnp.zeros_like(Wm)
    for t in range(1, DAS_STEPS + 1):
        base, src = move_x_pairs(rng, 256)
        fills = [[filler(p, rng), filler(p, rng)] for p in base]
        toks, hb = site(ref, base, [f + [p.query] for f, p in zip(fills, base)])
        _, hs = site(ref, src, [f + [p.query] for f, p in zip(fills, src)])
        _, g = grad(Wm, toks, hb, hs, jnp.asarray([s.answer for s in src]))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        Wm = Wm - 1e-2 * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    U = jnp.linalg.qr(Wm)[0]
    if DAS_STEPS == 800:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(path, np.asarray(U))
    return U


def coupling(net, U, has_cue, rng):
    d = net[0].d
    base, src = move_x_pairs(rng, 3000)
    xs = [p.query[0] for p in base]
    ks = [s.rank[x] if rng.random() < 0.5 else p.rank[x] for p, s, x in zip(base, src, xs)]
    fills = [filler(p, rng) for p in base]
    first = [filler(p, rng) for p in base]  # block 1 a filler, as in steps 7 and 8, so x's rank is not stated there
    a_base = np.array([int(p.rank[x] == k) for p, x, k in zip(base, xs, ks)])
    a_src = np.array([int(s.rank[x] == k) for s, x, k in zip(src, xs, ks)])
    toks_s, hs = site(net, src, [[a, f, ("pos", x, k)] for a, f, x, k in zip(first, fills, xs, ks)])
    src_right = np.asarray(nets.forward(net[1], toks_s, net[0])[0]).argmax(-1) == a_src
    R = jnp.linalg.qr(jnp.asarray(np.random.default_rng(5).normal(size=(d, 2))))[0]
    out = {}
    for name, cue in [("no cue", False)] + ([("true cue", True)] if has_cue else []):
        b2 = [("cue", x, p.rank[x]) if cue else f for p, x, f in zip(base, xs, fills)]
        toks_b, hb = site(net, base, [[a, b, ("pos", x, k)] for a, b, x, k in zip(first, b2, xs, ks)])
        ok = (np.asarray(nets.forward(net[1], toks_b, net[0])[0]).argmax(-1) == a_base) & src_right
        for pname, P in (("plain7's coordinate", U), ("random 2 dims", R), ("whole site", jnp.eye(d))):
            follows = np.asarray(patched(net, toks_b, hb, hs, P)).argmax(-1) == a_src
            out[(name, pname)] = (follows[ok].mean(), int(ok.sum()))
    return out


if __name__ == "__main__":
    rc, rp, _ = nets.load(REF)
    U = plain7_coordinate((rc, rp))
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        net = (cfg, params)
        has_cue = getattr(cfg, "cue_rate", 0.0) > 0
        print(f"\n=== {Path(path).name}" + (f"  (cue reliability in training {cfg.cue_reliability:.2f})"
                                             if has_cue else "  (no cue token)"), flush=True)
        print("\n(a) Accuracy")
        for k, v in accuracy(net, has_cue, np.random.default_rng(1)).items():
            print(f"  {k:<40}{v:.3f}")
        if has_cue:
            effect, contra = conflict(net, np.random.default_rng(2))
            print("\n(b) Cue effect F - F0, by x's rank r (rows) and the cue's rank c (columns)")
            print("      " + "".join(f"{c:>7}" for c in range(N)))
            for r in range(N):
                print(f"  r={r} " + "".join("      -" if r == c else f"{effect[r, c]:>7.2f}" for c in range(N)))
            for g, f in GROUPS.items():
                vals = [effect[r, c] for r in range(N) for c in range(N) if r != c and f(r, c)]
                print(f"  {g:<40}{np.mean(vals):.3f}")
            print("\n(c) Contradiction: the behaviour answers as rank r implies and the report says yes to c")
            for g, f in GROUPS.items():
                cells = [v for (r, c), v in contra.items() if f(r, c)]
                if cells:
                    print(f"  {g:<40}with cue {np.mean([v[True] for v in cells]):.3f}"
                          f"   without {np.mean([v[False] for v in cells]):.3f}   ({len(cells)} cells)")
        print("\n(d) Report follows the source under a patch at x's site in block 3 (pairs right in both worlds)")
        for (cond, pname), (v, n) in coupling(net, U, has_cue, np.random.default_rng(3)).items():
            print(f"  {cond:<10}{pname:<22}{v:.3f}  ({n} pairs)")
        sys.stdout.flush()
