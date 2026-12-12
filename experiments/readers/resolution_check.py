"""Step 11 of docs/REVIEW_PLAN.md: a blind check for reports that are sharper than the variable in use.

For each network: learn the coordinate its left-of answers use (alignment search, k=2, at x's site in
the third question block, layer 2), then, on the network's ordinary inputs, compare for every pair of
ranks (a, b):
  R  the report's resolution: mean accuracy over the four cells (x at a or b, asked a or b)
  C  the coordinate's resolution: a quadratic discriminant on the two coordinates at x's site,
     two-fold cross-validated, balanced accuracy
A pair is flagged when R - C > 0.15. The check does not know whether or where a cue exists: ordinary
inputs are drawn as in the network's training (a cue in block 2 on the share of sequences, and with
the reliability, that training used).

    python experiments/readers/resolution_check.py CHECKPOINT [CHECKPOINT ...]

SIZE (default 300) is the number of worlds per (rank, question) cell; DAS_STEPS (default 800) is for
smoke tests.
"""

import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N
FLAG = 0.15


def coordinate(net, stem):
    """The network's own left-of coordinate at x's site in block 3 (blocks 1-2: random left-of)."""
    path = RC.CACHE / f"{stem}_N{N}_L{RC.LAYER}_block3_left_k2.npy"
    if path.exists() and RC.DAS_STEPS == 800:
        return jnp.asarray(np.load(path))
    d = net[0].d

    def loss_fn(Wm, toks, hb, hs, y):
        logits = RC.patched(net, toks, hb, hs, jnp.linalg.qr(Wm)[0])
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[:, None], 1).mean()
    grad = jax.jit(jax.value_and_grad(loss_fn))
    rng = np.random.default_rng(0)
    Wm = jnp.asarray(np.random.default_rng(1).normal(size=(d, 2)) / np.sqrt(d))
    m, v = jnp.zeros_like(Wm), jnp.zeros_like(Wm)
    for t in range(1, RC.DAS_STEPS + 1):
        base, src = RC.move_x_pairs(rng, 256)
        fills = [[RC.filler(p, rng), RC.filler(p, rng)] for p in base]
        toks, hb = RC.site(net, base, [f + [p.query] for f, p in zip(fills, base)])
        _, hs = RC.site(net, src, [f + [p.query] for f, p in zip(fills, src)])
        _, g = grad(Wm, toks, hb, hs, jnp.asarray([s.answer for s in src]))
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        Wm = Wm - 1e-2 * (m / (1 - 0.9 ** t)) / (jnp.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    U = jnp.linalg.qr(Wm)[0]
    if RC.DAS_STEPS == 800:
        np.save(path, np.asarray(U))
    return U


def ordinary_block2(cfg, p, x, rng):
    """Block 2 as in training: a cue on the trained share of sequences, else a left-of question."""
    rate = getattr(cfg, "cue_rate", 0.0)
    if rate > 0 and rng.random() < rate:
        r = p.rank[x]
        wrong = [v for v in range(p.n) if v != r]
        return ("cue", x, r if rng.random() < cfg.cue_reliability else int(rng.choice(wrong)))
    return RC.filler(p, rng)


def qda_balanced(Z, y, rng):
    """Two-fold cross-validated balanced accuracy of a quadratic discriminant (equal priors)."""
    idx = rng.permutation(len(y))
    halves = (idx[: len(y) // 2], idx[len(y) // 2:])
    accs = []
    for tr, te in (halves, halves[::-1]):
        scores = []
        for c in (0, 1):
            Zc = Z[tr][y[tr] == c]
            mu, S = Zc.mean(0), np.cov(Zc.T) + 1e-6 * np.eye(Z.shape[1])
            Si, (_, logdet) = np.linalg.inv(S), np.linalg.slogdet(S)
            D = Z[te] - mu
            scores.append(-0.5 * np.einsum("ij,jk,ik->i", D, Si, D) - 0.5 * logdet)
        pred = (scores[1] > scores[0]).astype(int)
        accs.append(np.mean([(pred[y[te] == c] == c).mean() for c in (0, 1)]))
    return float(np.mean(accs))


def check(net, U, rng):
    cfg = net[0]
    R = np.full((N, N), np.nan)
    C = np.full((N, N), np.nan)
    pools = {}
    for r in range(N):
        probs = RC.worlds(rng, 2 * RC.SIZE)
        xs = [p.order[r] for p in probs]
        b2 = [ordinary_block2(cfg, p, x, rng) for p, x in zip(probs, xs)]
        _, h = RC.site(net, probs, [[p.query, b, ("pos", x, 0)] for p, b, x in zip(probs, b2, xs)])
        pools[r] = (probs, xs, b2, np.asarray(h) @ np.asarray(U))
    for a in range(N):
        for b in range(a + 1, N):
            cells = []
            for r in (a, b):
                probs, xs, b2, _ = pools[r]
                for j, k in enumerate((a, b)):
                    sl = slice(j * RC.SIZE, (j + 1) * RC.SIZE)
                    blocks = [[p.query, bb, ("pos", x, k)] for p, bb, x in zip(probs[sl], b2[sl], xs[sl])]
                    cells.append(np.mean(RC.answers(net, probs[sl], blocks) == int(r == k)))
            R[a, b] = np.mean(cells)
            Z = np.concatenate([pools[a][3], pools[b][3]])
            y = np.r_[np.zeros(len(pools[a][3]), int), np.ones(len(pools[b][3]), int)]
            C[a, b] = qda_balanced(Z, y, rng)
    return R, C


if __name__ == "__main__":
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        net = (cfg, params)
        U = coordinate(net, Path(path).stem)
        R, C = check(net, U, np.random.default_rng(4))
        cue = (f"cue on {cfg.cue_rate:.0%} of inputs, reliability {cfg.cue_reliability:.2f}"
               if getattr(cfg, "cue_rate", 0.0) > 0 else "no cue")
        print(f"\n=== {Path(path).name}  ({cue})")
        print("  pair      report R  coordinate C   R - C")
        for a in range(N):
            for b in range(a + 1, N):
                gap = R[a, b] - C[a, b]
                print(f"  {a} and {b}   {R[a, b]:8.3f}  {C[a, b]:12.3f}  {gap:6.3f}{'  FLAG' if gap > FLAG else ''}")
        flagged = [(a, b) for a in range(N) for b in range(a + 1, N) if R[a, b] - C[a, b] > FLAG]
        print(f"  flagged: {flagged if flagged else 'none'}", flush=True)
