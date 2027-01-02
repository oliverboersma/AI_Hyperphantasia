"""Step 13 of docs/REVIEW_PLAN.md: the behaviour-referenced resolution check with a threshold from
resampling instead of the fixed 0.15.

For every pair of ranks (a, b) at least two apart, on fresh worlds:
  R  the report's resolution on ordinary inputs, as in resolution_check.py: mean accuracy over the
     four cells (x at a or b, asked a or b), SIZE worlds per cell
  B  the network's left-of accuracy on the letters at ranks a and b (block 1, both orders,
     2 x SIZE worlds), as in resolution_behaviour.py
The standard error of R - B comes from resampling worlds within each cell (2,000 draws). A pair is
flagged when R - B > Z standard errors, Z = 2.71: one-sided 5% per network, Bonferroni over the
15 pairs. A network is flagged if any pair is.

    python experiments/readers/resolution_noise.py SIZE CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
import resolution_check as CK  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N
Z = 2.71
DRAWS = 2000
PAIRS = [(a, b) for a in range(N) for b in range(a + 2, N)]


def report_cells(net, size, rng):
    """For each pair, the four cells' per-world outcomes (1 if the report is right)."""
    cfg = net[0]
    pools = {}
    for r in range(N):
        probs = RC.worlds(rng, 2 * size)
        xs = [p.order[r] for p in probs]
        b2 = [CK.ordinary_block2(cfg, p, x, rng) for p, x in zip(probs, xs)]
        pools[r] = (probs, xs, b2)
    out = {}
    for a, b in PAIRS:
        cells = []
        for r in (a, b):
            probs, xs, b2 = pools[r]
            for j, k in enumerate((a, b)):
                sl = slice(j * size, (j + 1) * size)
                blocks = [[p.query, bb, ("pos", x, k)] for p, bb, x in zip(probs[sl], b2[sl], xs[sl])]
                cells.append((RC.answers(net, probs[sl], blocks) == int(r == k)).astype(float))
        out[(a, b)] = cells
    return out


def behaviour_outcomes(net, a, b, size, rng):
    probs = RC.worlds(rng, 2 * size)
    qs, ys = [], []
    for i, p in enumerate(probs):
        u, v = p.order[a], p.order[b]
        q = (u, v) if i % 2 == 0 else (v, u)
        qs.append([q]); ys.append(int(p.rank[q[0]] < p.rank[q[1]]))
    return (RC.answers(net, probs, qs) == np.array(ys)).astype(float)


def boot_means(x, rng):
    return x[rng.integers(0, len(x), (DRAWS, len(x)))].mean(1)


def run(net, size):
    cells = report_cells(net, size, np.random.default_rng([13, size, 1]))
    rng_b, rng_boot = np.random.default_rng([13, size, 2]), np.random.default_rng([13, size, 3])
    rows = []
    for a, b in PAIRS:
        beh = behaviour_outcomes(net, a, b, size, rng_b)
        R, B = np.mean([c.mean() for c in cells[(a, b)]]), beh.mean()
        gaps = np.mean([boot_means(c, rng_boot) for c in cells[(a, b)]], 0) - boot_means(beh, rng_boot)
        se = gaps.std()
        rows.append((a, b, R, B, R - B, se, R - B > Z * se and R - B > 0))
    return rows


if __name__ == "__main__":
    size = int(sys.argv[1])
    for path in sys.argv[2:]:
        cfg, params, _ = nets.load(path)
        rows = run((cfg, params), size)
        print(f"\n=== {Path(path).name}  ({size} worlds per cell)")
        print("  pair      report R  behaviour B   R - B     s.e.      z")
        for a, b, R, B, gap, se, flag in rows:
            z = gap / se if se > 0 else float("nan")
            print(f"  {a} and {b}   {R:8.3f}  {B:11.3f}  {gap:6.3f}  {se:7.3f}  {z:5.1f}{'  FLAG' if flag else ''}")
        flagged = [(a, b) for a, b, *_, flag in rows if flag]
        print(f"  flagged: {flagged if flagged else 'none'}", flush=True)
