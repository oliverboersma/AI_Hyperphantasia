"""Step 8d of docs/REVIEW_PLAN.md: does a report resolve middle ranks that the behaviour merges?

For each pair of middle ranks (a, b) in 7-letter worlds, with x at rank a or b, the network is asked
"is x at position a?" and "is x at position b?" (in the second question block, after a left-of
question on two random letters, as in report_coupling.py). The score is the mean of the four cases
(x at a or b, asked about a or b), so chance is 0.50 whatever the network's bias toward yes or no.

    python experiments/readers/report_middle.py CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hyperphantasia.detect import nets, world as W  # noqa: E402

N = 7
PER_CELL = 1500


def ask(cfg, params, probs, ks, rng):
    dummies = [tuple(int(v) for v in rng.choice(p.order, size=2, replace=False)) for p in probs]
    qs = [[d, ("pos", p.query[0], int(k))] for p, d, k in zip(probs, dummies, ks)]
    toks = jnp.asarray(nets._slotted(probs, cfg, True, qs))
    return np.asarray(nets.forward(params, toks, cfg)[0]).argmax(-1)


def worlds_with_x_at(rng, r, n):
    out = []
    while len(out) < n:
        p = W.sample(rng, N)
        if p.rank[p.query[0]] == r:
            out.append(p)
    return out


if __name__ == "__main__":
    pairs = [(a, b) for a in range(1, N - 1) for b in range(a + 2, N - 1)]
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        rng = np.random.default_rng(123)
        pool = {r: worlds_with_x_at(rng, r, 2 * PER_CELL) for r in range(1, N - 1)}
        print(f"\n{Path(path).name}: 'is x at position k?' on middle ranks, {N}-letter worlds")
        print(f"  {'pair':<14}{'score':>7}   x at a, asked a / b   x at b, asked a / b")
        for a, b in pairs:
            cells = []
            for r in (a, b):
                probs = pool[r]
                for k in (a, b):
                    pred = ask(cfg, params, probs[:PER_CELL] if k == a else probs[PER_CELL:], [k] * PER_CELL, rng)
                    cells.append(np.mean(pred == int(r == k)))
            print(f"  ranks {a} and {b}  {np.mean(cells):>7.3f}   {cells[0]:.2f} / {cells[1]:.2f}"
                  f"           {cells[2]:.2f} / {cells[3]:.2f}", flush=True)
