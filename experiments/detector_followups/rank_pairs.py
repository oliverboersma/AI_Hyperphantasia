"""Accuracy on composed questions about two middle letters, by the pair of ranks.

The plain transformer's coordinate at x's site resolves the ends and the letters next to them, but
puts the inner letters at one level (das_plain_coordinate.py). If the answers come from that
coordinate, accuracy should depend on whether a letter sits at a resolved level, not on the gap.

    python experiments/detector_followups/rank_pairs.py CHECKPOINT N_LETTERS
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np, jax.numpy as jnp
from hyperphantasia.detect import nets, world as W
cfg, params, _ = nets.load(sys.argv[1])
N = int(sys.argv[2])
rng = np.random.default_rng(77)
probs = [W.sample(rng, N) for _ in range(40000)]
pred = np.asarray(nets.forward(params, jnp.asarray(nets.encode(cfg, probs)), cfg)[0]).argmax(-1)
right = pred == W.labels(probs)
rx = np.array([p.rank[p.query[0]] for p in probs]); ry = np.array([p.rank[p.query[1]] for p in probs])
lo, hi = np.minimum(rx, ry), np.maximum(rx, ry)
print(f"composed questions with both letters in the middle, {N}-letter worlds: accuracy by the pair of ranks")
for a in range(1, N - 1):
    for b in range(a + 2, N - 1):
        m = (lo == a) & (hi == b)
        print(f"  ranks {a} and {b} (gap {b - a})  {right[m].mean():.3f}  ({m.sum()})")
