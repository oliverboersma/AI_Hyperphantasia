"""Train a plain 7-letter network (the `plain7` recipe: 4 layers, d=64, curriculum, 12,000 steps).

    python experiments/readers/train_base.py SEED [STEPS]

Writes .cache/detect/plain7_seed{SEED}_steps{STEPS}_curriculum.pkl (seed 0 is `plain7`).
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hyperphantasia.detect import nets  # noqa: E402

seed = int(sys.argv[1])
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
cfg = nets.NetConfig(kind="plain", max_train_n=7)
out = ROOT / f".cache/detect/plain7_seed{seed}_steps{steps}_curriculum.pkl"
t = time.time()
params, log = nets.train(cfg, steps=steps, seed=seed, log_every=500, curriculum=True,
                         checkpoint=out.with_suffix(".ckpt"))
nets.save(out, cfg, params, log)
print(f"done in {time.time() - t:.0f} s -> {out}", flush=True)
