"""Which layer of x's site carries the answer? Whole-site transplant on "move only x" pairs, per layer.

    python experiments/detector_followups/x_site_layers.py CHECKPOINT N_LETTERS
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import nets, world as W  # noqa: E402

cfg, params, _ = nets.load(Path(sys.argv[1]))
N = int(sys.argv[2])
X = nets.roles(cfg)["X"][0]
rng = np.random.default_rng(5)
base, src = [], []
while len(base) < 4000:
    p = W.sample(rng, N)
    s = W.rank_counterfactual(p, rng)
    if s is not None:
        base.append(p); src.append(s)
tb, ts = jnp.asarray(nets.encode(cfg, base)), jnp.asarray(nets.encode(cfg, src))
lb, _ = nets.forward(params, tb, cfg)
ls, rs = nets.forward(params, ts, cfg)
target = W.labels(src)
ok = (np.asarray(lb).argmax(-1) == W.labels(base)) & (np.asarray(ls).argmax(-1) == target)
print(f"{Path(sys.argv[1]).name}, {N}-letter worlds, {ok.sum()} pairs answered correctly in both worlds")
print("Share of answers that follow the source world after transplanting x's whole site:")
for layer in range(cfg.layers + 1):
    lg, _ = nets.forward(params, tb, cfg, layer, jnp.asarray([X]), rs[layer][:, [X]], jnp.eye(cfg.d))
    print(f"  layer {layer}  {(np.asarray(lg).argmax(-1) == target)[ok].mean():.3f}", flush=True)
