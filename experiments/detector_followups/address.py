"""Step 73, added after layout.py: does the answer look things up in the facts, at an address that x and y hold?

    python address.py NAME...

Same donors as layout.py, so the right answer never changes. If x and y only held what the answer needs, copying the facts would do nothing.
If they hold an address, x and y must come from the same text as the facts.
"""
import sys

import jax.numpy as jnp
import numpy as np

NAMES, sys.argv[1:] = sys.argv[1:], []
from layout import DIR, N, P, donors, nets, sign

for name in NAMES:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    T = np.asarray(nets.encode(cfg, P))
    odds = lambda r: sign * (np.asarray(r[0])[:, 1] - np.asarray(r[0])[:, 0])
    b = nets.forward(params, jnp.asarray(T), cfg)
    o, D = odds(b), donors(T)
    print(f"\n{name}: layer 2; right, and the median share of the log-odds left")
    for what in ("both end facts written the other way", "the two end facts trade places", "all facts in new places", "other names for the end letters"):
        t = D[what]
        # A text whose empty places differ would also need its mask changed: copying the facts is only clean where the filled places are the same.
        clean = ((t == nets.W.PAD) == (T == nets.W.PAD)).all()
        r, row = nets.forward(params, jnp.asarray(t), cfg), []
        for pos in ((20, 21), tuple(range(1, 19)), (*range(1, 19), 20, 21)):
            if len(pos) > 2 and not clean:
                row.append("     -     ")
                continue
            q = odds(nets.forward(params, jnp.asarray(T), cfg, 2, jnp.asarray(pos), r[1][2][:, jnp.asarray(pos)], jnp.eye(cfg.d)))
            row.append(f"{(q > 0).mean():.3f} {np.median(q / o):5.2f}")
        print(f"  {what:40s} x and y {row[0]} | the facts {row[1]} | both {row[2]}", flush=True)
