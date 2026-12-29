"""Step 73, exploration: where do the best networks work out a question about two middle letters?

    python middle_map.py NAME...

5-letter worlds, question about the 2nd and the 4th letter: no fact states the pair and neither letter is at an end. The other world has
the two letters swapped in every fact, with the same layout, so its answer is the opposite. The state of one group of tokens at one layer
is copied from the other world. Printed: the share of answers that follow, and the log-odds change as a share of swapping the whole input.
"""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import nets, world as W

DIR, N = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 600
rng = np.random.default_rng(7373)
P = []
while len(P) < N:
    p = W.sample(rng, 5)
    if p.needs_composition():
        P.append(p)
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    T = np.asarray(nets.encode(cfg, P))
    L, Q = T.shape[1], T.shape[1] - 4
    x, y = (np.array([p.query[k] for p in P])[:, None] for k in (0, 1))
    z = np.array([p.order[2] for p in P])[:, None]
    prem = np.arange(L)[None] < Q
    O = np.where(prem & (T == x), y, np.where(prem & (T == y), x, T))
    run = lambda t, layer=-1, v=None: nets.forward(params, jnp.asarray(t), cfg, layer, *((jnp.arange(L), jnp.asarray(v), jnp.eye(cfg.d)) if v is not None else ()))
    odds = lambda r: np.asarray(r[0])[:, 1] - np.asarray(r[0])[:, 0]
    a, b = run(T), run(O)
    want = 1 - W.labels(P)
    sign = 2. * want - 1
    whole = (sign * (odds(b) - odds(a))).mean()
    print(f"\n{name}: right on {((odds(a) > 0) == (1 - want)).mean():.3f} here and {((odds(b) > 0) == want).mean():.3f} in the other world")
    third = np.arange(L)[None] // 1                                     # premises are triples right before the question
    first = 1                                                          # after the BOS token
    tri = np.where(prem & (np.arange(L)[None] >= first), (np.arange(L)[None] - first) // 3, -1)
    hasz = np.array([[tri[0, i] >= 0 and z[j, 0] in T[j, tri[0] == tri[0, i]] for i in range(L)] for j in range(N)])
    G = {"facts, all": prem & np.ones_like(hasz), "facts with the middle letter": hasz, "  their middle letter": hasz & (T == z), "  their asked letter": hasz & ((T == x) | (T == y)),
         "  their < or >": hasz & (T >= 26), "facts with an end letter": prem & ~hasz & (T != W.PAD)}
    for k, n in enumerate(("?", "x", "y", "=")):
        G[n] = np.broadcast_to(np.arange(L)[None] == Q + k, T.shape)
    G["x and y"] = G["x"] | G["y"]
    print(f"{'copied group':30s}" + "".join(f"{'layer ' + str(l):>14s}" for l in range(cfg.layers + 1)))
    for g, m in G.items():
        row = []
        for l in range(cfg.layers + 1):
            o = odds(run(T, l, np.where(m[..., None], np.asarray(b[1][l]), np.asarray(a[1][l]))))
            row.append(f"{((o > 0) == want).mean():.2f} ({(sign * (o - odds(a))).mean() / whole:+.2f})")
        print(f"{g:30s}" + "".join(f"{r:>14s}" for r in row), flush=True)
