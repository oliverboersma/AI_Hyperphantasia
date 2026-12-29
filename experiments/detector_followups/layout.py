"""Step 73, added after part B: which change of the text, one at a time, breaks the state at x's site (layer 2)?

    python layout.py NAME...

The world, the question and the answer stay the same in every donor. The state of x (or of x and y) is copied from the donor.
"""
import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import nets, world as W

DIR, N = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", 800
rng = np.random.default_rng(int(os.environ.get("SEED", 7375)))
P = []
while len(P) < N:
    p = W.sample(rng, 5)
    if p.needs_composition():
        P.append(p)
FLIP = {W.LT: W.GT, W.GT: W.LT}


def donors(T):
    """T: tokens, BOS, then six places for facts of three tokens, then the question."""
    S = T[:, 1:19].reshape(N, 6, 3)
    x, y, z = (np.array(v) for v in ([p.query[0] for p in P], [p.query[1] for p in P], [p.order[2] for p in P]))
    has = lambda c: (S == c[:, None, None]).any(-1)
    ends = ~has(z) & (S[..., 1] != W.PAD)
    kinds = {"another name for the middle letter": None, "other names for the end letters": None}
    out = {}
    new = np.array([rng.choice([c for c in range(W.LETTERS) if c not in p.order], 3, replace=False) for p in P])
    A = S.copy()
    for i in range(N):
        A[i][A[i] == z[i]] = new[i, 0]
    out["another name for the middle letter"] = A
    A = S.copy()
    for i, p in enumerate(P):
        A[i][A[i] == p.order[0]], A[i][A[i] == p.order[4]] = new[i, 1], new[i, 2]
    out["other names for the end letters"] = A

    def flipped(m):
        A = S.copy()
        for i, k in zip(*np.nonzero(m)):
            a, op, c = A[i, k]
            A[i, k] = c, FLIP[int(op)], a
        return A

    def moved(m):
        """The facts in m trade places among themselves."""
        A = S.copy()
        for i in range(N):
            k = np.nonzero(m[i])[0]
            A[i, k] = S[i, np.roll(k, 1)]
        return A

    out["x's fact with the middle letter written the other way"] = flipped(has(x) & has(z))
    out["y's fact with the middle letter written the other way"] = flipped(has(y) & has(z))
    out["both end facts written the other way"] = flipped(ends)
    out["the two middle facts trade places"] = moved(has(z))
    out["the two end facts trade places"] = moved(ends)
    A = S.copy()
    for i in range(N):
        A[i] = S[i, rng.permutation(6)]
    out["all facts in new places"] = A
    return {k: np.concatenate([T[:, :1], v.reshape(N, 18), T[:, 19:]], 1) for k, v in out.items()}


sign = 2. * W.labels(P) - 1
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    T = np.asarray(nets.encode(cfg, P))
    odds = lambda r: sign * (np.asarray(r[0])[:, 1] - np.asarray(r[0])[:, 0])
    o = odds(nets.forward(params, jnp.asarray(T), cfg))
    print(f"\n{name}: right {(o > 0).mean():.3f}. Copied from the donor into layer 2: x | x and y   (right; median share of the log-odds left)")
    for what, D in donors(T).items():
        r = nets.forward(params, jnp.asarray(D), cfg)
        row = []
        for pos in ([20], [20, 21]):
            q = odds(nets.forward(params, jnp.asarray(T), cfg, 2, jnp.asarray(pos), r[1][2][:, jnp.asarray(pos)], jnp.eye(cfg.d)))
            row.append(f"{(q > 0).mean():.3f} {np.median(q / o):5.2f}")
        print(f"  {what:55s} donor right {(odds(r) > 0).mean():.3f} | " + " | ".join(row), flush=True)
