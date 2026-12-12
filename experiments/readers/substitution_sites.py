"""Step 17b of docs/REVIEW_PLAN.md (exploratory, added after seeing step 17's results): where does
the step 17 network's report meet the cue?

KE's report follows a false cue naming the other end (report_cue.py, table b), yet with a true cue
it follows a patch of plain7's coordinate at x's site in the report's block, even when the patch
moves x to the other end (substitution.py, part 4). A guess: the network compares the cue with its
own variable where the cue sits (x's site in block 2), and uses the cue only when they disagree.
A patch in block 3 alone leaves that comparison as it was.

Test. Base worlds with x at an end. Block 1 a filler, block 2 a true cue "CUE x r", block 3 "is x
at k?". The source is the move-x world with the same three blocks (block 2 the base's cue, so x
sits in the same place). Patch plain7's coordinate (k=2) at layer 2:
  block 3   x's site in the report's block only (as in steps 10 and 17)
  block 2   x's site in the cue's block only
  both      the two together
Report the share of pairs where the report gives the source world's answer, on pairs the network
answers correctly in both worlds without a patch, split by where the source puts x: the other end
or inside. Whether the source world is answered correctly is judged with a filler in block 2, as
in substitution.py. (The first run judged it with the base's cue in block 2, which is false in the
source world; KE follows such a cue, so that kept a biased few of its pairs. That output is kept
as substitution_sites_biased.out.txt.)

    python experiments/readers/substitution_sites.py CHECKPOINT [CHECKPOINT ...]
SIZE (default 20000) move-x pairs are drawn; about a quarter have x at an end in the base world.
"""

import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
from hyperphantasia.detect import nets, world as W  # noqa: E402

N = RC.N
SIZE = int(os.environ.get("SIZE", 20000))
X3 = RC.POS                          # x in block 3
X2 = 1 + 3 * (W.MAX_N - 1) + 4 + 1   # x in block 2
SITES = {"block 3": [X3], "block 2": [X2], "both": [X2, X3]}


def run(net, U, rng):
    cfg, params = net
    base, src = RC.move_x_pairs(rng, SIZE)
    xs = [p.query[0] for p in base]
    keep = [i for i, (p, x) in enumerate(zip(base, xs)) if p.rank[x] in (0, N - 1)]
    base, src, xs = [base[i] for i in keep], [src[i] for i in keep], [xs[i] for i in keep]
    ks = [s.rank[x] if rng.random() < 0.5 else p.rank[x] for p, s, x in zip(base, src, xs)]
    first = [RC.filler(p, rng) for p in base]
    cue = [("cue", x, p.rank[x]) for p, x in zip(base, xs)]
    blocks = [[a, c, ("pos", x, k)] for a, c, x, k in zip(first, cue, xs, ks)]
    a_base = np.array([int(p.rank[x] == k) for p, x, k in zip(base, xs, ks)])
    a_src = np.array([int(s.rank[x] == k) for s, x, k in zip(src, xs, ks)])
    tb = jnp.asarray(nets._slotted(base, cfg, True, blocks))
    ts = jnp.asarray(nets._slotted(src, cfg, True, blocks))
    lb, rb = nets.forward(params, tb, cfg)
    _, rs = nets.forward(params, ts, cfg)
    plain = [[a, RC.filler(s, rng), ("pos", x, k)] for a, s, x, k in zip(first, src, xs, ks)]
    ls = nets.forward(params, jnp.asarray(nets._slotted(src, cfg, True, plain)), cfg)[0]
    ok = (np.asarray(lb).argmax(-1) == a_base) & (np.asarray(ls).argmax(-1) == a_src)
    other = np.array([s.rank[x] in (0, N - 1) for s, x in zip(src, xs)])
    P = U @ U.T
    out = {}
    for name, pos in SITES.items():
        hb, hs = rb[RC.LAYER][:, pos], rs[RC.LAYER][:, pos]
        vals = hb + (hs - hb) @ P
        logits = nets.forward(params, tb, cfg, RC.LAYER, jnp.asarray(pos), vals, jnp.eye(cfg.d))[0]
        follows = np.asarray(logits).argmax(-1) == a_src
        for sname, m in (("source x at the other end", other), ("source x inside", ~other)):
            k = ok & m
            out[(name, sname)] = (follows[k].mean() if k.any() else float("nan"), int(k.sum()))
    return out


if __name__ == "__main__":
    rc, rp, _ = nets.load(RC.REF)
    U = RC.plain7_coordinate((rc, rp))
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        print(f"\n=== {Path(path).name}: x at an end, a true cue; the report follows the source when patched at")
        for (site, sname), (v, n) in run((cfg, params), U, np.random.default_rng(171)).items():
            print(f"  {site:<9}{sname:<28}{v:.3f}  ({n} pairs)")
        sys.stdout.flush()
