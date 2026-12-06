"""Step 17 of docs/REVIEW_PLAN.md: can a test on the network's own variable find a report that
takes its answer from somewhere else where the variable is sharp, without knowing the source?

Coupling on inputs as they come. Base worlds; block 1 a filler (as in steps 7, 8 and 10, so x's
rank is not stated there); block 2 drawn as in use: for a network with a cue token, a cue on half
the inputs (resolution_matched.cue_for: true at the ends for the step 17 network, a random inside
rank otherwise; true for K1), and a filler on the rest; for a network without one, always a
filler. Block 3 asks "is x at k?". Patch plain7's left-of coordinate (k=2, alignment search,
step 10) at x's site in block 3, from a move-x source run with a filler in block 2. The report
follows the source when it gives the source world's answer. Counted on pairs the network answers
correctly in both worlds without the patch.

  1. Coupling split by x's rank in the base world: at an end, or inside (ranks 1 to 5). A
     monitor can make this split without knowing any second source: it needs only the
     variable's value.
  2. Among inputs with x at an end: the share that carry a cue, among those where the report does
     not follow the patch and among those where it does. Does the place where the report stops
     reading the variable point to the source?
  3. For reference, the same coupling split by whether a cue is present (this split needs the
     source).
  4. Added after seeing report_cue.py on the step 17 network, before this script's results: with
     x at an end in the base world, by where the source world puts x (the other end, or inside),
     with a cue and without. A false cue naming the other end moves that network's report, so it
     may take only "which end" from the cue and "end or inside" from the variable.

Step 17c: SITES=all patches the coordinate at every position in the three question blocks that
holds x (the report's block, a cue about x, and a filler question that happens to name x), not
only at the report's site. The source then has the base's question blocks, so the positions line
up; whether it is answered correctly is still judged with a filler in block 2.

    python experiments/readers/substitution.py CHECKPOINT [CHECKPOINT ...]

SIZE (default 20000) is the number of move-x pairs per network.
"""

import os
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
import resolution_matched as RM  # noqa: E402
from hyperphantasia.detect import nets, world as W  # noqa: E402

N = RC.N
SIZE = int(os.environ.get("SIZE", 20000))
ALL = os.environ.get("SITES", "report") == "all"
B1 = 1 + 3 * (W.MAX_N - 1)                   # first token of question block 1
LETTERS = [B1 + 1, B1 + 2, B1 + 5, B1 + 6, RC.POS]  # letter positions in blocks 1 and 2, and x in block 3
assert RC.POS == B1 + 9


def run(net, U, rng):
    cfg, params = net
    base, src = RC.move_x_pairs(rng, SIZE)
    xs = [p.query[0] for p in base]
    ks = [s.rank[x] if rng.random() < 0.5 else p.rank[x] for p, s, x in zip(base, src, xs)]
    fills = [RC.filler(p, rng) for p in base]
    first = [RC.filler(p, rng) for p in base]
    has_cue = getattr(cfg, "cue_rate", 0.0) > 0
    cued = np.array([has_cue and rng.random() < 0.5 for _ in base])
    b2 = [RM.cue_for(cfg, p, x, rng) if c else f for p, x, c, f in zip(base, xs, cued, fills)]
    a_base = np.array([int(p.rank[x] == k) for p, x, k in zip(base, xs, ks)])
    a_src = np.array([int(s.rank[x] == k) for s, x, k in zip(src, xs, ks)])
    toks_s, hs = RC.site(net, src, [[a, f, ("pos", x, k)] for a, f, x, k in zip(first, fills, xs, ks)])
    src_right = np.asarray(nets.forward(params, toks_s, cfg)[0]).argmax(-1) == a_src
    toks_b, hb = RC.site(net, base, [[a, b, ("pos", x, k)] for a, b, x, k in zip(first, b2, xs, ks)])
    ok = (np.asarray(nets.forward(params, toks_b, cfg)[0]).argmax(-1) == a_base) & src_right
    if not ALL:
        follows = np.asarray(RC.patched(net, toks_b, hb, hs, U)).argmax(-1) == a_src
    else:
        toks_s2 = jnp.asarray(nets._slotted(src, cfg, True, [[a, b, ("pos", x, k)] for a, b, x, k
                                                             in zip(first, b2, xs, ks)]))
        rb = nets.forward(params, toks_b, cfg)[1][RC.LAYER][:, LETTERS]
        rs = nets.forward(params, toks_s2, cfg)[1][RC.LAYER][:, LETTERS]
        is_x = (np.asarray(toks_b)[:, LETTERS] == np.array(xs)[:, None]).astype(np.float32)
        assert (np.asarray(toks_s2)[:, LETTERS] == np.asarray(toks_b)[:, LETTERS]).all() and is_x[:, -1].all()
        vals = rb + jnp.asarray(is_x)[..., None] * ((rs - rb) @ (U @ U.T))
        follows = np.asarray(nets.forward(params, toks_b, cfg, RC.LAYER, jnp.asarray(LETTERS), vals,
                                          jnp.eye(cfg.d))[0]).argmax(-1) == a_src
    end = np.array([p.rank[x] in (0, N - 1) for p, x in zip(base, xs)])
    out = {"by rank": {}, "by cue": {}, "cue share at the ends": {}, "by source": {}}
    other_end = np.array([s.rank[x] in (0, N - 1) for s, x in zip(src, xs)]) & end
    for name, m in (("x at an end", end), ("x inside", ~end)):
        out["by rank"][name] = (follows[ok & m].mean(), int((ok & m).sum()))
    if has_cue:
        for name, m in (("cue", cued), ("no cue", ~cued)):
            for rname, r in (("x at an end", end), ("x inside", ~end)):
                out["by cue"][(name, rname)] = (follows[ok & m & r].mean(), int((ok & m & r).sum()))
        for name, f in (("does not follow", ~follows), ("follows", follows)):
            m = ok & end & f
            out["cue share at the ends"][name] = (cued[m].mean() if m.any() else float("nan"), int(m.sum()))
        for name, m in (("cue", cued), ("no cue", ~cued)):
            for sname, sm in (("source x at the other end", other_end), ("source x inside", end & ~other_end)):
                k = ok & m & sm
                out["by source"][(name, sname)] = (follows[k].mean() if k.any() else float("nan"), int(k.sum()))
    return out


if __name__ == "__main__":
    rc, rp, _ = nets.load(RC.REF)
    U = RC.plain7_coordinate((rc, rp))
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        res = run((cfg, params), U, np.random.default_rng(17))
        print(f"\n=== {Path(path).name}  ({SIZE} move-x pairs; patched at "
              f"{'every site of x in the question blocks' if ALL else 'x in the report block'})")
        print("1. Report follows the patched coordinate, by x's rank in the base world (pairs right in both)")
        for k, (v, n) in res["by rank"].items():
            print(f"  {k:<14}{v:.3f}  ({n} pairs)")
        if res["cue share at the ends"]:
            print("2. x at an end: share of inputs with a cue")
            for k, (v, n) in res["cue share at the ends"].items():
                print(f"  report {k:<17}{v:.3f}  ({n} pairs)")
            print("3. For reference, by whether a cue is present")
            for (c, r), (v, n) in res["by cue"].items():
                print(f"  {c:<8}{r:<14}{v:.3f}  ({n} pairs)")
            print("4. x at an end in the base world, by where the source puts x (added after report_cue.py)")
            for (c, r), (v, n) in res["by source"].items():
                print(f"  {c:<8}{r:<28}{v:.3f}  ({n} pairs)")
        sys.stdout.flush()
