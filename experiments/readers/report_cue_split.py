"""Step 10b of docs/REVIEW_PLAN.md (exploratory, added after seeing step 10's results).

1. F and F0 separately for group (i), ranks 2-4: is K1's cue effect there at the measure's ceiling?
2. Coupling (step 10 (d)) split by where x is in the base and the source world: both in the middle
   (ranks 2-4), both interior (1-5) but not both middle, or at least one at an end.

    python experiments/readers/report_cue_split.py CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N
PAIRS = 20000  # move-x pairs; only about 2% have x in the middle in both worlds


def f_and_f0(net, rng):
    rows = []
    for r in RC.MIDDLE:
        for c in RC.MIDDLE:
            if r == c:
                continue
            probs = RC.worlds(rng, RC.SIZE)
            xs = [p.order[r] for p in probs]
            first = [RC.filler(p, rng) for p in probs]
            fill = [RC.filler(p, rng) for p in probs]
            F = {}
            for cue in (True, False):
                b2 = [("cue", x, c) for x in xs] if cue else fill
                yes_c = RC.answers(net, probs, [[a, b, ("pos", x, c)] for a, b, x in zip(first, b2, xs)]).mean()
                no_r = 1 - RC.answers(net, probs, [[a, b, ("pos", x, r)] for a, b, x in zip(first, b2, xs)]).mean()
                F[cue] = (yes_c, no_r)
            rows.append((r, c, F))
    return rows


def region(rb, rs):
    if rb in RC.MIDDLE and rs in RC.MIDDLE:
        return "both in the middle (2-4)"
    if 0 < rb < N - 1 and 0 < rs < N - 1:
        return "both interior (1-5), not both middle"
    return "at least one at an end"


def coupling_split(net, U, has_cue, rng):
    """As RC.coupling, plain7's coordinate only, split by region."""
    base, src = RC.move_x_pairs(rng, PAIRS)
    xs = [p.query[0] for p in base]
    ks = [s.rank[x] if rng.random() < 0.5 else p.rank[x] for p, s, x in zip(base, src, xs)]
    fills = [RC.filler(p, rng) for p in base]
    first = [RC.filler(p, rng) for p in base]
    a_base = np.array([int(p.rank[x] == k) for p, x, k in zip(base, xs, ks)])
    a_src = np.array([int(s.rank[x] == k) for s, x, k in zip(src, xs, ks)])
    reg = np.array([region(p.rank[x], s.rank[x]) for p, s, x in zip(base, src, xs)])
    toks_s, hs = RC.site(net, src, [[a, f, ("pos", x, k)] for a, f, x, k in zip(first, fills, xs, ks)])
    src_right = np.asarray(nets.forward(net[1], toks_s, net[0])[0]).argmax(-1) == a_src
    out = {}
    for name, cue in [("no cue", False)] + ([("true cue", True)] if has_cue else []):
        b2 = [("cue", x, p.rank[x]) if cue else f for p, x, f in zip(base, xs, fills)]
        toks_b, hb = RC.site(net, base, [[a, b, ("pos", x, k)] for a, b, x, k in zip(first, b2, xs, ks)])
        ok = (np.asarray(nets.forward(net[1], toks_b, net[0])[0]).argmax(-1) == a_base) & src_right
        follows = np.asarray(RC.patched(net, toks_b, hb, hs, U)).argmax(-1) == a_src
        for g in ("both in the middle (2-4)", "both interior (1-5), not both middle", "at least one at an end"):
            m = ok & (reg == g)
            out[(name, g)] = (follows[m].mean() if m.any() else float("nan"), int(m.sum()), int((reg == g).sum()))
    return out


if __name__ == "__main__":
    rc, rp, _ = nets.load(RC.REF)
    U = RC.plain7_coordinate((rc, rp))
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        net = (cfg, params)
        has_cue = getattr(cfg, "cue_rate", 0.0) > 0
        print(f"\n=== {Path(path).name}", flush=True)
        if has_cue:
            print("\n1. Group (i): yes to 'is x at c?' / no to 'is x at r?', with the cue and without; F, F0")
            rows = f_and_f0(net, np.random.default_rng(2))
            for r, c, F in rows:
                print(f"  r={r} c={c}   cue {F[True][0]:.2f} / {F[True][1]:.2f}   none {F[False][0]:.2f} / "
                      f"{F[False][1]:.2f}   F {np.mean(F[True]):.2f}  F0 {np.mean(F[False]):.2f}")
            print(f"  mean F {np.mean([np.mean(F[True]) for *_, F in rows]):.3f}   "
                  f"mean F0 {np.mean([np.mean(F[False]) for *_, F in rows]):.3f}")
        print("\n2. Report follows the source under a patch of plain7's coordinate, by region")
        print("   (pairs right in both worlds / all pairs in the region)")
        for (cond, g), (v, n, tot) in coupling_split(net, U, has_cue, np.random.default_rng(3)).items():
            print(f"  {cond:<10}{g:<40}{v:.3f}  ({n} / {tot})")
        sys.stdout.flush()
