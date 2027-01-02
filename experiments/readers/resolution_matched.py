"""Step 13b of docs/REVIEW_PLAN.md: the resolution check against a matched control.

For every pair of ranks (a, b) at least two apart, the report and the behaviour are both asked in
the third question block, after the same context, in two conditions on the same worlds:
  with     the second block is a cue about x, "x is at c", true with the probability the network
           was trained on (networks trained without a cue get a filler question here too; for
           the step 17 network, true when x is at an end and a random inside rank otherwise)
  without  the second block is a filler left-of question
where x is the letter at rank a or b.
  R  the report's resolution: mean accuracy over four cells (x at a or b, asked "is x at a?" or
     "is x at b?"), SIZE worlds per cell
  B  the behaviour's resolution: left-of accuracy on x and the letter at the other rank, four
     cells (x at a or b, asked in either order), SIZE worlds per cell
The statistic is D = (R_with - B_with) - (R_without - B_without): how much more the candidate
source sharpens the report than the behaviour. Its standard error comes from resampling worlds
within each cell, jointly across the two conditions (2,000 draws). A pair is flagged when
D > 2.71 standard errors (one-sided 5% per network, Bonferroni over the 15 pairs).

Step 13c adds a combined rule, chosen after seeing step 13b: flag a pair only when D > 2.71
standard errors AND E = R_with - B_with > 2.71 standard errors, i.e. the report is sharper than the
behaviour with the source present, and the source accounts for the difference. SEED (default 131)
sets the worlds.

A flagged pair is marked "catch-up" when R_with <= B_with: the source lifts the report towards the
behaviour without taking it past it.

Also printed: A = R_with - R_without, the report's change alone (a plain ablation test), and
B_with - B_without, the behaviour's change.

    python experiments/readers/resolution_matched.py SIZE CHECKPOINT [CHECKPOINT ...]
"""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N
Z = 2.71
DRAWS = 2000
PAIRS = [(a, b) for a in range(N) for b in range(a + 2, N)]


def cue_for(cfg, p, x, rng):
    if getattr(cfg, "cue_rate", 0.0) <= 0:
        return RC.filler(p, rng)
    r = p.rank[x]
    if getattr(cfg, "cue_ends", False):  # step 17: true at the ends (the context is right), else a random inside rank
        return ("cue", x, r) if r in (0, p.n - 1) else ("cue", x, int(rng.integers(1, p.n - 1)))
    wrong = [v for v in range(p.n) if v != r]
    return ("cue", x, r if rng.random() < cfg.cue_reliability else int(rng.choice(wrong)))


def cells(net, a, b, size, rng):
    """Per-world outcomes, shape (8 cells, 2 conditions, size): 4 report cells, then 4 behaviour."""
    cfg = net[0]
    out = []
    for kind in ("report", "behaviour"):
        for r, other in ((a, b), (b, a)):
            for j in range(2):
                probs = RC.worlds(rng, size)
                xs = [p.order[r] for p in probs]
                ys = [p.order[other] for p in probs]
                with_ = [cue_for(cfg, p, x, rng) for p, x in zip(probs, xs)]
                without = [RC.filler(p, rng) for p in probs]
                if kind == "report":
                    k = (a, b)[j]
                    third = [("pos", x, k) for x in xs]
                    truth = np.full(size, int(r == k))
                else:
                    third = [(x, y) if j == 0 else (y, x) for x, y in zip(xs, ys)]
                    truth = np.array([int(p.rank[q[0]] < p.rank[q[1]]) for p, q in zip(probs, third)])
                res = []
                for b2 in (with_, without):
                    blocks = [[p.query, bb, q] for p, bb, q in zip(probs, b2, third)]
                    res.append((RC.answers(net, probs, blocks) == truth).astype(float))
                out.append(res)
    return np.array(out)


def stats(c):
    """c: (8, 2, n). Returns R_with, R_without, B_with, B_without."""
    m = c.mean(-1)
    return m[:4, 0].mean(), m[:4, 1].mean(), m[4:, 0].mean(), m[4:, 1].mean()


def run(net, size):
    seed = int(os.environ.get("SEED", 131))
    rng = np.random.default_rng([seed, size, 1])
    rng_boot = np.random.default_rng([seed, size, 2])
    rows = []
    for a, b in PAIRS:
        c = cells(net, a, b, size, rng)
        Rw, Ro, Bw, Bo = stats(c)
        idx = rng_boot.integers(0, size, (DRAWS, 8, size))
        # resample worlds within each cell, the same draw for both conditions
        boot = np.take_along_axis(c[None], idx[:, :, None, :].repeat(2, 2), -1).mean(-1)  # (DRAWS, 8, 2)
        Rwb, Rob = boot[:, :4, 0].mean(1), boot[:, :4, 1].mean(1)
        Bwb, Bob = boot[:, 4:, 0].mean(1), boot[:, 4:, 1].mean(1)
        D, se_D = (Rw - Bw) - (Ro - Bo), ((Rwb - Bwb) - (Rob - Bob)).std()
        A, se_A = Rw - Ro, (Rwb - Rob).std()
        E, se_E = Rw - Bw, (Rwb - Bwb).std()
        rows.append(dict(a=a, b=b, Rw=Rw, Ro=Ro, Bw=Bw, Bo=Bo, D=D, se_D=se_D, A=A, se_A=se_A,
                         dB=Bw - Bo, se_B=(Bwb - Bob).std(),
                         E=E, se_E=se_E, flag=D > 0 and D > Z * se_D, flag_A=A > 0 and A > Z * se_A,
                         flag_E=E > 0 and E > Z * se_E))
    return rows


def z(v, se):
    return v / se if se > 0 else float("nan")


if __name__ == "__main__":
    size = int(sys.argv[1])
    for path in sys.argv[2:]:
        cfg, params, _ = nets.load(path)
        rows = run((cfg, params), size)
        print(f"\n=== {Path(path).name}  ({size} worlds per cell)")
        print("  pair     R with  R w/o   B with  B w/o      D (z)        A (z)    B with - w/o (z)")
        for r in rows:
            print(f"  {r['a']} and {r['b']}   {r['Rw']:.3f}  {r['Ro']:.3f}   {r['Bw']:.3f}  {r['Bo']:.3f}"
                  f"   {r['D']:6.3f} ({z(r['D'], r['se_D']):5.1f})  {r['A']:6.3f} ({z(r['A'], r['se_A']):5.1f})"
                  f"   {r['dB']:6.3f} ({z(r['dB'], r['se_B']):5.1f}){'  FLAG' if r['flag'] else ''}"
                  f"{' (catch-up)' if r['flag'] and r['Rw'] <= r['Bw'] else ''}")
        print(f"  flagged by D: {[(r['a'], r['b']) for r in rows if r['flag']] or 'none'}")
        print(f"  flagged by A alone: {[(r['a'], r['b']) for r in rows if r['flag_A']] or 'none'}")
        print(f"  flagged by E alone: {[(r['a'], r['b']) for r in rows if r['flag_E']] or 'none'}")
        both = [(r['a'], r['b']) for r in rows if r['flag'] and r['flag_E']]
        print(f"  flagged by D and E (step 13c): {both or 'none'}", flush=True)
