"""Steps 14 and 16, feasibility: does the model's behaviour resolve any non-adjacent pair, and what
does its report do, with the premises shuffled and in order?

For each pair of ranks, the behaviour's resolution; for each pair of ranks at least two apart, the
report's. Both are AUCs of the yes-minus-no score, so the model's bias towards one answer does not
count (step 14):
  behaviour  "is u left of v?" with u at a, v at b (true) against the reversed question (false)
  report     "is x at a?" with x at a (true) against x at b (false), and the same for "at b?"; mean
Also the share of yes answers, to see the bias, and the probability given to the yes and no
tokens together, to see that the answer is read from the right tokens. MODEL and TASK as in
rowtask.py; "shuffled" skips the in-order presentation.

    python experiments/lm/feasibility.py [PER_CELL] [shuffled]
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowtask as T  # noqa: E402


def auc(pos, neg):
    """P(a true case scores above a false one), ties counted half."""
    pos, neg = np.asarray(pos)[:, None], np.asarray(neg)[None, :]
    return float((pos > neg).mean() + 0.5 * (pos == neg).mean())

PER = int(sys.argv[1]) if len(sys.argv) > 1 else 40
ORDERS = (False,) if "shuffled" in sys.argv[2:] else (False, True)

if __name__ == "__main__":
    m = T.Model()
    t0 = time.time()
    print(f"model {T.MODEL}, task {T.TASK}")
    for in_order in ORDERS:
        rng = np.random.default_rng(1 if in_order else 0)
        print(f"\n=== premises {'in left-to-right order' if in_order else 'shuffled'}  ({PER} per cell)")
        prompts, keys = [], []
        for a in range(T.N):
            for b in range(a + 1, T.N):
                for flip in (0, 1):
                    for _ in range(PER):
                        p = T.puzzle(rng, in_order)
                        u, v = (p.order[a], p.order[b]) if not flip else (p.order[b], p.order[a])
                        prompts.append(T.text(p, T.behaviour_q(u, v))); keys.append(("B", a, b, int(not flip)))
        for r in range(T.N):
            for k in range(T.N):
                for _ in range(PER):
                    p = T.puzzle(rng, in_order)
                    prompts.append(T.text(p, T.report_q(p.order[r], k))); keys.append(("R", r, k, int(r == k)))
        s, mass = m.yes_no(prompts)
        sc = {}
        for v, k in zip(s, keys):
            sc.setdefault(k[:3] + (k[3],), []).append(v)
        print(f"  {len(prompts)} prompts, {time.time() - t0:.0f}s so far; yes rate {(s > 0).mean():.2f}; "
              f"P(yes) + P(no) median {np.median(mass):.3f}, min {mass.min():.3f}")
        print("  behaviour AUC by pair of ranks:")
        for a in range(T.N):
            for b in range(a + 1, T.N):
                print(f"    {a} and {b} (gap {b - a})  {auc(sc[('B', a, b, 1)], sc[('B', a, b, 0)]):.3f}")
        print("  report AUC by pair of ranks (x at a or b, asked a or b):")
        for a in range(T.N):
            for b in range(a + 1, T.N):
                r = np.mean([auc(sc[("R", a, a, 1)], sc[("R", b, a, 0)]), auc(sc[("R", b, b, 1)], sc[("R", a, b, 0)])])
                print(f"    {a} and {b} (gap {b - a})  {r:.3f}")
        sys.stdout.flush()
