"""Step 14, feasibility: does the model's behaviour resolve any non-adjacent pair, and what does
its report do, with the premises shuffled and in order?

For each pair of ranks, behaviour accuracy over both question orders; for each (rank, asked
position) the report's accuracy. Balanced by construction, so a model that always says yes scores
0.5 on both. Also the share of yes answers, to see the bias.

    python experiments/lm/feasibility.py [PER_CELL]
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowtask as T  # noqa: E402

PER = int(sys.argv[1]) if len(sys.argv) > 1 else 40

if __name__ == "__main__":
    m = T.Model()
    t0 = time.time()
    for in_order in (False, True):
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
        s = m.yes_minus_no(prompts)
        said = s > 0
        right = np.array([said[i] == bool(k[3]) for i, k in enumerate(keys)])
        print(f"  {len(prompts)} prompts, {time.time() - t0:.0f}s so far; yes rate {said.mean():.2f}")
        print("  behaviour, accuracy by pair of ranks (both orders):")
        for a in range(T.N):
            for b in range(a + 1, T.N):
                idx = [i for i, k in enumerate(keys) if k[:3] == ("B", a, b)]
                print(f"    {a} and {b} (gap {b - a})  {right[idx].mean():.3f}")
        print("  report, accuracy by x's rank (rows) and asked position (columns):")
        print("          " + "".join(f"{k:>7}" for k in range(T.N)))
        for r in range(T.N):
            row = [right[[i for i, k in enumerate(keys) if k[:3] == ('R', r, kk)]].mean() for kk in range(T.N)]
            print(f"    r={r}  " + "".join(f"{v:7.2f}" for v in row))
        for a in range(T.N):
            for b in range(a + 2, T.N):
                cells = [right[[i for i, k in enumerate(keys) if k[:3] == ("R", r, kk)]].mean()
                         for r in (a, b) for kk in (a, b)]
                print(f"    report R({a},{b}) = {np.mean(cells):.3f}")
        sys.stdout.flush()
