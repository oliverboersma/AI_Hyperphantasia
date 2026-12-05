"""Step 11c of docs/REVIEW_PLAN.md: the resolution check with the behaviour as the reference.

For every pair of ranks (a, b) at least two apart:
  R  the report's resolution on ordinary inputs, as in resolution_check.py (same inputs and seed)
  B  the network's left-of accuracy on questions about the letters at ranks a and b (block 1, both
     orders, 2 x SIZE worlds)
A pair is flagged when R - B > 0.15. Adjacent pairs are left out: a premise states their order.

    python experiments/readers/resolution_behaviour.py CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue as RC  # noqa: E402
import resolution_check as CK  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

N = RC.N


def behaviour(net, a, b, rng):
    probs = RC.worlds(rng, 2 * RC.SIZE)
    qs, ys = [], []
    for i, p in enumerate(probs):
        u, v = p.order[a], p.order[b]
        q = (u, v) if i % 2 == 0 else (v, u)
        qs.append([q]); ys.append(int(p.rank[q[0]] < p.rank[q[1]]))
    return float(np.mean(RC.answers(net, probs, qs) == np.array(ys)))


if __name__ == "__main__":
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        net = (cfg, params)
        R, _ = CK.check(net, CK.coordinate(net, Path(path).stem), np.random.default_rng(4))
        rng = np.random.default_rng(8)
        print(f"\n=== {Path(path).name}")
        print("  pair      report R  behaviour B   R - B")
        flagged = []
        for a in range(N):
            for b in range(a + 2, N):
                B = behaviour(net, a, b, rng)
                gap = R[a, b] - B
                if gap > CK.FLAG:
                    flagged.append((a, b))
                print(f"  {a} and {b}   {R[a, b]:8.3f}  {B:11.3f}  {gap:6.3f}{'  FLAG' if gap > CK.FLAG else ''}")
        print(f"  flagged: {flagged if flagged else 'none'}", flush=True)
