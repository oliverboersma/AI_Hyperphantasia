"""Step 12b of docs/REVIEW_PLAN.md (exploratory, added after step 12's results).

On seeds 1 and 2, the base's coordinate moves K1's report on interior pairs only 17-30% of the
time, even with no cue (seed 0: 0.88-0.91). Is the information the report uses there at x's site
in block 3 at all? Same pairs and regions as report_cue_split.py, no cue, patching the whole site
(all dimensions) instead of the two-dimensional coordinate.

    python experiments/readers/coupling_site_region.py CHECKPOINT [CHECKPOINT ...]
"""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import report_cue_split as SP  # noqa: E402
from hyperphantasia.detect import nets  # noqa: E402

if __name__ == "__main__":
    for path in sys.argv[1:]:
        cfg, params, _ = nets.load(path)
        print(f"\n=== {Path(path).name}\n  no cue, whole site patched (pairs right in both worlds / all pairs)")
        for (_, g), (v, n, tot) in SP.coupling_split((cfg, params), jnp.eye(cfg.d), False,
                                                      np.random.default_rng(3)).items():
            print(f"  {g:<40}{v:.3f}  ({n} / {tot})")
        sys.stdout.flush()
