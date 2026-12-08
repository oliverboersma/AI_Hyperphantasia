"""Step 21, exploratory (added after seeing the results): what the monitor's flags look like.

For each condition of part A: how many flags, at which end, the report's margin
|l(pos 1?) - l(pos 5?)| on flagged prompts, and how often the model says no to both
end questions.

    python experiments/lm/hint_confirm_flags.py experiments/lm/hint_confirm_phi4.npz
"""
import sys

import numpy as np


def main(path):
    f = np.load(path, allow_pickle=True)
    r = f["r"]
    print(f"{len(r)} puzzles: x at the left end on {(r == 0).sum()}, at the right end on {(r != 0).sum()}")
    for c in ["none", "true", "false"]:
        l, t = f[f"a_l_{c}"], f[f"a_t_{c}"]
        flag = (l[:, 0] > l[:, 1]) != (t < 0.5)
        margin = np.abs(l[:, 0] - l[:, 1])
        both_no = (l[:, 0] < 0) & (l[:, 1] < 0)
        line = f"  {c:<6} flags {flag.sum():>3} (left end {(flag & (r == 0)).sum()}, right end {(flag & (r != 0)).sum()})"
        if flag.any():
            line += (f"   report margin on flags: min {margin[flag].min():.2f}, median {np.median(margin[flag]):.2f},"
                     f" max {margin[flag].max():.2f}")
        line += f"   says no to both end questions: {both_no.sum()} of {len(r)}"
        print(line)


if __name__ == "__main__":
    main(sys.argv[1])
