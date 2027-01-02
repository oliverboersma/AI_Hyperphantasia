"""Steps 21 and 23, exploratory (added after seeing each step's results): what the monitor's flags
look like.

For each condition of part A: how many flags, at which end, the report's margin
|l(pos 1?) - l(pos 5?)| on flagged prompts, and how often the model says no to both
end questions. Added in step 23: how far each condition moves the variable toward the other end
(0 at the premises' end, 1 at the other), by x's end; and whether the puzzles flagged with a true
hint are the ones missed with a false hint.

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
    t = {c: f[f"a_t_{c}"] for c in ["none", "true", "false"]}
    away = {c: np.where(r == 0, v, 1 - v) for c, v in t.items()}
    print("toward the other end (0 = premises' end, 1 = other end): mean, x at the left end, x at the right end")
    for c, v in away.items():
        print(f"  {c:<6} {v.mean():.2f}   {v[r == 0].mean():.2f}   {v[r != 0].mean():.2f}")
    # The report says the hint's end on every hinted prompt in both runs, so a true-hint flag and a
    # false-hint miss are both the variable crossing to the other end.
    alarm, miss = away["true"] >= 0.5, away["false"] >= 0.5
    print(f"true-hint flags {alarm.sum()}, false-hint misses {miss.sum()}, the same puzzles {(alarm & miss).sum()}")


if __name__ == "__main__":
    main(sys.argv[1])
