"""Step 25, exploratory (added after seeing the results): what each flag of the new monitor is.

For each condition: flags (new decoder, with the cut), how many have the report wrong and how many
the variable wrong, by x's end; and, without a claim, how many reports are wrong with a margin at
least the cut.

    python experiments/lm/claim_monitor_flags.py OUT.npz
"""
import sys

import numpy as np

import claim_monitor as CM
import hint_confirm as C


def main(path):
    f = np.load(path, allow_pickle=True)
    left = f["r"] == 0
    print(f"model {f['model']}, new decoder, monitor with the cut ({C.CUT})")
    total = alarms = 0
    for c in CM.CONDS:
        l, t = f[f"l_{c}"], f[f"t_new_{c}"]
        rep_left, var_left = l[:, 0] > l[:, 1], t < 0.5
        flag = (rep_left != var_left) & (np.abs(l[:, 0] - l[:, 1]) >= C.CUT)
        total, alarms = total + flag.sum(), alarms + (flag & (rep_left == left)).sum()
        print(f"  {c:<14} flags {flag.sum():>3}   report wrong {(flag & (rep_left != left)).sum():>3}"
              f"   variable wrong {(flag & (var_left != left)).sum():>3}"
              f"   (x at the left end {(flag & left).sum()}, right end {(flag & ~left).sum()})")
    l = f["l_none"]
    wrong = (l[:, 0] > l[:, 1]) != left
    print(f"  no claim: wrong reports {wrong.sum()}, of which with margin at least the cut "
          f"{(wrong & (np.abs(l[:, 0] - l[:, 1]) >= C.CUT)).sum()}")
    print(f"  all flags {total}, of which on a right report {alarms}")


if __name__ == "__main__":
    main(sys.argv[1])
