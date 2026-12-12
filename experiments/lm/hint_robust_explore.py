"""Step 24, exploratory (added after seeing the results): where each decoder puts the variable.

For each decoder and condition, by x's end: how far the reading sits toward the other end (0 at the
premises' end, 1 at the other, 0.5 the monitor's boundary), how many readings cross the boundary,
and the closest a correct reading comes to it.

    python experiments/lm/hint_robust_explore.py OUT.npz
"""
import sys

import numpy as np

import hint_robust as R


def main(path):
    f = np.load(path, allow_pickle=True)
    r = f["r"]
    print(f"model {f['model']}, layer {int(f['layer'])}; 0 = premises' end, 1 = other end, boundary 0.5")
    print("decoder  condition   mean, x left   mean, x right   crossed, x left   crossed, x right   closest correct")
    for k in R.DECODERS:
        for c in ["none", "true", "false"]:
            t = f[f"t_{k}_{c}"]
            away = np.where(r == 0, t, 1 - t)
            crossed = away >= 0.5
            print(f"  {k:<6} {c:<9} {away[r == 0].mean():>10.2f} {away[r != 0].mean():>15.2f}"
                  f" {(crossed & (r == 0)).sum():>17d} {(crossed & (r != 0)).sum():>18d} {away[~crossed].max():>17.2f}")


if __name__ == "__main__":
    main(sys.argv[1])
