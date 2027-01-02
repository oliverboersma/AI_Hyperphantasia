"""Exploratory: why does a seed read worse? The states of seven layers for six throwaway splits of the hints (and the burned seed 303) are kept, and readings compared."""
import sys, numpy as np
import stage2 as S2
from hints import split
from lm import LM
lm = LM(sys.argv[1]); out = sys.argv[2]; L = [14, 18, 22, 24, 26, 28]
for seed in map(int, sys.argv[3:]):
    rng = np.random.default_rng(seed); A, B = split(seed); F, R = S2.stories(rng, 270, A), S2.stories(rng, 180, B)
    X, y = S2.means(lm, F, L); Z, yz = S2.means(lm, R, L)
    np.savez(f"{out}/{seed}.npz", y=y, yz=yz, part=np.array([s["part"][j] for s in R for j in (0, 1)]), **{f"X{l}": X[l].astype(np.float32) for l in L}, **{f"Z{l}": Z[l].astype(np.float32) for l in L})
    print(seed, {l: round(float((S2.reader(X[l], y, Z[l]) == yz).mean()), 3) for l in L}, flush=True)
