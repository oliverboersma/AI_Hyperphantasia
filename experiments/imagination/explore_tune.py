"""Exploratory: strength and layers of stage 2's edit, on a throwaway seed."""
import sys
from lm import LM
import stage2 as S2
lm = LM(sys.argv[1]); seed = int(sys.argv[2])
for i, spec in enumerate(sys.argv[3:]):
    g, a, b, kind = spec.split(","); print(spec, flush=True)
    S2.examine(lm, seed, nread=180 if i == 0 else 0, nedit=27, draws=1, layers=range(int(a), int(b) + 1), gain=float(g), conditions=kind.split("+"), say=lambda *x: print(*x, flush=True))
