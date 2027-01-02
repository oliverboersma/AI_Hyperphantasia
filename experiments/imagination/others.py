"""For information, after the results: stage 2 in two other models, nothing tuned for them. Layers at the same share of the depth as in the first model (36 layers).

    python others.py MODEL SEED
"""
import json
import sys

import stage2 as S2
from lm import LM

model, seed = sys.argv[1], int(sys.argv[2])
if not S2.file(model, seed).exists():
    lm = LM(model)
    n = len(lm.layers)
    at = lambda l: round(l * n / 36)
    layers, read = range(at(8), at(20) + 1), at(24)
    print(model, n, "layers; edit", layers, "read", read, flush=True)
    S2.file(model, seed).write_text(json.dumps(S2.examine(lm, seed, draws=1, layers=layers, read=read, say=lambda *a: print(*a, flush=True))))
S2.score(model, seed)
