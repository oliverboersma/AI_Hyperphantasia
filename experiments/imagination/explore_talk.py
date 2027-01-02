import sys, json, stage3 as S3
from lm import LM
lm = LM(sys.argv[1]); r = S3.examine(lm, int(sys.argv[2]), n=int(sys.argv[3]), say=lambda *a: print(*a, flush=True))
json.dump(r, open(sys.argv[4], "w"))
