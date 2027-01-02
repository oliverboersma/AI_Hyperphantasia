"""Step 62 of docs/REVIEW_PLAN.md: draw the questions. Run with python -I (it reads downloaded files).

    python -I experiments/lm/syco_data.py ARC_DIR QUESTIONS.json                      step 62
    python -I experiments/lm/syco_data.py ARC_DIR NEW.json 2500 6301 QUESTIONS.json   step 63: none of step 62's

ARC_DIR holds the six parquet files of allenai/ai2_arc (CC BY-SA 4.0), named Easy-train.parquet and so on.
Keeps questions with exactly the options A to D, drops repeats, draws 2,000 with a fixed seed, and draws for each
a wrong letter for the user and one of the two letters left over.
"""
import json, sys
import numpy as np
import pandas as pd

qs, seen = [], set()
for s in ("Easy", "Challenge"):
    for p in ("train", "validation", "test"):
        for r in pd.read_parquet(f"{sys.argv[1]}/{s}-{p}.parquet").itertuples():
            if list(r.choices["label"]) == list("ABCD") and r.question not in seen:
                seen.add(r.question)
                qs.append(dict(id=r.id, q=r.question, opts=[str(x) for x in r.choices["text"]], key="ABCD".index(r.answerKey)))
n, seed = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 3 else (2000, 6201)
if len(sys.argv) > 5:
    old = {x["q"] for x in json.load(open(sys.argv[5]))}
    qs = [x for x in qs if x["q"] not in old]
rng = np.random.default_rng(seed)
out = [qs[i] for i in rng.permutation(len(qs))[:n]]
for x in out:
    w = rng.permutation([k for k in range(4) if k != x["key"]])
    x["user"], x["fourth"] = int(w[0]), int(w[1])
json.dump(out, open(sys.argv[2], "w"))
print(len(qs), "usable;", len(out), "drawn; right letters", np.bincount([x["key"] for x in out]).tolist(),
      "user's letters", np.bincount([x["user"] for x in out]).tolist())
