"""Step 71, added after the results: which sentences are misread, and the scores without the 8 puzzles of the trial run.

    python reader_explore.py OUT
"""
import re, sys
from collections import Counter, defaultdict

from path_score import paired
from path_test import load
from pupils import answer
from reader import ANSWER, SAY, sets
from hyperphantasia import PhantasiaLoop
from hyperphantasia.backends.local import facts_of, scene_from, sentences, words_of

T, W = load(sys.argv[1] + ".read.jsonl"), {r["id"]: r for r in load(sys.argv[1] + ".words.jsonl")}
trial = {j["id"] for j in sets()[::60]}
form = [(s, re.compile("^" + re.escape(s).replace(r"\{A\}", r"(?P<A>\w+)", 1).replace(r"\{B\}", r"(?P<B>\w+)", 1).replace(r"\{A\}", r"\w+").replace(r"\{B\}", r"\w+") + "$")) for s in SAY]
D = defaultdict(Counter)
for r in T:
    if r["set"] == "line":
        true = {tuple(f) for f in r["p"]["facts"]}
        for k, t in enumerate(r["readings"] + [W[r["id"]]["reply"].split("Before")[0].split("Nothing")[0]]):
            F = set(facts_of(t))
            for s in sentences(r["p"]["text"])[2:-1]:
                name = next(n for n, q in form if q.match(s))
                f = next(f for f in true if set(f) <= words_of(s))
                D[name][(k, "right" if f in F else "the wrong way round" if f[::-1] in F else "left out")] += 1
print("line: how each sentence form is read (reader a | reader b | words pupil): right, wrong way round, left out")
for n, c in D.items():
    print(f"  {n:62s}" + " | ".join(" ".join(f"{c[(k, w)]:4d}" for w in ("right", "the wrong way round", "left out")) for k in range(3)))
for k in ("main", "long", "line"):
    ok = [(ANSWER.get(PhantasiaLoop().think(scene_from(r["p"]["text"], r["readings"])).status) == r["p"]["key"], answer(W[r["id"]]["reply"]) == r["p"]["key"], r["id"] in trial) for r in T if r["set"] == k]
    a, b = [x for x, _, t in ok if not t], [y for _, y, t in ok if not t]
    import numpy as np
    print(k, "without the trial puzzles: system", sum(a), "words pupil", sum(b), "of", len(a), paired(np.array(a), np.array(b)))
low = defaultdict(lambda: [0, 0])
for r in T:
    v = PhantasiaLoop().think(scene_from(r["p"]["text"], r["readings"]))
    c = low[(r["set"], "sure (above 0.9)" if v.confidence > .9 else "unsure")]
    c[0] += ANSWER.get(v.status) == r["p"]["key"]; c[1] += 1
print({k: f"{a}/{b}" for k, (a, b) in low.items()})
