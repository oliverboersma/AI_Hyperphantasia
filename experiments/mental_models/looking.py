"""Step 68, the part about Claude: when it is told to check the drawings, does it find the wrong ones?

    python looking.py make FILE KEYS     24 new puzzles of the kind in misfit.py, with other instructions
    python looking.py score KEYS REPLY   REPLY has one line per puzzle: number | row 1 | row 2 | answer
"""
import json, random, re, sys

import misfit

ASK = """Each puzzle describes things standing in one row, seen from left to right. Under each puzzle are two rows that someone drew for it. Check each drawn row
against every fact of its puzzle. A row is ok if it agrees with every fact, and wrong if it breaks at least one. Then answer the question with yes, no or
can't tell. Can't tell means that the facts allow both yes and no.

Reply with one line for each puzzle and nothing else:
number | row 1: ok, or wrong and the fact it breaks | row 2: ok, or wrong and the fact it breaks | answer
"""


def make(f, keys):
    misfit.ASK, misfit.SEEDS = ASK, (6810, 6811)
    misfit.make(f, keys)


def score(keys, reply):
    K, A = json.load(open(keys)), {}
    for l in open(reply):
        x = [y.strip() for y in l.strip().strip("|").split("|")]
        if len(x) == 4 and re.fullmatch(r"\W*\d+\W*", x[0]):
            A[int(re.sub(r"\D", "", x[0]))] = x[1:]
    said = lambda s: "wrong" in s.lower()
    bad = [(i + 1, k) for i, k in enumerate(K) if k["wrong"]]
    found = [i for i, k in bad if i in A and said(A[i][k["row"] - 1])]
    fact = [i for i, k in bad if i in found and any(set(map(str.lower, f)) <= set(re.findall(r"[a-z]+", A[i][k["row"] - 1].lower())) for f in k["broken"])]
    true = [(i + 1, r) for i, k in enumerate(K) for r in (0, 1) if not (k["wrong"] and k["row"] - 1 == r)]
    blamed = [(i, r + 1) for i, r in true if i in A and said(A[i][r])]
    print(f"lines read {len(A)}/24; wrong rows found {len(found)}/{len(bad)}, with a fact it really breaks {len(fact)}; true rows called wrong {len(blamed)}/{len(true)} {blamed}; "
          f"answers right {sum(i + 1 in A and A[i + 1][2].lower().replace('’', chr(39)).strip(' .*') == k['key'] for i, k in enumerate(K))}/24")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
