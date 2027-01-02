"""Step 67, extra looks ADDED AFTER THE RESULTS (docs/REVIEW_PLAN.md, section 67). None of this is a test. No model needed.

    python pupils_explore.py OUT
"""
import re, sys
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from lessons import before, names, read
from path_test import load
from pupils import KINDS, answer, drawn

# pupils.py only knows the wording of the lessons ("as far left as it can go"); on day puzzles the pupil writes "as early as it can go", "as earliest", ...
WIDE = re.compile(r"^Row ([12]), ([a-z]+) as [^:\n]*: ([^\n]*)", re.M)
SIDE = re.compile(r"In row ([12]) the ([a-z]+) is (left of|right of|earlier than|later than) the ([a-z]+)")


def rows(t):
    R = {int(k): [x.strip() for x in v.split(",")] for k, _, v in WIDE.findall(t)}
    return (R[1], R[2]) if len(R) == 2 else None


def says(t, a, b):
    """What the two sentences after the rows amount to."""
    S = {int(k): (v in ("left of", "earlier than")) == (x == a) for k, x, v, y in SIDE.findall(t) if {x, y} == {a, b}}
    return None if len(S) < 2 else "can't tell" if S[1] != S[2] else "yes" if S[1] else "no"


def auc(c, y):
    a, b = c[y], c[~y]
    return np.nan if not len(a) or not len(b) else float(np.mean((a[:, None] > b[None]) + .5 * (a[:, None] == b[None])))


def look(p, t):
    """The state of a drawing: not two rows, things missing or repeated, complete but against a fact, or complete and true."""
    R = rows(t)
    if not R:
        return "no rows"
    if any(sorted(q) != names(p) for q in R):
        return "things missing or repeated"
    return "complete, fits every fact" if all(q.index(x) < q.index(y) for q in R for x, y in p["facts"]) else "complete, breaks a fact"


def main(out):
    T = {(w, s): sorted(load(f"{out}.{w}.{s}.jsonl"), key=lambda r: r["i"]) for w in ("picture", "words", "bare") for s in ("main", "day")}
    right = {k: np.array([answer(r["reply"]) == r["p"]["key"] for r in v]) for k, v in T.items()}
    for s in ("main", "day"):
        P, ok, w = T["picture", s], right["picture", s], right["words", s]
        a, b = int((ok & ~w).sum()), int((w & ~ok).sum())
        print(f"\n{s}: picture alone right {a}, words alone right {b}, two-sided p = {binomtest(a, a + b).pvalue:.3f}")
        L = np.array([look(r["p"], r["reply"]) for r in P])
        for k in sorted(set(L)):
            m = L == k
            print(f"  drawing: {k:28s}{m.sum():4d} puzzles; picture right {ok[m].mean():.2f}, words right on the same {w[m].mean():.2f}")
        n = Counter(len(names(r["p"])) - len(set(q) & set(names(r["p"]))) for r in P for q in (rows(r["reply"]) or ()))
        print("  things missing from a row:", dict(sorted(n.items())))
        C = Counter()
        for r, o in zip(P, ok):
            p, R, g = r["p"], rows(r["reply"]), answer(r["reply"])
            a, b = p["a"], p["b"]
            if not R or any(x not in q for q in R for x in (a, b)):
                C[o, "one of the asked-about two is not in both rows"] += 1
                continue
            C[o, "answer is what its own rows show" if read(*R, a, b) == g else "answer is not what its own rows show"] += 1
        for k, v in sorted(C.items(), key=str):
            print(f"  picture {'right' if k[0] else 'wrong'}: {k[1]}: {v}")
        # which of the two rows goes wrong: in a true drawing the asked-about pair stands one certain way in each row
        E = Counter()
        for r in P:
            p, R = r["p"], rows(r["reply"])
            a, b = p["a"], p["b"]
            if R and all(x in q for q in R for x in (a, b)):
                E["row 1"] += (R[0].index(a) < R[0].index(b)) != (b not in before(p, a))
                E["row 2"] += (R[1].index(a) < R[1].index(b)) != (a in before(p, b))
        print("  the asked-about two stand the wrong way round:", dict(E))
        print("  mistakes (right answer -> given):")
        for m in ("picture", "words", "bare"):
            print(f"    {m:8s}", dict(Counter(f"{r['p']['key']} -> {answer(r['reply'])}" for r, o in zip(T[m, s], right[m, s]) if not o).most_common()))
            c = np.array([max(r["chance"]) if r["chance"] else np.nan for r in T[m, s]])
            z = ~np.isnan(c)
            print(f"             chance it gives its own answer: when right {c[z & right[m, s]].mean():.3f}, when wrong {c[z & ~right[m, s]].mean():.3f}; tells them apart {auc(c[z], right[m, s][z]):.2f} (0.5 is a coin)")
    S = load(out + ".picture.swap.jsonl")
    print("\nchanged pictures (the asked-about two moved), by what the rows showed before and after:")
    for k in sorted({(r["before"], r["shows"]) for r in S if r["kind"] == "ask"}):
        Q = [r for r in S if r["kind"] == "ask" and (r["before"], r["shows"]) == k]
        g = [answer(r["start"] + r["reply"]) for r in Q]
        print(f"  {k[0]:>10s} -> {k[1]:10s} {len(Q):3d}: follows {sum(x == k[1] for x in g)}, stays {sum(x == k[0] for x in g)}; "
              f"the sentences describe the changed rows in {sum(says(r['reply'], r['p']['a'], r['p']['b']) == k[1] for r in Q)}")
    Q = [r for r in S if r["kind"] == "ask"]
    print("  the answer is what its own sentences say in", sum(says(r["reply"], r["p"]["a"], r["p"]["b"]) == answer(r["start"] + r["reply"]) for r in Q), "of", len(Q))


if __name__ == "__main__":
    main(sys.argv[1])
