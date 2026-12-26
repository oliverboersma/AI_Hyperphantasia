"""Step 66, part A: extra looks, ADDED AFTER THE RESULTS on Qwen2.5-3B and before those on Phi-4-mini were opened. Not tests.
python path_explore.py OUT [OUT2]"""
import sys

from path_test import facts, load, parse, rows


def row1(t):
    return next((q[1] for q in rows(t) if q[0] == 1), None)


def says(row, p):
    """The answer that one row suggests."""
    a, b = p["a"], p["b"]
    if not row or row.count(a) != 1 or row.count(b) != 1:
        return None
    return "yes" if row.index(a) < row.index(b) else "no"


def share(x):
    x = list(x)
    return f"{sum(x)}/{len(x)}" + (f" ({sum(x) / len(x):.0%})" if x else "")


def explore(out):
    R = load(out + ".test.jsonl")
    pic = sorted((r for r in R if r["way"] == "picture"), key=lambda r: r["i"])
    words = {r["i"]: r for r in R if r["way"] == "words"}
    print(f"\n{R[0]['model']}: extra looks, added after the results")
    D = []
    for r in pic:
        p, q = r["p"], row1(r["reply"])
        w = says(q, p)
        if w:
            ok = sum(x in q and y in q and q.index(x) < q.index(y) for x, y in p["facts"])
            D.append(dict(p=p, w=w, ans=parse(r["reply"])[0], ok=ok / len(p["facts"]), full=set(q) == {x for f in p["facts"] for x in f}, i=r["i"]))
    print(f"  replies whose first row holds both asked-about things: {len(D)} of {len(pic)}; facts that row keeps: {sum(d['ok'] for d in D) / len(D):.0%}")
    yn = [d for d in D if d["ans"] in ("yes", "no")]
    print(f"  a yes or no answer agrees with the model's own row: {share(d['ans'] == d['w'] for d in yn)}")
    kn = [d for d in D if d["p"]["key"] != "can't tell"]
    print(f"  on yes and no puzzles, the row has the two in the true order: {share(d['w'] == d['p']['key'] for d in kn)}")
    for name, G in (("true order", [d for d in kn if d["w"] == d["p"]["key"]]), ("wrong order", [d for d in kn if d["w"] != d["p"]["key"]])):
        print(f"    right answer when the row has the {name}: {share(d['ans'] == d['p']['key'] for d in G)}; \"words\" on the same puzzles: {share(parse(words[d['i']]['reply'])[0] == d['p']['key'] for d in G)}")
    no = [r for r in pic if r["i"] not in {d["i"] for d in D}]
    print(f"  right answer with such a row: {share(d['ans'] == d['p']['key'] for d in D)}; without: {share(parse(r['reply'])[0] == r['p']['key'] for r in no)}")
    S = load(out + ".swap.jsonl")
    for kind in ("same", "ask", "other"):
        X = [(parse(r["start"] + r["reply"])[0], says(row1(r["start"]), r["p"])) for r in S if r["kind"] == kind]
        print(f"  swap test, {kind:5s}: a yes or no answer agrees with the row put in: {share(a == w for a, w in X if a in ('yes', 'no'))}; can't tell {sum(a == "can't tell" for a, _ in X)}, none {sum(a is None for a, _ in X)}")
    n = [len(set(facts(r["reply"]))) for r in R if r["way"] == "outside"]
    print(f"  facts listed per puzzle in \"outside\": {sum(n) / len(n):.1f} of 6")


def copied(out):
    """Added after both models were scored: some replies end by copying the instruction, "Answer: yes, no or can't tell". The fixed scoring
    counts them as no answer. Here they count as "can't tell", the reading that helps the picture most."""
    import re

    import numpy as np

    from path_score import paired
    lax = lambda t: parse(t)[0] or ("can't tell" if re.search(r"answer\W{0,6}yes, no,? or can", t, re.I) else "none")
    R, S = load(out + ".test.jsonl"), load(out + ".swap.jsonl")
    W = {w: sorted((r for r in R if r["way"] == w), key=lambda r: r["i"]) for w in ("words", "picture")}
    key = np.array([r["p"]["key"] for r in W["words"]])
    A = {w: np.array([lax(r["reply"]) for r in W[w]]) for w in W}
    ct, name = key == "can't tell", "copied line read as can't tell"
    n = {w: sum(parse(r["reply"])[0] is None and a != "none" for r, a in zip(W[w], A[w])) for w in W}
    print(f"  {name}: words {n['words']} replies, picture {n['picture']}")
    print(f"    right: words {(A['words'] == key).mean():.2f}, picture {(A['picture'] == key).mean():.2f}; M1 {paired(A['picture'] == key, A['words'] == key)}")
    print(f"    M2 {paired(A['picture'][ct] == key[ct], A['words'][ct] == key[ct])}, wrong can't tell elsewhere {(A['picture'][~ct] == key[ct][0]).mean() - (A['words'][~ct] == key[ct][0]).mean():+.2f}")
    B = {k: {r["i"]: lax(r["start"] + r["reply"]) for r in S if r["kind"] == k} for k in ("ask", "other", "same")}
    I = [i for i in B["ask"] if all(B[k][i] != "none" for k in B)]
    ch = {k: np.array([B[k][i] != B["same"][i] for i in I]) for k in ("ask", "other")}
    print(f"    M3 on {len(I)} replies: changes {ch['ask'].sum()} against {ch['other'].sum()}; {paired(ch['ask'], ch['other'])}")


for o in sys.argv[1:]:
    explore(o)
    copied(o)
