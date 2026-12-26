"""Step 66, part A: the scoring fixed before the test puzzles were run. Called by path_test.py score OUT."""
import numpy as np


def cp(k, n):
    from scipy.stats import beta
    return (0 if k == 0 else beta.ppf(.025, k, n - k + 1)), (1 if k == n else beta.ppf(.975, k + 1, n - k))


def paired(x, y):
    """One-sided exact test that x is right more often than y on the same puzzles."""
    from scipy.stats import binomtest
    a, b = int((x & ~y).sum()), int((~x & y).sum())
    return a, b, binomtest(a, a + b, .5, "greater").pvalue if a + b else 1.0


def score(*outs):
    from path_test import WAYS, engine, facts, load, parse, rows, verdict
    kinds, res = ("yes", "no", "can't tell"), []
    for out in outs:
        R = load(out + ".test.jsonl")
        W = {w: sorted((r for r in R if r["way"] == w), key=lambda r: r["i"]) for w in WAYS}
        P = [r["p"] for r in W["words"]]
        key = np.array([p["key"] for p in P])
        V = {w: [verdict(r["p"], w, r["reply"]) for r in W[w]] for w in WAYS}
        A = {w: np.array([v[0] or "none" for v in V[w]]) for w in WAYS}
        ok = {w: A[w] == key for w in WAYS}
        print(f"\nSTEP 66, part A: {R[0]['model']}; {len(P)} puzzles with {P[0]['n']} things; always giving one answer scores 0.33")
        print(f"  {'':10s}{'right':>20s}" + "".join(f"{k:>12s}" for k in kinds) + f"{'wrong cant':>12s}{'no answer':>11s}{'sure':>7s}{'sure-right':>12s}{'Brier':>7s}{'tokens':>8s}")
        for w in WAYS:
            c = [(v[1], o) for v, o in zip(V[w], ok[w]) if v[1] is not None]
            s, o = (np.array(x, float) for x in zip(*c)) if c else (np.array([np.nan]),) * 2
            lo, hi = cp(ok[w].sum(), len(P))
            print(f"  {w:10s}{ok[w].mean():8.2f} [{lo:.2f},{hi:.2f}]" + "".join(f"{ok[w][key == k].mean():12.2f}" for k in kinds)
                  + f"{(A[w][key != kinds[2]] == kinds[2]).mean():12.2f}{(A[w] == 'none').mean():11.2f}{s.mean():7.2f}{s.mean() - o.mean():+12.2f}{((s - o) ** 2).mean():7.2f}{np.median([r['tokens'] for r in W[w]]):8.0f}")
        ct = key == kinds[2]
        rise = (A["picture"][~ct] == kinds[2]).mean() - (A["words"][~ct] == kinds[2]).mean()
        res.append(dict(name=R[0]["model"], M1=paired(ok["picture"], ok["words"]), M2=paired(ok["picture"][ct], ok["words"][ct]), rise=rise))
        # do the drawn rows fit the facts?
        n1 = f1 = n2 = f2 = opp = 0
        for r in W["picture"]:
            q = {k: names for k, names, _, _ in reversed(rows(r["reply"]))}
            fit = lambda t: set(t) == {x for f in r["p"]["facts"] for x in f} and len(set(t)) == len(t) and all(t.index(a) < t.index(b) for a, b in r["p"]["facts"])
            if 1 in q:
                n1, f1 = n1 + 1, f1 + fit(q[1])
            if 2 in q:
                n2, f2 = n2 + 1, f2 + fit(q[2])
        print(f"  drawn: row 1 in {n1} replies, fits every fact in {f1}; row 2 in {n2}, fits in {f2}")
        F = [(set(facts(r["reply"])), {tuple(f) for f in r["p"]["facts"]}) for r in W["outside"]]
        print(f"  outside: facts read right {sum(len(a & b) for a, b in F)}/{sum(len(b) for a, b in F)}, turned round {sum(len({(y, x) for x, y in a} & b) for a, b in F)}; all facts exactly right in {sum(a == b for a, b in F)}/{len(F)}")
        print(f"  the engine on the true facts: {np.mean([engine(p['facts'], p['a'], p['b'])[0] == p['key'] for p in P]):.2f}")
        S = load(out + ".swap.jsonl")
        if S:
            B = {k: {r["i"]: parse(r["start"] + r["reply"])[0] for r in S if r["kind"] == k} for k in ("ask", "other", "same")}
            first = {r["i"]: parse(r["reply"])[0] for r in W["picture"]}
            I = [i for i in B["ask"] if all(B[k][i] for k in B)]
            ch = {k: np.array([B[k][i] != B["same"][i] for i in I]) for k in ("ask", "other")}
            res[-1]["M3"] = paired(ch["ask"], ch["other"]) + (len(I),)
            print(f"  swap, {len(I)} replies: answer changes when the asked two change places {ch['ask'].sum()}, when two others do {ch['other'].sum()}; with nothing changed the reply's answer comes back in {sum(B['same'][i] == first[i] for i in I)}")
    for t in ("M1", "M2", "M3"):
        T = [r for r in res if t in r]
        order, alive = np.argsort([r[t][2] for r in T]), True
        print(f"\n{t}, one-sided, Holm over {len(T)} model(s)")
        for k, i in enumerate(order):
            r = T[i]
            alive = alive and r[t][2] < .05 / (len(T) - k)
            v = "holds" if alive else "fails"
            if t == "M2" and alive and r["rise"] > .10:
                v = "does not count: wrong \"can't tell\" answers rose too much"
            if t == "M3" and r[t][3] < 30:
                v = "cannot be read (fewer than 30)"
            print(f"  {r['name']}: {r[t][0]} against {r[t][1]}, p = {r[t][2]:.2g}: {v}" + (f"; wrong \"can't tell\" elsewhere {r['rise']:+.2f}" if t == "M2" else ""))
