"""Extra looks at step 68, added after the results. No model.

    python checkers_explore.py OUT        for example results68/phi
"""
import re, sys
from collections import Counter, defaultdict

from check_lessons import fits, good
from checkers import WAYS, first
from lessons import names, read
from path_score import paired
from path_test import load
from pupils import answer
import numpy as np

LINE = re.compile(r"^Row ([12])\b(?! fits| is wrong)([^\n]*)", re.M)


def row(p, s):
    """The things in a drawn row, in the order written. Reads "1 cup, 2 pen" and also "cup as 1, pen as 2", the form the pupil slips into on day puzzles."""
    s = s.split(":", 1)[1] if ":" in s and s.split(":", 1)[1].strip(" no") else s
    N = set(names(p))
    return [w for w in re.findall(r"[a-z]+", s) if w in N]


def drawings(p, t):
    H = {1: [], 2: []}
    for m in LINE.finditer(t):
        q = row(p, m[2])
        if len(q) > 1:
            H[int(m[1])].append(q)
    return H


def what(p, q):
    known = [(x, y) for x, y in p["facts"] if x in q and y in q]
    out, order = set(names(p)) != set(q), any(not good(q, x, y) for x, y in known)
    return "both" if out and order else "something left out" if out else "order wrong"


def redraw(p, q, n):
    return "mended" if fits(p, n) else "copied" if n == q else "changed, still wrong"


def table(C):
    for k in ("something left out", "order wrong", "both"):
        n = sum(C[k].values())
        if n:
            print(f"    {k:20s}{n:4d}: " + ", ".join(f"{w} {C[k][w]} ({C[k][w] / n:.0%})" for w in ("mended", "copied", "changed, still wrong")))
    A = sum(C.values(), Counter())
    print(f"    {'all':20s}{sum(A.values()):4d}: " + ", ".join(f"{w} {A[w]} ({A[w] / sum(A.values()):.0%})" for w in ("mended", "copied", "changed, still wrong")))


out = sys.argv[1]
T = {(w, n): sorted(load(f"{out}.{w}.{n}.jsonl"), key=lambda r: r["i"]) for w in WAYS for n in ("main", "day")}
for n in ("main", "day"):
    C, H = defaultdict(Counter), [(r["p"], drawings(r["p"], r["reply"])) for r in T["check", n]]
    F = [h[k][0] if h[k] else [] for p, h in H for k in (1, 2)]
    P = [p for p, h in H for k in (1, 2)]
    print(f"{n}: check pupil, first drawings: {sum(bool(q) for q in F)} of {len(F)} rows found, {sum(fits(p, q) for p, q in zip(P, F))} true, {sum(q == [] or any(x not in q for x in (p['a'], p['b'])) for p, q in zip(P, F))} lack an asked-about thing")
    for p, h in H:
        for k in (1, 2):
            if len(h[k]) > 1 and not fits(p, h[k][0]):
                C[what(p, h[k][0])][redraw(p, h[k][0], h[k][1])] += 1
    print("  its own wrong first rows, drawn again:"), table(C)
    G = [(r, drawings(r["p"], r["reply"])) for r in T["picture", n]]
    print(f"  picture pupil: {sum(fits(r['p'], h[k][0]) for r, h in G for k in (1, 2) if h[k])} of {sum(bool(h[k]) for r, h in G for k in (1, 2))} rows true; the rows show the right answer in",
          round(np.mean([bool(h[1] and h[2]) and all(x in h[k][0] for k in (1, 2) for x in (r['p']['a'], r['p']['b'])) and read(h[1][0], h[2][0], r['p']['a'], r['p']['b']) == r['p']['key'] for r, h in G]), 2))

S, C, own, by = load(out + ".check.plant.jsonl"), defaultdict(Counter), 0, {r["i"]: r for r in T["check", "main"]}
for r in S:
    p, h, k = r["p"], drawings(r["p"], r["start"] + r["reply"]), r["bad"]
    if len(h[k]) > 1:
        C[what(p, h[k][0])][redraw(p, h[k][0], h[k][1])] += 1
        own += h[k][1] == drawings(p, by[r["i"]]["reply"])[k][0]
print(f"main: mistakes I planted in its true rows ({len(S)}), drawn again (in {own} it is exactly the row it had drawn itself before I spoiled it):"), table(C)

ok = {w: np.array([answer(r["reply"]) == r["p"]["key"] for r in T[w, "main"]]) for w in WAYS}
clean = np.array([bool(re.search(r"Row 1 fits\. Row 2 fits\.", r["reply"])) for r in T["check", "main"]])
print(f"main: both rows fit at the first check in {clean.sum()}: check {ok['check'][clean].mean():.2f}, words {ok['words'][clean].mean():.2f}, picture {ok['picture'][clean].mean():.2f} right there; elsewhere {ok['check'][~clean].mean():.2f}, {ok['words'][~clean].mean():.2f}, {ok['picture'][~clean].mean():.2f}")
mix = np.where(clean, ok["check"], ok["words"])
print(f"  taking check's answer there and words' elsewhere: {mix.mean():.3f}, words alone {ok['words'].mean():.3f}; gains, losses {paired(mix, ok['words'])[:2]}")

R = T["check", "main"]
f, key = [first(r) for r in R], np.array([r["p"]["key"] for r in R])
shows, F = np.array([x is not None for x in f]), np.array([x == k for x, k in zip(f, key)])
print(f"main, what is behind C2: the first two rows show an answer in {shows.sum()}: that one is right in {F[shows].mean():.2f}, the final one in {ok['check'][shows].mean():.2f} (only final right {paired(ok['check'][shows], F[shows])[0]}, only first right {paired(ok['check'][shows], F[shows])[1]}); they show none in {(~shows).sum()}: the final one is right in {ok['check'][~shows].mean():.2f}")
