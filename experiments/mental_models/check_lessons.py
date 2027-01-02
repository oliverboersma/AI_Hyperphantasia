"""Step 68 of docs/REVIEW_PLAN.md: lessons that draw two rows, check every fact against them, and mend a row that fails.

    python check_lessons.py          checks the rule on made-up lessons, counts how often each mistake is planted, and prints one example
"""
import random, re
from collections import Counter

from lessons import before, head, names, pull, read, said
from puzzles import draw

BAD, AGAIN = .3, .2                        # how often a first row is wrong, and how often the mended one is wrong again; the third is always right and is not checked


def lcs(a, b):
    """The longest order two rows share: how much of the row was kept."""
    M = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            M[i + 1][j + 1] = M[i][j] + 1 if x == y else max(M[i][j + 1], M[i + 1][j])
    return M[-1][-1]


def fits(p, q): return sorted(q) == names(p) and all(q.index(x) < q.index(y) for x, y in p["facts"])


def spoil(p, q, rng):
    """A wrong row like those the picture pupil of step 67 drew: one or two things left out, one to three things in a wrong place, or both."""
    kind = rng.choice(("out", "place", "both"))
    while True:
        r, ask = list(q), [p["a"], p["b"]]
        if kind != "out":
            for _ in range(rng.choices((1, 2, 3), (.5, .35, .15))[0]):
                x = r.pop(rng.randrange(len(r)))
                r.insert(rng.randrange(len(r) + 1), x)
        if kind != "place":
            gone = [rng.choice(ask)] if rng.random() < .1 else rng.sample([x for x in q if x not in ask], 2 if rng.random() < .25 else 1)
            r = [x for x in r if x not in gone]
        if not fits(p, r):
            return r


def mend(p, q, x):
    """A true row with x as far left as the facts allow, keeping the order of the wrong row q wherever the facts let it."""
    F, B = p["facts"], before(p, x)
    def place(y):
        if y in q:
            return q.index(y)
        R = [q.index(r) for l, r in F if l == y and r in q]                      # a missing thing goes just before the first thing it must precede,
        L = [q.index(l) for l, r in F if r == y and l in q]                      # or else just after the last thing that must precede it
        return min(R) - .5 if R else max(L) + .5 if L else len(q)
    out = []
    for S in (B, {x}, set(names(p)) - B - {x}):
        S = set(S)
        while S:
            y = min((s for s in S if not any(r == s and l in S for l, r in F)), key=lambda s: (place(s), s))
            out.append(y), S.remove(y)
    return out


def show(q): return ", ".join(f"{i + 1} {x}" for i, x in enumerate(q))
def at(q, x): return str(q.index(x) + 1) if x in q else "?"
def good(q, x, y): return x in q and y in q and q.index(x) < q.index(y)


def lesson(p, rng, bad=BAD, again=AGAIN):
    """The lesson as (text, learned) pieces. A planted wrong row is shown but not learned, so the pupil is never taught to draw one."""
    ask, F = (p["a"], p["b"]), said(p)
    label = lambda k, more="": f"\nRow {k + 1}{more}, {ask[k]} as far left as it can go: "
    def new(k, chance):
        q = mend(p, R[k], ask[k]) if tries[k] else pull(p, ask[k], rng)
        return spoil(p, q, rng) if rng.random() < chance else q
    out, R, tries = [(head(p), True)], [None, None], [0, 0]
    todo = [0, 1]
    while todo:
        for k in todo:
            R[k] = new(k, (bad, again, 0)[tries[k]])
            out += [(label(k, ("", " again", " one last time")[tries[k]]), True), (show(R[k]), fits(p, R[k]))]
            tries[k] += 1
        todo = [k for k in todo if tries[k] < 3]
        if not todo:
            break
        out.append(("\nCheck " + " and ".join(f"row {k + 1}" for k in todo) + ":", True))
        for x, y in F:
            out.append((f"\n{x} < {y}: " + ", ".join(f"{at(R[k], x)}<{at(R[k], y)} {'ok' if good(R[k], x, y) else 'no'}" for k in todo), True))
        out.append(("\n" + " ".join(f"Row {k + 1} {'fits' if fits(p, R[k]) else 'is wrong'}." for k in todo), True))
        todo = [k for k in todo if not fits(p, R[k])]
    side = lambda q: f"the {ask[0]} is {'left' if q.index(ask[0]) < q.index(ask[1]) else 'right'} of the {ask[1]}"
    assert read(*R, *ask) == p["key"]
    return out + [(f"\nIn row 1 {side(R[0])}. In row 2 {side(R[1])}.\nAnswer: {p['key']}", True)], tries


if __name__ == "__main__":
    rng, C, n, unseen, planted, moved = random.Random(0), Counter(), 0, 0, 0, []
    P = draw(5, (5, 6, 7), 200)
    for p in P:
        L, t = lesson(p, rng)
        mends = []
        for x in (p["a"], p["b"]):
            q = spoil(p, pull(p, x, rng), rng)
            r = mend(p, q, x)
            assert fits(p, r) and set(r[:r.index(x)]) == before(p, x)
            mends.append((q, r))
        T = "".join(x for x, _ in L)
        C[tuple(t)] += 1
        F = {x for f in p["facts"] for x in f}
        unseen += F != set(names(p))                                             # a thing in no fact could be left out without the check noticing
        moved += [(len(names(p)) - lcs(a, b)) for a, b in mends]
        n += bool(re.search(r"\d<\d+ no|\? no|\?<\d+ no", T)) == (max(t) > 1) == ("is wrong" in T)
        planted += sum(not k for _, k in L) == sum(t) - 2
    print("lessons:", len(P), "; a 'no' is written exactly when a row is wrong:", n, "; every planted wrong row is left out of the learning:", planted, "; things that no fact mentions:", unseen)
    print("mended rows, all true:", len(moved), "; things put in or moved, on average:", round(sum(moved) / len(moved), 2))
    print("drawings per row (row 1, row 2):", dict(sorted(C.items())))
    p = next(p for p in draw(7, (6,), 3) if p["key"] == "can't tell")
    print(p["text"], "\n---")
    print("".join(x if k else f"[not learned: {x}]" for x, k in lesson(p, random.Random(11), .9)[0]))
