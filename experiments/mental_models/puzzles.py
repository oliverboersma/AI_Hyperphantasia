"""Step 66 of docs/REVIEW_PLAN.md: things in a row; the answer is yes, no or can't tell.

    python puzzles.py check          the key against two other methods, and that the repository's own parser cannot read the wording
"""
import itertools, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
THINGS = ("cup fork lamp book clock vase phone candle bowl key pen mug plate radio shell coin brush hat drum kite "
          "rope ball glove stamp whistle spoon ring basket mirror bell").split()
INTRO = "Some things stand in one row. You look at them from left to right."
SAY = ("The {a} is somewhere to the left of the {b}.", "You see the {a} before you see the {b}.", "The {b} stands further right than the {a}.",
       "By the time you see the {b}, you have already seen the {a}.", "Starting at the {a}, you look right to find the {b}.",
       "The {a} comes earlier in the row than the {b}.")
ASK = "Is the {a} further left than the {b}?"


def reach(n, prem):
    R = [[False] * n for _ in range(n)]
    for a, b in prem:
        R[a][b] = True
    for k, i, j in itertools.product(range(n), repeat=3):
        R[i][j] = R[i][j] or (R[i][k] and R[k][j])
    return R


def steps(n, prem, a, b):
    """The fewest facts that lead from a to b."""
    seen, edge, d = {a}, {a}, 0
    while edge:
        d += 1
        edge = {y for x, y in prem if x in edge} - seen
        if b in edge:
            return d
        seen |= edge
    return None


def text(rng, names, prem, a, b):
    prem = list(prem)
    rng.shuffle(prem)
    return " ".join([INTRO] + [rng.choice(SAY).format(a=names[x], b=names[y]) for x, y in prem] + [ASK.format(a=names[a], b=names[b])])


def puzzle(rng, n, kind):
    """n things and n facts, everything tied to something. Yes and no need at least two facts to be joined."""
    while True:
        o = rng.sample(range(n), n)
        prem = {(o[i], o[rng.choice(range(i + 1, min(n, i + 4)))]) for i in range(n - 1)}
        while len(prem) < n:
            i, j = sorted(rng.sample(range(n), 2))
            prem.add((o[i], o[j]))
        R = reach(n, prem)
        P = [(a, b) for a, b in itertools.permutations(range(n), 2) if (a, b) not in prem and (b, a) not in prem
             and {"yes": R[a][b], "no": R[b][a], "can't tell": not R[a][b] and not R[b][a]}[kind]]
        if P:
            a, b = rng.choice(P)
            names, prem = rng.sample(THINGS, n), sorted(prem)
            return dict(n=n, key=kind, a=names[a], b=names[b], facts=[(names[x], names[y]) for x, y in prem], text=text(rng, names, prem, a, b))


def draw(seed, sizes, per_kind):
    rng = random.Random(seed)
    out = [puzzle(rng, n, k) for n in sizes for k in ("yes", "no", "can't tell") for _ in range(per_kind)]
    rng.shuffle(out)
    return out


def engine(facts, a, b):
    """The project's reasoning path on a list of facts (left, right). Returns its answer and confidence."""
    from hyperphantasia import PhantasiaLoop, Scene, Status
    from hyperphantasia.scene import Query
    s = Scene("spatial", extras={"row": True})
    ids = {}
    for x in [y for f in facts for y in f] + [a, b]:
        ids.setdefault(x, None)
    for x in ids:
        ids[x] = s.entity(x)
    for x, y in facts:
        s.add("left_of", ids[x], ids[y], source=f"{x} < {y}")
    s.query = Query("left_of", (ids[a], ids[b]))
    r = PhantasiaLoop().think(s)
    return {Status.NECESSARY: "yes", Status.IMPOSSIBLE: "no", Status.POSSIBLE: "can't tell"}.get(r.status, "clash"), r.confidence


def check():
    from hyperphantasia.backends.offline import OfflineBackend
    P = draw(1, (4, 5, 6, 7), 8)
    ok = eng = 0
    for p in P:
        T = sorted({x for f in p["facts"] for x in f})
        s = {o.index(p["a"]) < o.index(p["b"]) for o in itertools.permutations(T) if all(o.index(x) < o.index(y) for x, y in p["facts"])}
        ok += p["key"] == ("can't tell" if len(s) == 2 else "yes" if True in s else "no")
        eng += engine(p["facts"], p["a"], p["b"])[0] == p["key"]
    print(f"key against listing every row: {ok}/{len(P)}; the project's engine on the true facts: {eng}/{len(P)}")
    for s in SAY:
        t = s.format(a="cup", b="fork") + " The fork is left of the key. Is the cup left of the key?"
        try:
            sc = OfflineBackend().envision(t)
            print(f"  own parser: {len(sc.relations) if hasattr(sc, 'relations') else len(sc.premises)} of 2 facts read | {s}")
        except Exception as e:
            print(f"  own parser: refuses ({type(e).__name__}) | {s}")
    print("\n" + P[0]["text"], "->", P[0]["key"])


if __name__ == "__main__":
    check()
