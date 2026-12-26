"""DRAFT for step 67 of docs/REVIEW_PLAN.md: the same puzzles worked out in three styles, to train on. Nothing has been trained.

    python lessons.py          checks the drawing rule against listing every row, and prints one example of each style
"""
import itertools, random
from puzzles import draw

def names(p): return sorted({x for f in p["facts"] for x in f})
def before(p, x):
    A = {x}
    while True:
        B = A | {l for l, r in p["facts"] if r in A}
        if B == A: return A - {x}
        A = B
def order(p, S, rng):
    S, out = set(S), []
    while S:
        x = rng.choice(sorted(s for s in S if not any(r == s and l in S for l, r in p["facts"])))
        out.append(x); S.remove(x)
    return out
def pull(p, x, rng):
    """A true row with x as far left as the facts allow."""
    B = before(p, x)
    return order(p, B, rng) + [x] + order(p, set(names(p)) - B - {x}, rng)
def read(r1, r2, a, b):
    s = {r.index(a) < r.index(b) for r in (r1, r2)}
    return "can't tell" if len(s) == 2 else "yes" if True in s else "no"
def said(p):
    """The facts in the order the text states them."""
    T = p["text"].split(". ")[2:]
    return [next(f for f in p["facts"] if set(f) <= set(s.replace(",", " ").replace(".", " ").split())) for s in T[:len(p["facts"])]]
def head(p): return "Facts:\n" + "\n".join(f"{l} < {r}" for l, r in said(p))
def picture(p, rng):
    a, b = p["a"], p["b"]; r = pull(p, a, rng), pull(p, b, rng)
    side = lambda q: f"the {a} is {'left' if q.index(a) < q.index(b) else 'right'} of the {b}"
    assert read(*r, a, b) == p["key"]
    return head(p) + f"\nRow 1, {a} as far left as it can go: {', '.join(r[0])}\nRow 2, {b} as far left as it can go: {', '.join(r[1])}\nIn row 1 {side(r[0])}. In row 2 {side(r[1])}.\nAnswer: {p['key']}"
def words(p, rng):
    a, b = p["a"], p["b"]; out = []
    for x, y in ((a, b), (b, a)):
        seen, todo, s = {x}, [x], []
        while todo:
            z = todo.pop(0); L = [l for l, r in said(p) if r == z and l not in seen]
            for l in L: seen.add(l); todo.append(l)
            if L: s.append(f"Before the {z} comes the {' and the '.join(L)}.")
        if not s: s = [f"Nothing has to come before the {x}."]
        out.append(" ".join(s) + f" So the {y} {'must' if y in seen else 'does not have to'} come before the {x}.")
    return head(p) + "\n" + "\n".join(out) + f"\nAnswer: {p['key']}"
def bare(p, rng): return head(p) + f"\nAnswer: {p['key']}"
if __name__ == "__main__":
    rng = random.Random(0); n = ok = fit = 0
    for p in draw(5, (5, 6, 7), 60):
        r = pull(p, p["a"], rng), pull(p, p["b"], rng); N = names(p)
        s = {o.index(p["a"]) < o.index(p["b"]) for o in itertools.permutations(N) if all(o.index(x) < o.index(y) for x, y in p["facts"])}
        n += 1; ok += read(*r, p["a"], p["b"]) == p["key"] == ("can't tell" if len(s) == 2 else "yes" if True in s else "no")
        fit += all(q.index(x) < q.index(y) for q in r for x, y in p["facts"]) and sorted(said(p)) == sorted(map(tuple, p["facts"]))
    print("answer read off the two rows is right:", ok, "/", n, "; rows and fact lists true:", fit, "/", n)
    p = next(p for p in draw(7, (6,), 3) if p["key"] == "can't tell")
    print(p["text"]); [print("\n---", f.__name__ + "\n" + f(p, rng)) for f in (words, picture, bare)]
