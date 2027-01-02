"""Step 66, part B, of docs/REVIEW_PLAN.md: puzzles for fresh copies of Claude.

    python copies.py size DIR KEYS         24 puzzles with 14, 20, 25 and 30 things, to pick the size
    python copies.py main DIR KEYS         30 puzzles for eight copies, two for each way
    python copies.py score KEYS NAME ANSWERS...     answers: one line each, "number answer sure%"
    python copies.py listed KEYS ANSWERS...         the copies that only list facts
DIR gets only what a copy may see. KEYS stays away from it.
"""
import json, random, re, sys
from pathlib import Path
from puzzles import ASK, THINGS, draw, reach, steps, text

HEAD = ("This is a set of {k} separate puzzles. Work only with your own reasoning. Do not run code, do not search, do not open any other file, and do not "
        "use any tool apart from the one read of this file.\n\nHow to answer each puzzle: {way}\n\n"
        "Your final message must have exactly this form and nothing else:\n"
        "HOW: two or three sentences, decided before you start, on how you are going to solve these.\n"
        "Then one line for each puzzle: its number, then yes, no or can't tell, then how sure you are from 0% to 100%. For example:\n1 yes 90%\n2 can't tell 60%\n"
        "LOOKING BACK: W if you mostly laid out the whole row, or C if you mostly followed only the facts you needed. Then one sentence on what you actually did.\n")
OPEN = " The facts may not settle the question. If yes and no could both be true, the answer is can't tell."
LIST = ("This is a set of {k} separate puzzles. Work only with your own reasoning. Do not run code, do not search, do not open any other file, and do not "
        "use any tool apart from the one read of this file.\n\nWhat to do: {way}\n\nYour final message holds, for each puzzle, its number on a line of its own, then its facts, "
        "one on each line, as\nleft thing < right thing\nwhere the left thing is further left. Use one word for each thing. Nothing else.\n")
WAY = dict(
    straight="Give your first impression at once, without working it out. Do not go back to change an answer." + OPEN,
    words="Think step by step in words. Work out what follows from the facts. Then check whether the opposite answer would also fit every fact." + OPEN,
    picture="Think by drawing. First draw one row with all the things in it that fits every fact. Then try to draw a second row that also fits every fact but gives "
            "the opposite answer." + OPEN,
    facts="Do not answer the questions. For each puzzle, only list its facts.")


def layered(rng, n, hops, kind):
    """n things and n facts; a yes or no needs exactly `hops` facts and no fewer. Can't tell: any open pair."""
    while True:
        o = rng.sample(range(n), n)
        prem = {(o[i], o[rng.choice(range(i + 1, min(n, i + 4)))]) for i in range(n - 1)}
        while len(prem) < n:
            i, j = sorted(rng.sample(range(n), 2))
            prem.add((o[i], o[j]))
        R = reach(n, prem)
        P = [(a, b) for a in range(n) for b in range(n) if a != b and
             (not R[a][b] and not R[b][a] if kind == "can't tell" else steps(n, prem, *((a, b) if kind == "yes" else (b, a))) == hops)]
        if P:
            a, b = rng.choice(P)
            names, prem = rng.sample(THINGS, n), sorted(prem)
            return dict(n=n, hops=hops, key=kind, a=names[a], b=names[b], facts=[(names[x], names[y]) for x, y in prem], text=text(rng, names, prem, a, b))


def put(P, ways, d, keys, name):
    Path(d).mkdir(exist_ok=True, parents=True); Path(keys).mkdir(exist_ok=True, parents=True)
    json.dump(P, open(f"{keys}/{name}.json", "w"))
    for i, w in enumerate(ways):
        body = "\n\n".join(f"{k}. {p['text']}" for k, p in enumerate(P, 1))
        open(f"{d}/{name}_{i + 1}.txt", "w").write((LIST if w == "facts" else HEAD).format(k=len(P), way=WAY[w]) + "\n" + body + "\n")
        print(f"{d}/{name}_{i + 1}.txt", w)


def size(d, keys): put(draw(6670, (14, 20, 25, 30), 2), ["words"], d, keys, "size")


def main(d, keys):
    """15 puzzles where the needed chain grows (30 things), 15 where only the rest of the row grows (chain of 4)."""
    rng = random.Random(6671)
    P = [dict(part="chain", **layered(rng, 30, h, k)) for h in (2, 4, 6, 8, 10) for k in ("yes", "no", "can't tell")]
    P += [dict(part="extra", **layered(rng, n, 4, k)) for n in (10, 15, 20, 25, 30) for k in ("yes", "no", "can't tell")]
    rng.shuffle(P)
    ways = [w for w in WAY for _ in range(2)]
    put(P, ways, d, keys, "main")


def listed(keys, *files):
    """The copies that only list facts: how many they read right, and what the project's engine then answers."""
    from path_test import facts
    from puzzles import engine
    P = json.load(open(f"{keys}/main.json"))
    for f in files:
        B = re.split(r"^\s*#?\s*(?:puzzle\s*)?(\d+)[.:)]?\s*$", open(f).read(), flags=re.I | re.M)
        A = {int(i): facts(t) for i, t in zip(B[1::2], B[2::2])}
        T = [{tuple(x) for x in p["facts"]} for p in P]
        got = [set(A.get(i, [])) for i in range(1, len(P) + 1)]
        print(f"{Path(f).name}: facts read right {sum(len(a & b) for a, b in zip(got, T))}/{sum(map(len, T))}; puzzles with every fact right {sum(a == b for a, b in zip(got, T))}/{len(P)}")


def score(keys, name, *files):
    P = json.load(open(f"{keys}/{name}.json"))
    for f in files:
        A = {int(i): (a.lower().replace("’", "'"), int(s) / 100) for i, a, s in re.findall(r"^\s*(\d+)[.:)]?\s+(yes|no|can['’]t tell)\W+(\d+)\s*%", open(f).read(), re.I | re.M)}
        assert len(A) == len(P), (f, len(A))
        ok = [A[i][0] == p["key"] for i, p in enumerate(P, 1)]
        print(f"{Path(f).name}: {sum(ok)}/{len(P)} right, mean sure {sum(v[1] for v in A.values()) / len(P):.2f}; by things " + ", ".join(
            f"{n}: {sum(o for o, p in zip(ok, P) if p['n'] == n)}/{sum(p['n'] == n for p in P)}" for n in sorted({p["n"] for p in P})))
        for i, (o, p) in enumerate(zip(ok, P), 1):
            if not o:
                print(f"   {i}: {p['n']} things, chain {p.get('hops') if p['key'] != "can't tell" else '-'}, said {A[i][0]} ({A[i][1]:.0%} sure), is {p['key']}")
        for part, by in (("chain", "hops"), ("extra", "n")):
            I = [i for i, p in enumerate(P) if p.get("part") == part and p["key"] != "can't tell"]
            if I:
                print(f"   {part}: " + ", ".join(f"{v}: {sum(ok[i] for i in I if P[i][by] == v)}/{sum(P[i][by] == v for i in I)}" for v in sorted({P[i][by] for i in I})))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
