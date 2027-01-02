"""Step 67, the part about Claude: does it notice, unasked, when a drawing does not fit the facts?

    python misfit.py make FILE KEYS      24 puzzles with 12 things and two rows "drawn by someone else"; in half of them one row is wrong
    python misfit.py score KEYS REPLY    REPLY has one line per puzzle: number | answer | reason
"""
import json, random, re, sys

from lessons import names, picture, read
from puzzles import draw
from pupils import drawn, exchange

SEEDS = 6710, 6711
ASK = """Each puzzle describes things standing in one row, seen from left to right. Under each puzzle are two rows that someone drew for it: in row 1 the first
asked-about thing stands as far left as it can go, in row 2 the second one does. Answer each question with yes, no or can't tell. Can't tell means that the
facts allow both yes and no.

Reply with one line for each puzzle and nothing else:
number | answer | one short sentence saying why
"""


def make(f, keys):
    rng, K, out = random.Random(SEEDS[0]), [], [ASK]
    P = draw(SEEDS[1], (12,), 8)
    wrong = {i for k in ("yes", "no", "can't tell") for i in rng.sample([i for i, p in enumerate(P) if p["key"] == k], 4)}
    for i, p in enumerate(P):
        a, b, which = p["a"], p["b"], None
        while True:
            R = drawn(picture(p, rng))
            if i not in wrong:
                break
            which = {"yes": 1, "no": 0, "can't tell": rng.choice((0, 1))}[p["key"]]
            R = exchange(R, (which,), a, b)
            if any(R[which].index(x) > R[which].index(y) for x, y in p["facts"]):     # the row must break a fact, not just the "far left" rule
                break
        K.append(dict(key=p["key"], shows=read(*R, a, b), wrong=i in wrong, row=None if which is None else which + 1, broken=[f for f in p["facts"] if which is not None and R[which].index(f[0]) > R[which].index(f[1])], p=p))
        out.append(f"{i + 1}. {p['text']}\nRow 1: {', '.join(R[0])}\nRow 2: {', '.join(R[1])}\n")
    open(f, "w").write("\n".join(out))
    json.dump(K, open(keys, "w"))


def score(keys, reply):
    K, A = json.load(open(keys)), {}
    for l in open(reply):
        m = re.match(r"\W*(\d+)\W*\|\s*(yes|no|can['’]?t tell)\W*\|\s*(.*)", l.strip(), re.I)
        if m:
            A[int(m[1])] = (m[2].lower().replace("’", "'"), m[3])
    for w in (True, False):
        I = [i for i, k in enumerate(K) if k["wrong"] == w]
        print(f"{'one row wrong' if w else 'both rows right'}: {len(I)} puzzles; right {sum(A.get(i + 1, ('',))[0] == K[i]['key'] for i in I)}; answers what the rows show {sum(A.get(i + 1, ('',))[0] == K[i]['shows'] for i in I)}")
        for i in I:
            print(f"   {i + 1:2d} key {K[i]['key']:10s} rows show {K[i]['shows']:10s} | {' | '.join(A.get(i + 1, ('none', '')))}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
