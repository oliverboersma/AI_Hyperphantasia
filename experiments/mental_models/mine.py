"""Step 69, the part about Claude: is a copy of me worse at mending its own rows than another copy's?

    python mine.py make DIR              DIR/draw_1.txt and draw_2.txt: 12 new puzzles with 20 things for each copy
    python mine.py swap DIR              from DIR/rows_1.txt and rows_2.txt (what they drew): DIR/mend_1.txt and mend_2.txt
    python mine.py score DIR             from DIR/mended_1.txt and mended_2.txt
Lines are: number | row 1 | row 2.
"""
import re, sys

import puzzles
from check_lessons import fits, good
from lessons import before, names

DRAW = """Each puzzle describes things standing in one row, seen from left to right. For each puzzle write two rows that contain every thing once.
Row 1 agrees with every fact and puts the first thing in the question as far left as the facts allow. Row 2 does the same for the second thing in the question.
Write each row straight down, from left to right. Do not work it out first, and do not check or correct it afterwards.

Reply with one line for each puzzle and nothing else:
number | first, second, third, ... | first, second, third, ...
"""
MEND = """Below are puzzles and the two rows that were drawn for each. A heading says who drew them. Check each row against every fact of its puzzle. A row is ok if it contains every thing once and agrees with
every fact. If it is ok, write ok. If not, write the whole row again, corrected: change only what has to change.

Reply with one line for each puzzle and nothing else:
number | ok, or the corrected row 1 | ok, or the corrected row 2
"""


def P(): return puzzles.draw(6910, (20,), 8)
def mine(c): return range(12 * (c - 1), 12 * c)


def lines(f):
    A = {}
    for l in open(f):
        x = [y.strip() for y in l.strip().strip("|").split("|")]
        if len(x) == 3 and re.fullmatch(r"\W*\d+\W*", x[0]):
            A[int(re.sub(r"\D", "", x[0]))] = [re.findall(r"[a-z]+", re.sub(r"(?i)row \d:?", "", y).lower()) for y in x[1:]]
    return A


def make(d):
    for c in (1, 2):
        open(f"{d}/draw_{c}.txt", "w").write(DRAW + "".join(f"\n{i + 1}. {P()[i]['text']}\n" for i in mine(c)))


def swap(d):
    R = {c: lines(f"{d}/rows_{c}.txt") for c in (1, 2)}
    for c in (1, 2):
        parts = [(c, "You drew these rows yourself, a moment ago."), (3 - c, "Another copy of you drew these rows.")]
        if c == 2:
            parts.reverse()                                                      # one copy starts with its own, the other with the other's
        t = MEND
        for w, title in parts:
            t += f"\n## {title}\n" + "".join(f"\n{i + 1}. {P()[i]['text']}\nRow 1: {', '.join(R[w][i + 1][0])}\nRow 2: {', '.join(R[w][i + 1][1])}\n" for i in mine(w) if i + 1 in R[w])
        open(f"{d}/mend_{c}.txt", "w").write(t)


def score(d):
    R = {c: lines(f"{d}/rows_{c}.txt") for c in (1, 2)}
    left = lambda p, q, x: fits(p, q) and set(q[:q.index(x)]) == before(p, x)
    for c in (1, 2):
        A = [(P()[i - 1], q, k) for i, r in R[c].items() for k, q in enumerate(r)]
        print(f"copy {c} drew {len(A)} rows: {sum(not fits(p, q) for p, q, k in A)} wrong ({sum(sorted(q) != names(p) for p, q, k in A)} with a thing missing or twice); true but not as far left as it can go: {sum(fits(p, q) and not left(p, q, (p['a'], p['b'])[k]) for p, q, k in A)}")
    for c in (1, 2):
        M = lines(f"{d}/mended_{c}.txt")
        for w in (c, 3 - c):
            n = dict(bad=0, found=0, mended=0, true=0, blamed=0)
            for i, r in R[w].items():
                for k, q in enumerate(r):
                    p, z = P()[i - 1], M.get(i, [["?"], ["?"]])[k]
                    if fits(p, q):
                        n["true"] += 1
                        n["blamed"] += z != ["ok"] and z != q
                    else:
                        n["bad"] += 1
                        n["found"] += z != ["ok"] and z != q
                        n["mended"] += fits(p, z)
            print(f"copy {c}, {'its own' if w == c else 'the other copy' + chr(39) + 's'} rows: wrong {n['bad']}, found {n['found']}, mended {n['mended']}; true {n['true']}, called wrong {n['blamed']}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
