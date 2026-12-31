"""Step 71 of docs/REVIEW_PLAN.md: a small model reads, exact code imagines. Does that beat the best trained reasoner, and does it know when it is wrong?

    python reader.py check          no model: the puzzles are new, and their key is right
    python reader.py read OUT       the whole system (LocalBackend and the engine), as shipped in step 71
    python reader.py words OUT      step 68's words pupil on the same puzzles (its add-on: WORDS=path)
    python reader.py score OUT      no model
Every stage saves after each batch and resumes. Replies are greedy.
"""
import json, os, random, sys, time

import numpy as np

import puzzles
from lessons import names
from path_test import load
from pupils import Pupil, answer
from path_score import cp, paired
from hyperphantasia import PhantasiaLoop, Status
from hyperphantasia.backends.local import scene_from

PEOPLE = "anna ben carl dora emil fay gus hana ivan jill kurt lena milo nora otto pia".split()
LINE = "Some people wait in one line. The first in the line is served first."
SAY = ("{A} is somewhere in front of {B}.", "{B} stands behind {A}.", "{B} is served later than {A}.", "{A} is closer to the front of the line than {B}.",
       "When {A} is served, {B} is still waiting.", "Looking back from {A}, you can see {B} further down the line.")
ANSWER = {Status.NECESSARY: "yes", Status.IMPOSSIBLE: "no", Status.POSSIBLE: "can't tell"}


def line(seed, per_kind, n):
    rng, out = random.Random(seed), []
    for p in puzzles.draw(seed, (n,), per_kind):
        new = dict(zip(names(p), rng.sample(PEOPLE, n)))
        F, (a, b), C = [(new[x], new[y]) for x, y in p["facts"]], (new[p["a"]], new[p["b"]]), str.capitalize
        out.append(dict(p, a=a, b=b, facts=F, text=" ".join([LINE] + [rng.choice(SAY).format(A=C(x), B=C(y)) for x, y in rng.sample(F, len(F))] + [f"Is {C(a)} in front of {C(b)}?"])))
    return out


def sets():
    J = [(k, p) for k, P in (("main", puzzles.draw(7101, (12,), 80)), ("long", puzzles.draw(7102, (20,), 30)), ("line", line(7103, 40, 8))) for p in P]
    J = [dict(id=f"{k}-{i}", set=k, p=p) for i, (k, p) in enumerate(J)]
    return J[::60] if os.environ.get("SMOKE") else J


def check():
    J = sets()
    old = {json.loads(l)["p"]["text"] for d in ("results", "results67", "results68", "results69") for f in os.listdir(d) if f.endswith(".jsonl") for l in open(f"{d}/{f}") if '"p"' in l}
    ok = 0
    for j in J:
        p, N = j["p"], names(j["p"])
        R = puzzles.reach(len(N), [(N.index(a), N.index(b)) for a, b in p["facts"]])
        a, b = N.index(p["a"]), N.index(p["b"])
        ok += p["key"] == ("yes" if R[a][b] else "no" if R[b][a] else "can't tell")
        assert all(sum(x.lower() in s.lower().replace(",", "").rstrip(".?").split() for x in N) == 2 for s in p["text"].split(". ")[2:])
    print(f"{len(J)} puzzles; key right {ok}; seen before {sum(j['p']['text'] in old for j in J)}")
    for k in ("main", "long", "line"):
        print(k, sum(j["set"] == k for j in J), "|", next(j for j in J if j["set"] == k)["p"]["text"][-330:])


def go(f, size, work):
    J, have, t0 = sets(), {r["id"] for r in load(f)}, time.time()
    G = [J[i:i + size] for i in range(0, len(J), size)]
    for k, b in enumerate(G):
        if all(j["id"] in have for j in b):
            continue
        R = work([j["p"]["text"] for j in b])
        with open(f, "a") as h:
            h.write("".join(json.dumps({**j, **r}) + "\n" for j, r in zip(b, R)))
        print(f"{f.split('/')[-1]} batch {k + 1}/{len(G)}; {time.time() - t0:.0f}s", flush=True)


def read(out):
    from hyperphantasia.backends.local import LocalBackend
    u = LocalBackend(addons=("reader_a.pt", "reader_b.pt"))
    go(out + ".read.jsonl", 16, lambda T: [dict(readings=r) for r in u.read(T)])


def words(out):
    u = Pupil(addon=os.environ["WORDS"], merge=True)
    go(out + ".words.jsonl", 24, lambda T: [dict(reply=r, tokens=n, chance=c) for r, n, c in zip(*u.write(T, [""] * len(T)))])


def score(out):
    from scipy.stats import fisher_exact
    W, res, pool = {r["id"]: r for r in load(out + ".words.jsonl")}, {}, []
    for k in ("main", "long", "line"):
        A = [r for r in load(out + ".read.jsonl") if r["set"] == k]
        I = []
        for r in A:
            s = scene_from(r["p"]["text"], r["readings"])
            v = PhantasiaLoop().think(s)
            single = [ANSWER.get(PhantasiaLoop().think(scene_from(r["p"]["text"], [x])).status) == r["p"]["key"] for x in r["readings"]]
            I.append((ANSWER.get(v.status) == r["p"]["key"], s.extras["agree"], v.confidence, *single))
        ok, agree, sure, one, two = (np.array(x) for x in zip(*I))
        w = np.array([answer(W[r["id"]]["reply"]) == r["p"]["key"] for r in A])
        c = np.array([max(W[r["id"]]["chance"]) if W[r["id"]]["chance"] else 0 for r in A])
        for name, x, q in (("system", ok, sure), ("words pupil", w, c)):
            lo, hi = cp(x.sum(), len(x))
            print(f"{k:5s}{name:12s} right {x.sum():3d}/{len(x)} = {x.mean():.3f} [{lo:.2f},{hi:.2f}]; says it is sure {q.mean():.2f}; Brier {np.mean((q - x) ** 2):.3f}")
        print(f"      one reading and the engine: {one.mean():.3f}, {two.mean():.3f}; readings agree on {agree.sum()}, of those right {ok[agree].sum()}; where not, right {ok[~agree].sum()}/{(~agree).sum()}")
        res[k] = paired(ok, w)
        pool += list(zip(ok, agree))
    o, g = (np.array(x) for x in zip(*pool))
    t = [[(o & g).sum(), (~o & g).sum()], [(o & ~g).sum(), (~o & ~g).sum()]]
    res["flag"] = (int(t[0][0]), int(t[0][1]), fisher_exact(t, "greater")[1])
    print(f"\nall sets: agree on {g.mean():.3f}; right when they agree {t[0][0]}/{g.sum()}, when they do not {t[1][0]}/{(~g).sum()}")
    alive = True
    for i, k in enumerate(sorted(res, key=lambda k: res[k][2])):
        a, b, q = res[k]
        alive = alive and q < .05 / (len(res) - i)
        print(f"  {dict(main='V1', long='V2', line='V3', flag='V4')[k]} {k}: {a} against {b}, p = {q:.2g}: {'holds' if alive else 'fails'}")
    print("  V4 also needs: agree on at least 0.80 and right on at least 0.97 of those:", "yes" if g.mean() >= .8 and t[0][0] >= .97 * g.sum() else "no")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
