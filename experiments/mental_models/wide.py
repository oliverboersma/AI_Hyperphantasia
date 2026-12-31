"""Step 74 of docs/REVIEW_PLAN.md: teach the reader more ways to say "this comes before that", then test it on kinds of stories it never saw.

    python wide.py check            no model: puzzles, wording, keys; prints examples
    python wide.py train OUT        from reader a (READER=path); resumes
    python wide.py read OUT NEW     the test, with the new reader (NEW=1: reads twice, the second time with the facts in reverse order) or as shipped in step 71 (NEW=0)
    python wide.py words OUT        step 68's words pupil on the same puzzles (WORDS=path)
    python wide.py score OUT        no model
"""
import json, os, random, re, sys, time

import numpy as np

import own, puzzles
from lessons import names, said
from path_score import cp, paired
from path_test import load
from pupils import DAY, EVENTS, SAY as DAY_SAY, Pupil, answer
from reader import ANSWER, go as _go
from hyperphantasia import PhantasiaLoop
from hyperphantasia.backends.local import LocalBackend, scene_from, turned

STEPS = 160
# kind: (opening, things, sentences, question); {a} comes before {b}
TRAIN = {
    "row": (puzzles.INTRO, puzzles.THINGS, puzzles.SAY + ("The {a} is closer to the left end than the {b}.", "Looking right from the {a}, you can see the {b}."), puzzles.ASK),
    "day": (DAY, EVENTS, DAY_SAY + ("When the {a} begins, the {b} is still hours away.", "The {a} comes sooner than the {b}."), "Is the {a} earlier than the {b}?"),
    "road": ("Some buildings stand along one road. You drive down the road from its beginning.",
             "school church bank hotel bakery library museum station theatre hospital garage pharmacy cinema farm mill tavern".split(),
             ("You pass the {a} before you reach the {b}.", "The {b} is further down the road than the {a}.", "The {a} is nearer to the beginning of the road than the {b}.", "Once you are at the {b}, the {a} is already behind you.",
              "At the {a} you still have the {b} ahead of you.", "The {b} comes at some point after the {a}.", "Driving on from the {a}, you will get to the {b}."), "Do you pass the {a} before the {b}?"),
    "train": ("A train has one engine at the front, and behind it one wagon of each kind.",
              "coal timber cattle grain steel mail milk gravel cement fruit cotton salt oil sand paper sugar".split(),
              ("The {a} wagon is closer to the engine than the {b} wagon.", "The {b} wagon rolls somewhere behind the {a} wagon.", "Counting from the engine, you come to the {a} wagon sooner than to the {b} wagon.",
               "The {b} wagon is nearer to the end of the train than the {a} wagon.", "The {a} wagon is pulled along ahead of the {b} wagon.", "When the {a} wagon enters the tunnel, the {b} wagon is still outside."),
              "Is the {a} wagon ahead of the {b} wagon?"),
    "list": ("A list of jobs is worked through from the top.",
             "sweeping dusting ironing cooking baking painting mowing digging washing sewing packing polishing sorting filing typing raking".split(),
             ("{A} is higher on the list than {b}.", "{B} is further down the list than {a}.", "{A} has to be done before {b}.", "{B} must wait until {a} is finished.", "By the time you turn to {b}, {a} is done.", "{A} is nearer to the top than {b}."),
             "Is {a} higher on the list than {b}?"),
    "river": ("Some towns lie along one river, which flows from its spring to the sea.",
              "alden brook corley dunham eston farley gorton hadley ilford kelby linton marlow norby oakham preston quarley".split(),
              ("{A} lies upstream of {B}.", "{B} is downstream from {A}.", "A boat drifting past {A} will later drift past {B}.", "{A} is closer to the spring than {B}.", "The water reaches {A} before it reaches {B}.", "{B} is nearer to the sea than {A}."),
              "Is {A} upstream of {B}?"),
}
TEST = {
    "race": ("Some runners ran one race. No two of them finished together.",
             "amir bella clara david ella felix greta hugo iris jonas karl laura mira noah olga paul".split(),
             ("{A} crossed the finish line before {B}.", "{B} finished somewhere behind {A}.", "{A} was faster than {B}.", "When {A} finished, {B} was still running.", "{B} came in later than {A}.", "{A} got a better place than {B}."),
             "Did {A} finish ahead of {B}?"),
    "book": ("A book has one chapter on each of these animals. You read it from the first page to the last.",
             "tiger zebra otter eagle whale horse camel sheep goose snake mouse panda koala moose raven beaver".split(),
             ("The chapter on the {a} comes before the one on the {b}.", "You read about the {b} only after you have read about the {a}.", "The chapter on the {b} is closer to the end of the book than the one on the {a}.",
              "When you get to the {b}, the {a} is some pages back.", "The {a} has its chapter on an earlier page than the {b}.", "After the chapter on the {a}, the {b} is still to come."),
             "Does the chapter on the {a} come before the one on the {b}?"),
}


def tell(rng, kind, p, N):
    intro, things, say, ask = kind
    new = dict(zip(names(p), rng.sample(list(things), N)))
    F, a, b, C = [(new[x], new[y]) for x, y in p["facts"]], new[p["a"]], new[p["b"]], str.capitalize
    put = lambda t, x, y: t.format(a=x, b=y, A=C(x), B=C(y))
    G = rng.sample(F, len(F))
    return dict(p, a=a, b=b, facts=F, told=G, text=" ".join([intro] + [put(rng.choice(say), x, y) for x, y in G] + [put(ask, a, b)]))


def lessons(out=None, way=None):
    """Only reading: the facts in the order of the story, then the line at which a reader stops."""
    rng, P = random.Random(7400), puzzles.draw(7400, (4, 5, 6, 7, 8), 86)
    L = []
    for i, p in enumerate(P[:STEPS * own.BATCH]):
        q = tell(rng, TRAIN[list(TRAIN)[i % len(TRAIN)]], p, p["n"])
        L.append((q, [("Facts:\n" + "\n".join(f"{a} < {b}" for a, b in q["told"]) + f"\nRow 1, {q['a']} as far left as it can go:", True)]))
    return L


def sets():
    J = [dict(id=f"{k}-{i}", set=k, p=tell(random.Random(74000 + 1000 * n + i), v, p, 8)) for n, (k, v) in enumerate(TEST.items()) for i, p in enumerate(puzzles.draw(7411 + n, (8,), 40))]
    return J + [dict(id=f"row-{i}", set="row", p=p) for i, p in enumerate(puzzles.draw(7421, (12,), 40))]


def check():
    L, J = lessons(), sets()
    same = {s for v in TRAIN.values() for s in v[2]} & {s for v in TEST.values() for s in v[2]}
    ok = 0
    for p in [q for q, _ in L] + [j["p"] for j in J]:
        N = names(p)
        R = puzzles.reach(len(N), [(N.index(a), N.index(b)) for a, b in p["facts"]])
        a, b = N.index(p["a"]), N.index(p["b"])
        ok += p["key"] == ("yes" if R[a][b] else "no" if R[b][a] else "can't tell")
        story = re.split(r"(?<=[.?])\s+", p["text"])[1:-1]
        two = [s for s in story if sum(x in re.findall("[a-z]+", s.lower()) for x in N) == 2]
        assert len(two) == len(p["facts"]), p["text"]
    print(f"{len(L)} lessons, {len(J)} test puzzles, keys right {ok}; sentences shared by lessons and new kinds: {len(same)}; things shared: {len({t for v in TRAIN.values() for t in v[1]} & {t for v in TEST.values() for t in v[1]})}")
    for p, t in L[2:6]:
        print("\n" + p["text"] + "\n" + t[0][0])
    # a perfect reader must give a perfect score, so that the plain-code checks do not stumble over the new wording
    n = 0
    for j in J:
        p = j["p"]
        r = "Facts:\n" + "\n".join(f"{a} < {b}" for a, b in p["facts"]) + f"\nRow 1, {p['a']} as"
        s = scene_from(p["text"], [r, r])
        n += ANSWER.get(PhantasiaLoop().think(s).status) == p["key"] and s.extras["agree"]
    print(f"\nwith perfect readings: right and trusted {n} of {len(J)}")


def go(f, size, work):
    import reader
    reader.sets = lambda: sets()[::45] if os.environ.get("SMOKE") else sets()
    _go(f, size, work)


def train(out):
    own.lessons, own.OLD, own.START = lessons, {"a": os.environ["READER"]}, {"wide": "a"}
    own.train(out, "wide", 2 if os.environ.get("SMOKE") else STEPS)


def read(out, new):
    u = LocalBackend(addons=(f"{out}.wide.pt",), folder="/", twice=True) if int(new) else LocalBackend(addons=("reader_a.pt", "reader_b.pt"), twice=False)
    go(f"{out}.{'new' if int(new) else 'old'}.jsonl", 16, lambda T: [dict(readings=r) for r in u.read(T)])


def words(out):
    u = Pupil(addon=os.environ["WORDS"], merge=True)
    go(out + ".words.jsonl", 24, lambda T: [dict(reply=r, tokens=n) for r, n, _ in zip(*u.write(T, [""] * len(T)))])


def score(out):
    ok, agree, sure, res = {}, {}, {}, {}
    T = {w: load(f"{out}.{w}.jsonl") for w in ("new", "old", "words")}
    key = np.array([r["p"]["key"] for r in T["new"]])
    kind = np.array([r["set"] for r in T["new"]])
    assert all([r["id"] for r in T[w]] == [r["id"] for r in T["new"]] for w in T)
    for w in ("new", "old"):
        V = [(s := scene_from(r["p"]["text"], r["readings"]), PhantasiaLoop().think(s)) for r in T[w]]
        ok[w] = np.array([ANSWER.get(v.status) for _, v in V]) == key
        agree[w], sure[w] = np.array([s.extras["agree"] for s, _ in V]), np.array([v.confidence for _, v in V])
    ok["words"] = np.array([answer(r["reply"]) for r in T["words"]]) == key
    for k in ("race", "book", "row"):
        m = kind == k
        print(k + ": " + "; ".join(f"{w} {ok[w][m].sum()}/{m.sum()} = {ok[w][m].mean():.3f} [{cp(ok[w][m].sum(), m.sum())[0]:.2f},{cp(ok[w][m].sum(), m.sum())[1]:.2f}]" for w in ok))
        for w in agree:
            g = agree[w] & m
            print(f"   {w}: readings agree on {g.sum()}, of those right {ok[w][g].sum()}; stated confidence {sure[w][m].mean():.2f}, Brier {np.mean((sure[w][m] - ok[w][m]) ** 2):.3f}")
    n = kind != "row"
    res["W1 new reader beats the shipped one on new kinds"], res["W2 new reader beats the words pupil on new kinds"] = paired(ok["new"][n], ok["old"][n]), paired(ok["new"][n], ok["words"][n])
    alive = True
    for i, k in enumerate(sorted(res, key=lambda k: res[k][2])):
        a, b, q = res[k]
        alive = alive and q < .05 / (len(res) - i)
        print(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if alive else 'fails'}")
    print(f"  W3 old kind stays at 0.95 or more: {ok['new'][~n].mean():.3f}: {'holds' if ok['new'][~n].mean() >= .95 else 'fails'}")
    g = agree["new"] & n
    print(f"  W4 new kinds: agree on 0.80 or more ({g.sum() / n.sum():.3f}) and right on 0.97 or more of those ({ok['new'][g].mean():.3f}): {'holds' if g.sum() / n.sum() >= .8 and ok['new'][g].mean() >= .97 else 'fails'}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
