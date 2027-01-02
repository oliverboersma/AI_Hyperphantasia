"""Step 75 of docs/REVIEW_PLAN.md: a third look where two readings differ, and puzzles that somebody else wrote.

    python outside.py check            no model
    python outside.py read OUT         the reader of step 74 with up to three looks: new puzzles, then the public ones
    python outside.py plain OUT        Phi-4-mini itself, thinking step by step, on the public ones as they were published
    python outside.py plain OUT clear  added after the results: the same with an explicit question and the advice to check each option as it is written
    python outside.py plain OUT same   added after the results: the very text that the reader got, with its yes/no question
    python outside.py score OUT        no model
The public puzzles: BIG-bench Hard, "logical deduction" (Suzgun et al. 2022, MIT licence), from the Hugging Face copy lukaemon/bbh, those of its
750 in which every sentence compares two things. PUBLIC=folder holds the downloaded pages; `check` writes them to results75/public.jsonl.
"""
import json, os, random, re, sys, time

import numpy as np

import puzzles, reader, wide
from lessons import names
from path_score import cp, paired
from path_test import load
from reader import ANSWER, line
from hyperphantasia import PhantasiaLoop
from hyperphantasia.backends.local import facts_of, scene_from

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = f"{HERE}/results75/public.jsonl"
# what the published sentences say: is the first thing earlier than the second? Order: left to right, best place first, oldest first, cheapest first
SAYS = [("to the left of", True), ("to the right of", False), ("finished above", True), ("finished below", False), ("is older than", True),
        ("is newer than", False), ("are less expensive than", True), ("are more expensive than", False)]
KIND = {"In a golf": ("golf", "Did {a} finish above {b}?"), "On a branch": ("birds", "Is the {a} to the left of the {b}?"), "On a shelf": ("books", "Is the {a} to the left of the {b}?"),
        "In an antique": ("cars", "Is the {a} older than the {b}?"), "A fruit": ("fruit", "Are the {a} less expensive than the {b}?")}
NUMBER = dict(first=0, second=1, third=2, fourth=3, fifth=4, sixth=5, seventh=6)


def split(t):
    body, options = t.split("within each paragraph. ")[1].split("\nOptions:\n")
    S = re.split(r"(?<=\.)\s+", body.strip())
    things = [re.sub(r"^(?:and )?(?:an? )?", "", x.strip(" .")).lower() for x in re.split(r",|\band\b", S[0].split(": ", 1)[1])]
    return body.strip(), S[1:], [x for x in things if x], dict(re.findall(r"(\([A-Z]\)) (.*)", options))


def two(s, things):
    from hyperphantasia.backends.local import named
    return named(s, things)


def place(claim, n):
    """The place (from 0) that an option gives to its thing."""
    c = claim.lower()
    w = next((v for k, v in NUMBER.items() if re.search(rf"\b{k}\b", c)), 0)
    back = re.search(r"rightmost|from the right|newest|most expensive|\blast\b", c)
    return n - 1 - w if back else w


def choose(facts, things, options):
    """The options that the facts force."""
    N = list(things)
    full = lambda x: next(iter([t for t in N if t == x] or [t for t in N if x in t.split()]), x)   # "blue" for "blue book" is no mistake
    facts = [(full(a), full(b)) for a, b in facts]
    if not all(x in N for f in facts for x in f):
        return []
    R = puzzles.reach(len(N), [(N.index(a), N.index(b)) for a, b in facts])
    if any(R[i][i] for i in range(len(N))):
        return []
    out = []
    for k, claim in options.items():
        x = N.index(two(claim, N)[0])
        lo, hi = sum(R[i][x] for i in range(len(N))), len(N) - 1 - sum(R[x])
        if lo == hi == place(claim, len(N)):
            out.append(k)
    return out


def fetch(folder):
    out = []
    for w in ("three", "five", "seven"):
        for o in (0, 100, 200):
            for r in json.load(open(f"{folder}/{w}.{o}.json"))["rows"]:
                t, key = r["row"]["input"], r["row"]["target"]
                body, S, things, options = split(t)
                if any(len(two(s, things)) != 2 for s in S):
                    continue
                kind, ask = next(v for k, v in KIND.items() if body.startswith(k))
                F = []
                for s in S:
                    a, b = two(s, things)
                    F.append((a, b) if next(v for k, v in SAYS if k in s) else (b, a))
                C = str.capitalize if kind == "golf" else str
                out.append(dict(id=f"public-{w}-{r['row_idx']}", set=kind, p=dict(n=len(things), key=key, published=t, things=things, options=options, facts=F,
                                                                                text=body + " " + ask.format(a=C(things[0]), b=C(things[1])))))
    os.makedirs(os.path.dirname(FILE), exist_ok=True)
    with open(FILE, "w") as h:
        h.write("".join(json.dumps(j) + "\n" for j in out))


def fresh():
    J = [dict(id=f"{k}-{i}", set=k, p=wide.tell(random.Random(75000 + 1000 * n + i), v, p, 8)) for n, (k, v) in enumerate(wide.TEST.items()) for i, p in enumerate(puzzles.draw(7511 + n, (8,), 40))]
    return J + [dict(id=f"line-{i}", set="line", p=p) for i, p in enumerate(line(7521, 40, 8))]


def sets():
    J = fresh() + load(FILE)
    return J[::60] if os.environ.get("SMOKE") else J


def check():
    if os.environ.get("PUBLIC"):
        fetch(os.environ["PUBLIC"])
    J, U = fresh(), load(FILE)
    old = {j["p"]["text"] for j in wide.sets() + reader.sets()}
    print(len(J), "new puzzles; seen before", sum(j["p"]["text"] in old for j in J), "; keys", {k: sum(j["p"]["key"] == k for j in J) for k in ANSWER.values()})
    good = [choose(j["p"]["facts"], j["p"]["things"], j["p"]["options"]) == [j["p"]["key"]] for j in U]
    print(len(U), "public puzzles; with the facts as I read them, exactly the published answer is forced in", sum(good), "|", {k: sum(j["set"] == k for j in U) for k in ("golf", "birds", "books", "cars", "fruit")},
          "| things", {n: sum(j["p"]["n"] == n for j in U) for n in (3, 5, 7)})
    turn = [choose([f[::-1] for f in j["p"]["facts"]], j["p"]["things"], j["p"]["options"]) == [j["p"]["key"]] for j in U]
    print("with every fact read backwards:", sum(turn))
    perfect = lambda p: "Facts:\n" + "\n".join(f"{a} < {b}" for a, b in p["facts"]) + "\nRow 1, x as"
    print("a perfect reader is trusted on", sum(scene_from(j["p"]["text"], [perfect(j["p"])] * 2).extras["agree"] for j in J + U), "of", len(J + U))
    for j in U[:: 50]:
        print(" ", j["p"]["text"], j["p"]["facts"])


def read(out):
    from hyperphantasia.backends.local import LocalBackend
    u, reader.sets = LocalBackend(looks=3), sets
    reader.go(out + ".read.jsonl", 16, lambda T: [dict(readings=r) for r in u.read(T)])


def truth(p):
    N = p["things"]
    R = puzzles.reach(len(N), [(N.index(a), N.index(b)) for a, b in p["facts"]])
    a, b = N.index(p["things"][0]), N.index(p["things"][1])                   # the question is always about the first two
    return "yes" if R[a][b] else "no" if R[b][a] else "can't tell"


def plain(out, way=""):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    M = "microsoft/Phi-4-mini-instruct"
    tok, m = AutoTokenizer.from_pretrained(M), AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval()
    tok.padding_side = "left"
    U = load(FILE)[::60] if os.environ.get("SMOKE") else load(FILE)
    end = "\n\nThink step by step. End with exactly this line:\nAnswer: (the letter of the right option)"
    if way == "clear":
        end = ("\n\nExactly one of these options is true. Which one? Think step by step: first work out the order, then check each option word for word as it is written above."
               " End with exactly this line:\nAnswer: (the letter of the true option)")
    from listener import THINK
    asks = {j["p"]["text"]: j["p"]["text"] + THINK if way == "same" else j["p"]["published"] + end for j in U}

    def work(T):
        x = tok([tok.apply_chat_template([dict(role="user", content=asks[t])], tokenize=False, add_generation_prompt=True) for t in T], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=450, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]
        return [dict(reply=tok.decode(z, skip_special_tokens=True)) for z in o]
    reader.sets = lambda: U
    reader.go(f"{out}.plain{way}.jsonl", 16, work)


def letter(t, options):
    """The option that a reply settles on: by its letter, or by its words in the last line."""
    m = re.findall(r"answer(?: is)?\W*(?:boxed\W*)?\(?([A-G])\b(?! [a-z])", t, re.I)
    last = t.strip().split("\n")[-1].lower()
    w = [k for k, v in options.items() if v.lower().rstrip(".") in last]
    return f"({m[-1].upper()})" if m else w[0] if len(w) == 1 else None


def show(name, x):
    print(f"{name} {x.sum()}/{len(x)} = {x.mean():.3f} [{cp(x.sum(), len(x))[0]:.2f},{cp(x.sum(), len(x))[1]:.2f}]", end="; ")


def score(out):
    T = load(out + ".read.jsonl")
    own = [r for r in T if not r["id"].startswith("public")]
    pub = [r for r in T if r["id"].startswith("public")]

    def judge(r, looks):
        s = scene_from(r["p"]["text"], r["readings"][:looks])
        v = PhantasiaLoop().think(s)
        if r in own:
            ok = ANSWER.get(v.status) == r["p"]["key"]
        else:
            ok = choose(s.extras["chosen"], r["p"]["things"], r["p"]["options"]) == [r["p"]["key"]]
        return ok, s.extras["agree"], v.confidence

    for title, G in (("new puzzles", own), ("public puzzles", pub)):
        print(title)
        for looks in (2, 3):
            ok, agree, sure = (np.array(x) for x in zip(*(judge(r, looks) for r in G)))
            for k in dict.fromkeys(r["set"] for r in G):
                m = np.array([r["set"] == k for r in G])
                print(f"  up to {looks} looks, {k:5s}", end=" ")
                show("right", ok[m])
                print(f"trusted {agree[m].sum()}, of those right {(ok & agree)[m].sum()}; Brier {np.mean((sure[m] - ok[m]) ** 2):.3f}")
            m = np.array([r["set"] != "fruit" for r in G])
            print(f"  up to {looks} looks, all{' but fruit' if G is pub else ''}:", end=" ")
            show("right", ok[m])
            print(f"trusted {agree[m].mean():.3f}, right when trusted {(ok & agree)[m].sum()}/{agree[m].sum()} = {ok[m & agree].mean():.3f}, else {(ok & ~agree)[m].sum()}/{(~agree)[m].sum()}")
        if G is own:
            print("  T1 trusted on 0.80 or more and right on 0.97 or more of those:", "holds" if agree.mean() >= .8 and ok[agree].mean() >= .97 else "fails")
        else:
            print("  T2 right on 0.90 or more:", "holds" if ok[m].mean() >= .9 else "fails")
            P = {r["id"]: letter(r["reply"], r["p"]["options"]) for r in load(out + ".plain.jsonl")}
            w = np.array([P[r["id"]] == r["p"]["key"] for r in G])
            print("  the same model thinking in words:", end=" ")
            show("right", w[m]), show("fruit", w[~m])
            a, b, q = paired(ok[m], w[m])
            print(f"\n  T3 reading and imagining beats thinking in words: {a} against {b}, p = {q:.2g}: {'holds' if q < .05 else 'fails'}")
            if os.path.exists(out + ".plainclear.jsonl"):
                from listener import said
                P = {r["id"]: letter(r["reply"], r["p"]["options"]) for r in load(out + ".plainclear.jsonl")}
                w = np.array([P[r["id"]] == r["p"]["key"] for r in G])
                print("  added later: clearer instructions:", end=" "), show("right", w[m]), show("fruit", w[~m]), print("against the reader", paired(ok[m], w[m]))
                P = {r["id"]: said(r["reply"]) for r in load(out + ".plainsame.jsonl")}
                w = np.array([P[r["id"]] == truth(r["p"]) for r in G])
                e = np.array([ANSWER.get(PhantasiaLoop().think(scene_from(r["p"]["text"], r["readings"])).status) == truth(r["p"]) for r in G])
                print("  added later: the reader's own yes/no question: in words", end=" "), show("right", w[m]), show("fruit", w[~m])
                print("reader", end=" "), show("right", e[m]), show("fruit", e[~m]), print(paired(e[m], w[m]))


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
