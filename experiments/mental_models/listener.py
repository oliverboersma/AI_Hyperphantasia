"""Step 72 of docs/REVIEW_PLAN.md: does the engine's explanation of one question help a listener answer another one about the same row?

    python listener.py check            no model; prints one example
    python listener.py run OUT SET      MODEL picks the listener; SET is pilot or test; saves after each batch and resumes
    python listener.py score OUT...     no model
    python listener.py why OUT          no model; added after the results of the second test
"""
import json, os, random, re, sys, time

import numpy as np

import puzzles
from lessons import names
from path_score import paired
from path_test import load, parse
from hyperphantasia import ListenerModel, PhantasiaLoop, Scene
from hyperphantasia.scene import Query

THINK = (" Think step by step in words. The facts may not settle the question. If yes and no could both be true, the answer is can't tell."
         "\n\nEnd with exactly this line:\nAnswer: yes, no or can't tell")
WAYS = ("story", "twice", "old", "fixed")
END = " Answer at once, without any explanation. The facts may not settle the question. If yes and no could both be true, the answer is can't tell.\n\nAnswer with exactly one of: yes, no, can't tell"


def explain(p):
    s = Scene("spatial", extras={"row": True})
    told = p["text"].split(". ")[2:]
    for a, b in p["facts"]:
        s.add("left_of", s.entity(a), s.entity(b), source=next(t for t in told if {a, b} <= set(re.findall("[a-z]+", t))))
    s.query = Query("left_of", (s.entity(p["a"]), s.entity(p["b"])))
    new = PhantasiaLoop().think(s, ListenerModel(prefers="words")).explanation
    old = "\n\n".join(q for q in new.split("\n\n") if not q.startswith("What is really fixed"))
    assert old != new
    return old, new


def sets(name):
    """Follow-ups: another pair, not stated outright, with a third each of yes, no and can't tell; so also for the first questions."""
    seed, k = dict(pilot=(7201, 4), test=(7202, 20), try2=(7203, 4), test2=(7204, 20))[name]
    end = THINK if name.endswith("2") else END
    rng, out = random.Random(seed), []
    for first in puzzles.draw(seed, (7,), 3 * k):
        want = puzzles_kinds[sum(j["first"] == first["key"] for j in out) % 3]
        N, F = names(first), {tuple(f) for f in first["facts"]}
        R = puzzles.reach(7, [(N.index(a), N.index(b)) for a, b in F])
        P = [(a, b) for a in N for b in N if a != b and {a, b} != {first["a"], first["b"]} and (a, b) not in F and (b, a) not in F
             and want == ("yes" if R[N.index(a)][N.index(b)] else "no" if R[N.index(b)][N.index(a)] else "can't tell")]
        if not P:
            out.append(dict(first=first["key"], key=want, skip=True))
            continue
        a, b = rng.choice(P)
        story = first["text"][:first["text"].rindex(". ") + 1]
        q = puzzles.ASK.format(a=a, b=b)
        old, new = explain(first)
        said = f"Someone was asked: {first['text'][len(story):].strip()} They answered:\n\n"
        T = dict(story=story, twice=f"{story}\n\nOnce more: {story}", old=f"{story}\n\n{said}{old}", fixed=f"{story}\n\n{said}{new}")
        out.append(dict(first=first["key"], key=want, a=a, b=b, asks={w: f"{T[w]}\n\nNow another question about the same row. {q}{end}" for w in WAYS}))
    return [dict(j, i=i) for i, j in enumerate(out) if "skip" not in j]


puzzles_kinds = ("yes", "no", "can't tell")


def check():
    for s in ("pilot", "test"):
        J = sets(s)
        print(s, len(J), "follow-ups;", {k: sum(j["key"] == k for j in J) for k in puzzles_kinds}, "after first answers", {k: sum(j["first"] == k for j in J) for k in puzzles_kinds})
    print(J[4]["asks"]["fixed"], "\n->", J[4]["key"])


def run(out, name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    M = os.environ["MODEL"]
    tok = AutoTokenizer.from_pretrained(M)
    tok.padding_side = "left"
    f, think = f"{out}.{name}.jsonl", name.endswith("2")                          # the second test: the listener may think, and "story" is left out
    have = {(r["i"], r["way"]) for r in load(f)}
    J = sorted((dict(i=j["i"], way=w, key=j["key"], first=j["first"], ask=j["asks"][w]) for j in sets(name) for w in WAYS[think:]), key=lambda r: (r["way"], r["i"]))
    G = [J[i:i + 16] for i in range(0, len(J), 16)]
    m, t0 = AutoModelForCausalLM.from_pretrained(M, dtype=torch.bfloat16).eval(), time.time()
    for k, b in enumerate(G):
        if all((r["i"], r["way"]) in have for r in b):
            continue
        x = tok([tok.apply_chat_template([dict(role="user", content=r["ask"])], tokenize=False, add_generation_prompt=True) for r in b], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            o = m.generate(**x, max_new_tokens=450 if think else 12, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id or tok.eos_token_id)[:, x["input_ids"].shape[1]:]
        with open(f, "a") as h:
            h.write("".join(json.dumps({**{q: v for q, v in r.items() if q != "ask"}, "reply": tok.decode(z, skip_special_tokens=True), "model": M}) + "\n" for r, z in zip(b, o)))
        print(f"{f.split('/')[-1]} batch {k + 1}/{len(G)}; {time.time() - t0:.0f}s", flush=True)


def said(t):
    if len(t) > 60:                                                              # a reply with its thinking: only the answer line counts
        return parse(t)[0] or "none"
    m = re.search(r"can['’]?t tell|cannot tell|can not tell|\byes\b|\bno\b", t.lower())
    return "none" if not m else "can't tell" if m[0].startswith("can") else m[0]


def score(*outs):
    res = {}
    for o in outs:
        T = load(o)
        ways = [w for w in WAYS if any(r["way"] == w for r in T)]
        A = {w: np.array([said(r["reply"]) for r in sorted((r for r in T if r["way"] == w), key=lambda r: r["i"])]) for w in ways}
        key = np.array([r["key"] for r in sorted((r for r in T if r["way"] == "twice"), key=lambda r: r["i"])])
        print(f"\n{T[0]['model']}: {len(key)} follow-ups")
        for w in ways:
            print(f"  {w:6s} right {(A[w] == key).mean():.2f}; " + "; ".join(f"{k} {(A[w][key == k] == k).mean():.2f}" for k in puzzles_kinds)
                  + f"; says can't tell {(A[w] == chr(99) + 'an' + chr(39) + 't tell').mean():.2f}, nothing readable {(A[w] == 'none').mean():.2f}; falsely certain {np.isin(A[w][key == puzzles_kinds[2]], ('yes', 'no')).mean():.2f}")
        for w, n in (("twice", "C1 explained beats the story twice"), ("old", "C2 with what is fixed beats without")):
            res[f"{n}, {T[0]['model'].split('/')[-1]}"] = paired(A["fixed"] == key, A[w] == key)
    alive = True
    print()
    for i, k in enumerate(sorted(res, key=lambda k: res[k][2])):
        a, b, q = res[k]
        alive = alive and q < .05 / (len(res) - i)
        print(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if alive else 'fails'}")


def why(out):
    """Is the answer to the follow-up written in one of the chains of "What is really fixed"? And where nothing is settled, does the listener take the pictured row for a fact?"""
    T, n, sure = {(r["i"], r["way"]): said(r["reply"]) for r in load(out)}, {}, {}
    chains = lambda text: [re.findall("[a-z]+", c) for c in re.findall(r"[a-z]+(?:\s+<\s+[a-z]+)+", text)]
    for j in sets(out.split(".")[-2]):
        rows = chains(j["asks"]["fixed"])
        fixed = chains(next(q for q in j["asks"]["fixed"].split("\n\n") if q.startswith("What is really fixed")))
        written = any({j["a"], j["b"]} <= set(c) for c in fixed)
        shown = {"yes" if r.index(j["a"]) < r.index(j["b"]) else "no" for r in rows if len(r) == 7}
        for w in WAYS[1:]:
            a = T[j["i"], w]
            if j["key"] != puzzles_kinds[2]:
                n.setdefault((written, w), []).append(a == j["key"])
            elif a in ("yes", "no") and len(shown) == 1:
                sure.setdefault(w, []).append(a in shown)
    for (c, w), v in sorted(n.items()):
        print(f"answer {'written in a chain' if c else 'needs two chains  '}, {w:6s} {sum(v)} right of {len(v)}")
    for w, v in sure.items():
        print(f"not settled but {w} is sure, one direction pictured: {sum(v)} of {len(v)} say what the picture shows")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
