"""Exploratory: the place is settled before the question is known. Which questions does the model get right about a stated place? Then: whole states from the twin story,
put in at the "picture it" words, at the story, or at the end: where does the place sit, for open questions and for questions whose answer words belong to no place?"""
import random, sys, time
import numpy as np, torch
from scenes import PLACES, scene, NAMES
from lm import LM, put
M, n = sys.argv[1], int(sys.argv[2]); start = time.time(); m = LM(M); P = list(PLACES)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
OUT = "beach farm forest".split(); IN = [p for p in P if p not in OUT]
Q = {  # question, answers, places for the first, places for the second
 "indoors": ("Is that place indoors or outdoors?", ("indoors", "outdoors"), IN, OUT),
 "roof": ("Does that place have a roof?", ("yes", "no"), IN, "beach forest".split()),
 "rain": ("Do people get wet there when it rains?", ("yes", "no"), OUT, IN),
 "sunbathe": ("Could the sun shine directly on your face there?", ("yes", "no"), OUT, [p for p in IN if p != "airport"]),
 "loud": ("Is that place usually quiet or loud?", ("quiet", "loud"), "library church forest".split(), "gym airport".split()),
 "whisper": ("Do people usually keep their voices low there?", ("yes", "no"), "library church hospital".split(), "gym airport beach farm".split()),
 "animals": ("Do wild animals live there?", ("yes", "no"), "forest".split(), "library hospital church bakery gym airport".split()),
 "nature": ("Is that place natural or built by people?", ("natural", "built"), "beach forest".split(), IN),
 "floor": ("Is the ground there soft or hard?", ("soft", "hard"), OUT, IN),
 "food": ("Do people usually buy food there?", ("yes", "no"), "bakery airport".split(), "library church gym forest".split()),
 "sick": ("Do many people there feel ill?", ("yes", "no"), ["hospital"], "library church gym forest beach bakery farm".split()),
 "shoes": ("Do most people there take off their shoes?", ("yes", "no"), ["beach"], "library church farm forest bakery airport hospital".split()),
 "sweat": ("Do most people there sweat?", ("yes", "no"), ["gym"], "library church hospital bakery airport".split()),
 "ticket": ("Do most people there need a ticket?", ("yes", "no"), ["airport"], "library church hospital bakery forest farm beach".split()),
}
first = lambda w: sorted({m.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())})
TAIL = " Answer with one word."
def prompt(form, story, who, q):
    if form == "one": return m.chat(f"{story} Picture the place where {who} is now.", q + TAIL)
    t = m.tok.apply_chat_template([dict(role="user", content=f"{story} Picture the place where {who} is now. I will ask about that place."), dict(role="assistant", content="Okay, I am picturing it."),
                                   dict(role="user", content=q + TAIL)], tokenize=False, add_generation_prompt=True)
    e = m.tok(t, add_special_tokens=False, return_offsets_mapping=True); return dict(ids=e.input_ids, text=t, off=e.offset_mapping)
def two(lp, k): a, b = (np.logaddexp.reduce(lp[:, first(w)], 1) for w in Q[k][1]); return a - b
for form in ("one", "talk"):
    good = {}
    for k, (q, _, A, B) in Q.items():
        S = [("Anna is " + PLACES[p] + ".", "Anna") for p in A + B]; d = two(m.run([prompt(form, s, w, q) for s, w in S])[0], k)
        good[k] = [round(float((d[:len(A)] > 0).mean()), 2), round(float((d[len(A):] < 0).mean()), 2)]
    say(form, "right when the place is stated (first answer, second answer)", good)
use = [k for k in Q if min(good[k]) >= .75]; say("use", use)
# --- where does it sit?
rng = random.Random(5); i = 0; J = []
while len(J) < n:
    k = use[len(J) % len(use)]; a, b = rng.choice(Q[k][2]), rng.choice(Q[k][3])
    if rng.random() < .5: a, b = b, a
    s = scene(rng, a, b); J.append((k, a in Q[k][2], s))
off = lambda p: p["off"] if "off" in p else p["spans"]
def span(p, sub, last=False):
    a = (p["text"].rindex if last else p["text"].index)(sub); return [i for i, (x, y) in enumerate(off(p)) if y > a and x < a + len(sub) and y > x]
for form in ("talk", "one"):
    A = [prompt(form, s["text"], s["who"], Q[k][0]) for k, _, s in J]; B = [prompt(form, s["twin"], s["who"], Q[k][0]) for k, _, s in J]
    assert all(len(x["ids"]) == len(y["ids"]) for x, y in zip(A, B)); LS = list(range(0, 36, 4)) + [35]
    la, _ = m.run(A); lb, kb = m.run(B, keep=LS); sign = np.array([1 if t else -1 for _, t, _ in J])
    d = lambda lp: np.array([two(lp[i:i + 1], J[i][0])[0] for i in range(n)]) * sign
    say(form, "scene inferred: right", round(float((d(la) > 0).mean()), 2), "twin right", round(float((d(lb) < 0).mean()), 2)); ok = (d(la) > 0) & (d(lb) < 0); say("  both right", int(ok.sum()), "of", n)
    sites = {"story": lambda p, s: span(p, s), }
    pic = lambda p, s: span(p, f"Picture the place where {s['who']} is now." + (" I will ask about that place." if form == "talk" else ""))
    def after(p, s, k): x = pic(p, s)[-1] + 1; return list(range(x, span(p, Q[k][0])[0]))
    sites = {"two places": lambda p, k, s: span(p, PLACES[s["at"]] + ".") + span(p, PLACES[s["was"]] + "."), "story, all": lambda p, k, s: list(range(0, pic(p, s)[0])), "picture it": lambda p, k, s: pic(p, s), "up to the question": lambda p, k, s: after(p, s, k),
             "picture it + up to the question": lambda p, k, s: pic(p, s) + after(p, s, k), "question": lambda p, k, s: span(p, Q[k][0] + TAIL), "end": lambda p, k, s: list(range(span(p, Q[k][0] + TAIL)[-1] + 1, len(p["ids"])))}
    for name, f in sites.items():
        w = [f(p, k, s) for p, (k, _, s) in zip(A, J)]; o = {}
        for l in LS:
            x = d(m.run(A, {l: put([kb[l][i][w[i]] for i in range(n)], w)})[0]); o[l] = (round(float(((d(la) - x)[ok]).mean() / (d(la) - d(lb))[ok].mean()), 2), round(float((x < 0)[ok].mean()), 2))
        say(f"  {name:32s}", o)
