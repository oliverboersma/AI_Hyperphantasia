"""Exploratory, no edits: which questions does the model answer, in both directions, about a place that is only hinted at?"""
import sys, time
import numpy as np
from hints import *
from lm import LM
IN_, OUT_ = IN, OUT
POOL = {
 "indoors": TWO["indoors"], "roof": TWO["roof"], "rain": TWO["rain"], "sky": TWO["sky"], "loud": TWO["loud"], "nature": TWO["nature"],
 "building": ("Is {p} inside a building?", ("yes", "no"), IN, OUT), "outside": ("Is {p} outside in the open air?", ("yes", "no"), OUT, IN), "walls": ("Are there walls around {p}?", ("yes", "no"), IN, OUT),
 "ceiling": ("Does the place where {p} is have a ceiling?", ("yes", "no"), IN, OUT), "wind": ("Can {p} feel the wind?", ("yes", "no"), OUT, IN), "sun": ("Could {p} get a sunburn there?", ("yes", "no"), OUT, IN),
 "lamp": ("Is {p} under electric light or sunlight?", ("electric", "sunlight"), IN, OUT), "softly": ("Are people supposed to speak softly where {p} is?", ("yes", "no"), ["library", "church", "hospital"], ["gym", "airport", "farm", "beach"]),
 "city": ("Is {p} more likely in a city or in the countryside?", ("city", "countryside"), ["library", "hospital", "gym", "airport", "bakery"], ["farm", "forest"]),
 "grass": ("Does grass grow where {p} is?", ("yes", "no"), ["farm", "forest"], IN), "wildlife": ("Could a wild animal walk past {p}?", ("yes", "no"), OUT, IN), "door": ("Did {p} go through a door to get there?", ("yes", "no"), IN, OUT),
 "smooth": ("Is the ground under {p} flat or uneven?", ("flat", "uneven"), IN, OUT), "run": ("Would it be strange to run where {p} is?", ("yes", "no"), ["library", "church", "hospital"], ["beach", "gym", "farm", "forest"]),
 "money": ("Is the place where {p} is a business that sells things?", ("yes", "no"), ["bakery"], ["church", "forest", "library", "beach"]), "stars": ("Could {p} see the stars there on a clear night?", ("yes", "no"), OUT, IN),
}
POOL2 = {
 "holy": ("Is the place where {p} is holy or ordinary?", ("holy", "ordinary"), ["church"], ["gym", "airport", "bakery", "beach", "farm", "hospital", "library"]),
 "clothes": ("Is {p} more likely to wear sports clothes or everyday clothes?", ("sports", "everyday"), ["gym"], ["library", "church", "bakery", "airport"]),
 "mind": ("Is the place where {p} is more for the body or for the mind?", ("body", "mind"), ["gym", "hospital"], ["library", "church"]),
 "moving": ("Are the people around {p} mostly moving or mostly sitting still?", ("moving", "sitting"), ["gym", "airport", "farm"], ["library", "church"]),
 "whisper": ("Is {p} more likely to whisper or to shout there?", ("whisper", "shout"), ["library", "church"], ["gym", "beach", "farm"]),
 "must": ("Do people go where {p} is for pleasure or because they must?", ("pleasure", "must"), ["beach"], ["hospital"]),
 "night": ("Is the place where {p} is open or closed at three in the morning?", ("open", "closed"), ["hospital", "airport"], ["library", "bakery", "church"]),
 "free": ("Is it free or paid to enter the place where {p} is?", ("free", "paid"), ["library", "church", "beach", "forest", "bakery"], ["gym", "airport"]),
 "clean": ("Is the place where {p} is usually clean or dirty?", ("clean", "dirty"), ["hospital", "library", "church", "gym", "airport", "bakery"], ["farm", "forest"]),
 "big": ("Is the place where {p} is usually huge or small?", ("huge", "small"), ["airport", "forest", "beach"], ["bakery"]),
 "young": ("Are the people around {p} mostly healthy or mostly unwell?", ("healthy", "unwell"), ["gym", "beach", "library", "bakery", "airport", "church", "farm"], ["hospital"]),
 "travel": ("Will {p} be far away or nearby tomorrow?", ("far", "nearby"), ["airport"], ["library", "gym", "bakery", "farm", "church", "hospital"]),
 "eat": ("Would it be rude or normal to eat where {p} is?", ("rude", "normal"), ["library", "church"], ["bakery", "beach", "farm", "airport"]),
 "calm": ("Is the mood around {p} calm or busy?", ("calm", "busy"), ["library", "church", "forest", "beach"], ["airport", "gym"]),
 "work": ("Is {p} more likely to relax or to worry there?", ("relax", "worry"), ["beach", "forest", "library"], ["hospital"]),
 "sport": ("Is {p} resting or exercising?", ("resting", "exercising"), ["library", "church", "hospital", "airport"], ["gym"]),
 "serious": ("Is {p} there for health or for something else?", ("health", "something"), ["hospital", "gym"], ["library", "church", "bakery", "airport", "farm"]),
 "silence": ("Is a ringing phone there embarrassing or fine?", ("embarrassing", "fine"), ["library", "church"], ["airport", "beach", "gym", "farm", "bakery"]),
}
if len(sys.argv) > 3: POOL = POOL2
if __name__ == "__main__":
    M, n = sys.argv[1], int(sys.argv[2]); m = LM(M); t0 = time.time(); K = len(PLACES); rng = np.random.default_rng(11); pool = split(0)[0]; S = []
    for i in range(n):
        a = i % K; b = int((a + rng.integers(1, K)) % K); S.append((*story(rng, pool, PLACES[a], PLACES[b])[:3], PLACES[a], PLACES[b]))
    first = lambda w: sorted({m.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())}); W = {k: [first(w) for w in v[1]] for k, v in POOL.items()}; Qs = [(k, j) for k in POOL for j in (0, 1)]
    def score(lp, b, q): x, y = (np.logaddexp.reduce(lp[t]) for t in W[Qs[q][0]]); return [float(x - y), float(np.exp(x) + np.exp(y))]
    G = np.array(m.ask([s[0] for s in S], [[POOL[k][0].format(p=s[1 + j]) + " Answer with one word." for k, j in Qs] for s in S], score)); print(M, f"{time.time()-t0:.0f}s")
    for k, (_, w, A, B) in POOL.items():
        r = {0: [], 1: []}; mass = []
        for q, (kk, j) in enumerate(Qs):
            if kk == k:
                for i, s in enumerate(S):
                    if s[3 + j] in A: r[0].append(G[i, q, 0] > 0); mass.append(G[i, q, 1])
                    if s[3 + j] in B: r[1].append(G[i, q, 0] < 0); mass.append(G[i, q, 1])
        print(f"  {k:9s} {w[0]}: {np.mean(r[0]):.2f} ({len(r[0])})  {w[1]}: {np.mean(r[1]):.2f} ({len(r[1])})  says one of the two: {np.mean(mass):.2f}", "  <- in" if min(np.mean(r[0]), np.mean(r[1])) >= .8 else "", flush=True)
