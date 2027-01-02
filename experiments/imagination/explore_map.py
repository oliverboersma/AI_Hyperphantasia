"""Exploratory: behaviour, then where the scene sits. Whole states are swapped in from the twin (same words, other scene)."""
import random, sys, time
import numpy as np
from scenes import *
from lm import LM, put
M, n, start = sys.argv[1], int(sys.argv[2]), time.time()
m = LM(M); W = words(m.tok); P = list(PLACES)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
def scores(lp, k): return np.stack([np.logaddexp.reduce(lp[:, t], axis=1) for t in W[k]], 1)      # [B, places]
rng = random.Random(1); S = [scene(rng) for _ in range(n)]
plain = [f"{s['who']} is {PLACES[s['at']]}. {s['other']} is {PLACES[s['was']]}." for s in S]
for name, T in (("plain", plain), ("travel", [s["text"] for s in S])):
    R = {}
    for k in ASK:
        lp, _ = m.run([m.chat(t, question(k, s["who"])) for t, s in zip(T, S)]); z = scores(lp, k); i = np.arange(n)
        a, b = np.array([P.index(s["at"]) for s in S]), np.array([P.index(s["was"]) for s in S])
        R[k] = (round(float((z[i, a] > z[i, b]).mean()), 2), round(float((z.argmax(1) == a).mean()), 2), round(float(np.exp(np.logaddexp.reduce(z, axis=1)).mean()), 2))
        if name == "travel": print("   ", k, [(s["at"], m.tok.decode(int(v.argmax()))) for s, v in zip(S[:9], lp)])
    say(name, "right of two, right of nine, mass on the lists", R)
L = list(range(0, len(m.layers), 4)) + [len(m.layers) - 1]
for k in ("see", "do"):
    A = [m.chat(s["text"], question(k, s["who"])) for s in S[:16]]; B = [m.chat(s["twin"], question(k, s["who"])) for s in S[:16]]
    assert all(len(x["ids"]) == len(y["ids"]) for x, y in zip(A, B))
    la, _ = m.run(A); lb, kb = m.run(B, keep=L); i = np.arange(16)
    a, b = np.array([P.index(s["at"]) for s in S[:16]]), np.array([P.index(s["was"]) for s in S[:16]])
    gap = lambda lp: (lambda z: z[i, b] - z[i, a])(scores(lp, k))
    full = (gap(lb) - gap(la)).mean()
    sites = {"places": lambda x, s: x["at"](PLACES[s["at"]] + ".") + x["at"](PLACES[s["was"]] + "."), "travel sentence": lambda x, s: x["at"](f"Then {s['who']} travels to the place where {s['other']} is."),
             "its full stop": lambda x, s: x["at"](f"Then {s['who']} travels to the place where {s['other']} is.")[-1:], "blank+question": lambda x, s: list(range(x["story"][-1] + 1, x["question"][-1] + 1)), "end": lambda x, s: x["end"]}
    for name, f in sites.items():
        w = [f(x, s) for x, s in zip(A, S)]
        say(k, f"{name:16s}", {l: (round(float((gap(lp := m.run(A, {l: put([kb[l][j][w[j]] for j in range(16)], w)})[0]) - gap(la)).mean() / full), 2), round(float((gap(lp) > 0).mean()), 2)) for l in L})
