"""Exploratory: is there a place at the end of the prompt, the same for every question? Read it, move it, ask questions that were not used."""
import random, sys, time
import numpy as np
from scenes import *
from lm import LM, add
M, per, test = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = list(map(int, sys.argv[4].split(","))); start = time.time()
m = LM(M); W = words(m.tok); P = list(PLACES); K = len(P)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
scores = lambda lp, k: np.stack([np.logaddexp.reduce(lp[:, t], axis=1) for t in W[k]], 1)
FITQ = ["see", "do"]; rng = random.Random(2)
def make(n, qs, r):
    out = []
    for i in range(n):
        for k in qs:
            a = P[i % K]; b = r.choice([p for p in P if p != a]); s = scene(r, a, b); s["k"] = k; s["p"] = m.chat(s["text"], question(k, s["who"])); out.append(s)
    return out
E = 5
def states(S):
    lp, k = m.run([s["p"] for s in S], keep=L); return lp, {l: np.stack([h[-E:] for h in k[l]]) for l in L}
F = make(per * K, FITQ, rng); lp, H = states(F); y = np.array([P.index(s["at"]) for s in F]); w = np.array([P.index(s["was"]) for s in F]); q = np.array([FITQ.index(s["k"]) for s in F])
say("end tokens", [m.tok.decode(i) for i in F[0]["p"]["ids"][-E:]], "fit", len(F))
Mn = {l: np.stack([np.mean([H[l][(y == c) & (q == j)].mean(0) for j in range(len(FITQ))], 0) for c in range(K)]) for l in L}   # [K, E, d]
Wn = {l: np.stack([H[l][w == c].mean(0) for c in range(K)]) for l in L}
T = make(test, ["hear", "smell", "work", "place", "see"], random.Random(3)); lp0, HT = states(T); ty = np.array([P.index(s["at"]) for s in T]); tw = np.array([P.index(s["was"]) for s in T]); tk = np.array([s["k"] for s in T])
def shrunk(l):  # nearest mean after whitening within classes, last token
    X, D = H[l][:, -1], None; R = X - np.stack([X[(y == c) & (q == j)].mean(0) for c, j in zip(y, q)])
    U, s, V = np.linalg.svd(R, full_matrices=False); var = (s ** 2) / len(X); lam = var.mean() * 1.0
    return lambda Z: Z - (Z @ V.T * (var / (var + lam))) @ V
for l in L:
    f = shrunk(l); C = f(Mn[l][:, -1] - Mn[l][:, -1].mean(0)); mu_t = {k: HT[l][tk == k][:, -1].mean(0) for k in set(tk)}
    Z = np.stack([HT[l][i, -1] - mu_t[tk[i]] for i in range(len(T))]); s = Z @ C.T - .5 * (C * (Mn[l][:, -1] - Mn[l][:, -1].mean(0))).sum(1)
    say("layer", l, "read on other questions, right of nine:", {k: round(float((s.argmax(1) == ty)[tk == k].mean()), 2) for k in ("hear", "smell", "work", "place", "see")}, "right of the two:", round(float((s[np.arange(len(T)), ty] > s[np.arange(len(T)), tw]).mean()), 2))
third = np.array([rng.choice([c for c in range(K) if c not in (a, b)]) for a, b in zip(ty, tw)])
pos = [list(range(len(s["p"]["ids"]) - E, len(s["p"]["ids"]))) for s in T]; i = np.arange(len(T)); g = np.random.default_rng(0)
def report(name, edit, to):
    lp = lp0 if edit is None else m.run([s["p"] for s in T], edit)[0]
    hit, mv = {}, {}
    for k in ("hear", "smell", "work", "place", "see"):
        u = tk == k; z = scores(lp[u], k); hit[k] = round(float((z.argmax(1) == to[u]).mean()), 2); mv[k] = round(float((z[np.arange(u.sum()), to[u]] > z[np.arange(u.sum()), ty[u]]).mean()), 2)
    say(f"  {name:30s} picks the new place of nine {hit}  new over true {mv}")
report("no edit, other place", None, tw); report("no edit, third place", None, third)
for l in L[::2]:
    for nm, to in (("other", tw), ("third", third)):
        d = [Mn[l][t] - Mn[l][a] for t, a in zip(to, ty)]
        report(f"layer {l} move to {nm}", {l: add(d, pos)}, to)
    r = [(lambda v, x: v / np.linalg.norm(v, axis=1, keepdims=True) * np.linalg.norm(x, axis=1, keepdims=True))(g.normal(size=x.shape), x) for x in d]
    report(f"layer {l} random, same size", {l: add(r, pos)}, third)
