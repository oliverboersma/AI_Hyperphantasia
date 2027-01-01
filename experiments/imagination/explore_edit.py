"""Exploratory: which edit, at which layers? Target = a place the text never mentions. Also: questions whose answer words belong to no place."""
import random, sys, time
import numpy as np, torch
from scenes import *
from lm import LM
M, per, test = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = list(map(int, sys.argv[4].split(","))); E = int(sys.argv[5]); start = time.time()
m = LM(M); W = words(m.tok); P = list(PLACES); K = len(P)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
scores = lambda lp, k: np.stack([np.logaddexp.reduce(lp[:, t], axis=1) for t in W[k]], 1)
FITQ = ["see", "do"]; QS = list(ASK) + list(TWO)
def make(n, qs, r):
    out = []
    for i in range(n):
        for k in qs:
            a = P[i % K]; b = r.choice([p for p in P if p != a]); s = scene(r, a, b); s["k"] = k; s["p"] = m.chat(s["text"], question(k, s["who"])); out.append(s)
    return out
F = make(per * K, FITQ, random.Random(2)); _, H = m.many([s["p"] for s in F], E, {"": None}, lambda lp, r: lp[:, :1], keep=L)
y = np.array([P.index(s["at"]) for s in F]); q = np.array([FITQ.index(s["k"]) for s in F])
say("fit", len(F), [m.tok.decode(i) for i in F[0]["p"]["ids"][-E:]])
Mn = {l: np.stack([np.mean([H[l][(y == c) & (q == j)].mean(0) for j in range(len(FITQ))], 0) for c in range(K)]) for l in L}
T = make(test, QS, random.Random(3)); say("test", len(T))
ty = np.array([P.index(s["at"]) for s in T]); tk = np.array([s["k"] for s in T]); r = random.Random(4)
to = np.array([P.index(r.choice([p for p in P if p not in (s["at"], s["was"])])) for s in T])
def score(lp, rows):
    o = np.full((len(rows), K), -np.inf)
    for j, i in enumerate(rows):
        for c, t in enumerate(W[tk[i]]): o[j, c] = np.logaddexp.reduce(lp[j, t])
    return o
def show(name, z):
    o = {}
    for k in QS:
        u = np.where(tk == k)[0]; pick = z[u].argmax(1)
        if k in ASK: o[k] = round(float((pick == to[u]).mean()), 2)
        else:
            w = [(p, side(k, P[to[i]])) for p, i in zip(pick, u) if None not in (side(k, P[ty[i]]), side(k, P[to[i]])) and side(k, P[ty[i]]) != side(k, P[to[i]])]
            o[k] = (round(float(np.mean([a == b for a, b in w])), 2), len(w))
    say(f"  {name:28s}", o)
T_ = lambda x: torch.as_tensor(x, dtype=torch.float32)
def addv(l, s=1.): return lambda h, rows: h + s * T_(Mn[l][to[rows]] - Mn[l][ty[rows]])
def putv(l, s=1.):
    """Inside the space the nine means span (per token): take out what is there, write the target's mean."""
    C = Mn[l] - Mn[l].mean(0); Q = [T_(np.linalg.svd(C[:, e], full_matrices=False)[2][:K - 1]) for e in range(E)]; mu = T_(Mn[l].mean(0)); G = T_(C)
    def f(h, rows):
        h = h.clone()
        for e in range(E): d = h[:, e] - mu[e]; h[:, e] += s * G[to[rows]][:, e] - d @ Q[e].T @ Q[e]
        return h
    return f
g = np.random.default_rng(0)
def rnd(l):
    d = Mn[l][to] - Mn[l][ty]; v = g.normal(size=d.shape); return lambda h, rows: h + T_((v / np.linalg.norm(v, axis=-1, keepdims=True) * np.linalg.norm(d, axis=-1, keepdims=True))[rows])
J = {"no edit": None}
for l in L: J[f"add {l}"] = {l: addv(l)}; J[f"replace {l}"] = {l: putv(l)}
J["replace at all"] = {l: putv(l) for l in L}; J["random at all"] = {l: rnd(l) for l in L}
for l in L[-3:]: J[f"add x1.5 {l}"] = {l: addv(l, 1.5)}
Z, _ = m.many([s["p"] for s in T], E, J, score)
z = Z["no edit"]; right = {}
for k in QS:
    v = [(a, ty[i] if k in ASK else side(k, P[ty[i]])) for i, a in enumerate(z.argmax(1)) if tk[i] == k]; right[k] = round(float(np.mean([a == b for a, b in v if b is not None])), 2)
full, _ = m.run([s["p"] for s in T[:16]]); say("  cached equals plain", float(np.abs(score(full, range(16))[:, :2] - z[:16, :2]).max()))
say("  right, no edit", right)
for n_, z in Z.items(): show(n_, z)
