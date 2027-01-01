"""Exploratory: overwrite the place part of one person's words, at several layers; 22 questions per story."""
import sys, time
import numpy as np, torch
from hints import *
from scenes import words
from lm import LM
M, nfit, ntest = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); lo, hi = map(int, sys.argv[4].split("-")); start = time.time(); m = LM(M); K = len(PLACES); W = words(m.tok)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
first = lambda w: sorted({m.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())}); W2 = {k: [first(w) for w in v[1]] for k, v in TWO.items()}
fitp, testp = split(0); rng = np.random.default_rng(1); L = list(range(lo, hi + 1))
def make(n, pool):
    o = []
    for i in range(n):
        a = i % K; b = int((a + rng.integers(1, K)) % K); t, x, y, A, B = story(rng, pool, PLACES[a], PLACES[b]); c = int(rng.choice([c for c in range(K) if c not in (a, b)])); o.append(dict(text=t, who=(x, y), at=(a, b), part=(A, B), to=c))
    return o
def where(s, sp, j): a = s["text"].index(s["part"][j]); return [i for i, (x, y) in enumerate(sp) if y > a and x < a + len(s["part"][j]) and y > x]
F, T = make(nfit, fitp), make(ntest, testp)
H, sp = m.story([s["text"] for s in F], L, lambda h, i, sp: np.stack([h[where(F[i], sp, j)].mean(0) for j in (0, 1)])); y = np.array([s["at"] for s in F]).reshape(-1)
X = {l: np.concatenate(H[l]) for l in L}; C = {l: np.stack([X[l][y == c].mean(0) for c in range(K)]) for l in L}; say("fit")
_, st = m.story([s["text"] for s in T], [L[0]], lambda h, i, sp: 0); wt = [where(s, a, 0) for s, a in zip(T, st)]
Qs = [(k, j) for k in TWO for j in (0, 1)] + [(k, 0) for k in OPEN]; questions = [[question(k, s["who"][j]) for k, j in Qs] for s in T]
def score(lp, b, n): k = Qs[n][0]; return int(np.argmax([np.logaddexp.reduce(lp[t]) for t in (W2.get(k) or W[k])]))
def over(l, g, kind, only=None):
    mu = torch.tensor(C[l].mean(0), dtype=torch.float32); G = torch.tensor(C[l], dtype=torch.float32) - mu; Q = torch.linalg.svd(G, full_matrices=False)[2][:K - 1]; gen = torch.Generator().manual_seed(l)
    U = torch.randn(len(T), len(mu), generator=gen); U = U / U.norm(dim=1, keepdim=True)
    def f(h, rows, shift):
        h = h.clone()
        for j, r in enumerate(rows):
            p = [shift[j] + q for q in wt[r]]; z = h[j, p]; d = g * G[T[r]["to"]] - (z - mu) @ Q.T @ Q
            if kind == "add": d = (g * (G[T[r]["to"]] - G[T[r]["at"][0]])).expand_as(z)
            if kind == "random": d = d.norm(dim=1, keepdim=True) * U[r]
            h[j, p] = z + d
        return h
    return f
pi = list(ASK["see"][1]); tru = lambda k, p: side(k, PLACES[p]) if k in TWO else pi.index(PLACES[p])
base = np.array(m.ask([s["text"] for s in T], questions, score)); say("asked")
say("right", {f"{k}{j}": round(float(np.mean([base[i, n] == tru(k, s["at"][j]) for i, s in enumerate(T) if tru(k, s["at"][j]) is not None])), 2) for n, (k, j) in enumerate(Qs)})
def report(name, edit):
    g = base if edit is None else np.array(m.ask([s["text"] for s in T], questions, score, edit)); a, b, o = {}, [], []
    for i, s in enumerate(T):
        for n, (k, j) in enumerate(Qs):
            old, new = tru(k, s["at"][0]), tru(k, s["to"])
            if k in OPEN: o.append(g[i, n] == new)
            elif None not in (old, new) and old != new:
                if j == 0: a.setdefault(k, []).append(g[i, n] == new)
                else: b.append(g[i, n] == base[i, n])
    say(f"{name:30s} yes/no follows {np.mean(sum(a.values(), [])):.2f} ({sum(map(len, a.values()))}) | other unchanged {np.mean(b):.2f} | open new {np.mean(o):.2f} |", {k: round(float(np.mean(v)), 2) for k, v in a.items()})
report("no edit", None)
for spec in sys.argv[5:]:
    kind, g, a, b, step = spec.split(","); ls = list(range(int(a), int(b) + 1, int(step))); report(spec, {l: over(l, float(g), kind) for l in ls})
