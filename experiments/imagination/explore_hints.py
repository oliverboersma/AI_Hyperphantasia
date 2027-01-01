"""Exploratory: does a hinted place build up in the story's own words, before any question? Read it, move it for one of the two people, ask about both."""
import random, sys, time
import numpy as np, torch
from hints import *
from scenes import words
from lm import LM, add
M, nfit, ntest = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); L = list(map(int, sys.argv[4].split(","))); start = time.time(); m = LM(M); K = len(PLACES); W = words(m.tok)
say = lambda *a: print(*a, f"{time.time()-start:.0f}s", flush=True)
first = lambda w: sorted({m.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())})
fitp, testp = split(0); rng = np.random.default_rng(1)
def pos(p, sub): a = p["text"].index(sub); return [i for i, (x, y) in enumerate(p["spans"]) if y > a and x < a + len(sub) and y > x]
def make(n, pool, r):
    o = []
    for i in range(n):
        a = i % K; b = (a + r.integers(1, K)) % K; t, x, y, A, B = story(r, pool, PLACES[a], PLACES[b]); o.append(dict(text=t, who=(x, y), at=(a, int(b)), part=(A, B)))
    return o
# ---- read, before any question
def states(S):
    P = [m.chat(s["text"], "Ready?") for s in S]; _, k = m.run(P, keep=L + [0]); w = [[pos(p, s["part"][j]) for j in (0, 1)] for p, s in zip(P, S)]
    mean = {l: np.stack([[h[w[i][j]].mean(0) for j in (0, 1)] for i, h in enumerate(k[l])]) for l in k}; last = {l: np.stack([[h[w[i][j][-1]] for j in (0, 1)] for i, h in enumerate(k[l])]) for l in k}
    return mean, last
F, T = make(nfit, fitp, rng), make(90, testp, rng); mf, lf = states(F); mt, lt = states(T); yf, yt = (np.array([s["at"] for s in X]) for X in (F, T))
emb = m.m.model.embed_tokens.weight.detach()
def bag(S, v=None):
    o = [[m.tok(s["part"][j], add_special_tokens=False).input_ids for j in (0, 1)] for s in S]
    return np.stack([[emb[t].float().mean(0).numpy() for t in r] for r in o])
def read(X, y, Z):  # nearest class mean with shrunk within-class covariance
    X, y, Z = X.reshape(-1, X.shape[-1]).astype(np.float64), y.reshape(-1), Z.reshape(-1, Z.shape[-1]).astype(np.float64); C = np.stack([X[y == c].mean(0) for c in range(K)]); R = X - C[y]; U, s, V = np.linalg.svd(R, full_matrices=False); v = s ** 2 / len(X); lam = v.mean()
    w = lambda D: (D - (D @ V.T * (v / (v + lam))) @ V) / lam; mu = C.mean(0); G = w(C - mu); return ((Z - mu) @ G.T - .5 * ((C - mu) * G).sum(1)).argmax(1)
say("read, held-out hints; mean word embedding", round(float((read(bag(F), yf, bag(T)) == yt.reshape(-1)).mean()), 2))
for l in L: say("  layer", l, "mean over the person's words", round(float((read(mf[l], yf, mt[l]) == yt.reshape(-1)).mean()), 2), "last full stop", round(float((read(lf[l], yf, lt[l]) == yt.reshape(-1)).mean()), 2))
Mm = {l: np.stack([mf[l][yf == c].mean(0) for c in range(K)]) for l in mf}; Ml = {l: np.stack([lf[l][yf == c].mean(0) for c in range(K)]) for l in lf}
# ---- ask
S = make(ntest, testp, rng); J = []
for i, s in enumerate(S):
    c = int(rng.choice([c for c in range(K) if c not in s["at"]]))
    k = list(TWO)[i % len(TWO)]; 
    for j in (0, 1): J.append((s, j, k, c))
    J.append((s, 0, list(OPEN)[i % len(OPEN)], c))
P = [m.chat(s["text"], question(k, s["who"][j])) for s, j, k, c in J]; where = [pos(p, s["part"][0]) for p, (s, *_ ) in zip(P, J)]
def grade(lp):
    o = []
    for v, (s, j, k, c) in zip(lp, J):
        t = [first(w) for w in TWO[k][1]] if k in TWO else W[k]; o.append(int(np.argmax([np.logaddexp.reduce(v[x]) for x in t])))
    return np.array(o)
base = grade(m.run(P)[0]); WP = list(ASK[ "see"][1])
def truth(j, k, s, c=None): p = PLACES[s["at"][j] if c is None else c]; return side(k, p) if k in TWO else WP.index(p)
R = {}
for g, (s, j, k, c) in zip(base, J): R.setdefault(k, []).append(None if truth(j, k, s) is None else g == truth(j, k, s))
say("right", {k: (round(float(np.mean([x for x in v if x is not None])), 2), sum(x is not None for x in v)) for k, v in R.items()})
def report(name, edit):
    g = grade(m.run(P, edit)[0]) if edit else base; a, b, o = [], [], []
    for x, x0, (s, j, k, c) in zip(g, base, J):
        new, old = truth(0, k, s, c), truth(0, k, s)
        if k in OPEN: o.append(x == new)
        elif None not in (new, old) and new != old:
            if j == 0: a.append(x == new)
            else: b.append(x == x0)
    say(f"  {name:38s} edited person, yes/no: follows {np.mean(a):.2f} ({len(a)}); other person: unchanged {np.mean(b):.2f}; edited person, open: new place {np.mean(o):.2f} ({len(o)})")
report("no edit", None); g = np.random.default_rng(5)
for l in L:
    d = [Mm[l][c] - Mm[l][s["at"][0]] for s, j, k, c in J]; report(f"layer {l}, all the person's words", {l: add(d, where)}); report(f"layer {l}, same x2", {l: add([2 * x for x in d], where)})
    dl = [Ml[l][c] - Ml[l][s["at"][0]] for s, j, k, c in J]; report(f"layer {l}, last full stop only x2", {l: add([2 * x for x in dl], [w[-1:] for w in where])})
l = L[len(L) // 2]; d = [Mm[l][c] - Mm[l][s["at"][0]] for s, j, k, c in J]; z = [g.normal(size=x.shape) for x in d]; report(f"layer {l}, random, size of x2", {l: add([2 * a / np.linalg.norm(a) * np.linalg.norm(b) for a, b in zip(z, d)], where)})
