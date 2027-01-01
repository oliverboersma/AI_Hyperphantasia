"""Exploratory: the strongest reading of the place from the words alone (throwaway seed 100)."""
import sys, glob, json
import numpy as np, torch
from safetensors import safe_open
from transformers import AutoTokenizer
from hints import *
import stage2 as S2
M = sys.argv[1]; d = glob.glob(f"/root/.cache/huggingface/hub/models--{M.replace('/','--')}/snapshots/*/")[0]; tok = AutoTokenizer.from_pretrained(M)
E = None
for f in glob.glob(d + "*.safetensors"):
    with safe_open(f, "pt") as h:
        if "model.embed_tokens.weight" in h.keys(): E = h.get_tensor("model.embed_tokens.weight").float().numpy()
rng = np.random.default_rng(100); A, B = split(100); F, R = S2.stories(rng, 270, A), S2.stories(rng, 180, B)
class T: pass
lm = T(); lm.tok = tok; a, b = S2.counts(F, lm), S2.counts(R, lm); y, yz = (np.array([s["at"] for s in X]).reshape(-1) for X in (F, R))
freq = np.zeros(len(E));  # how common a word is in the fitting stories: common words count less
for r in a: freq[list(set(r))] += 1
n = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True); K = S2.K; res = {}
mu = E[sorted({t for r in a for t in r})].mean(0)
for nm, w in (("plain", lambda t: 1.), ("rare words first", lambda t: 1 / (1 + freq[t]))):
    f = lambda ids: np.stack([np.average(E[r], axis=0, weights=[w(t) for t in r]) for r in ids]); X, Z = f(a), f(b)
    res[nm + ", nearest mean"] = S2.reader(X, y, Z); C = np.stack([X[y == c].mean(0) for c in range(K)]); res[nm + ", cosine"] = (n(Z - X.mean(0)) @ n(C - X.mean(0)).T).argmax(1)
    for lam in (1e-2, 1, 100):
        Xc, Zc = X - X.mean(0), Z - X.mean(0); G = Xc @ Xc.T; G0 = np.trace(G) / len(G); Y = np.eye(K)[y] - 1 / K; res[nm + f", ridge {lam}"] = (Zc @ Xc.T @ np.linalg.solve(G + lam * G0 * np.eye(len(G)), Y)).argmax(1)
    name = np.stack([E[tok(" " + p, add_special_tokens=False).input_ids[0]] for p in PLACES]); res[nm + ", likeness to the place's name"] = (n(Z - mu) @ n(name - name.mean(0)).T).argmax(1)
name = np.stack([E[tok(" " + p, add_special_tokens=False).input_ids[0]] for p in PLACES]); S = n(E - mu) @ n(name - mu).T
res["closest single word to the place's name"] = np.array([S[r].max(0).argmax() for r in b]); S_ = S - S.mean(1, keepdims=True); res["same, centred"] = np.array([S_[r].max(0).argmax() for r in b]); res["sum of likeness, centred"] = np.array([S_[r].sum(0).argmax() for r in b])
for k, v in res.items(): print(f"{k:50s} {(v == yz).mean():.3f}")
