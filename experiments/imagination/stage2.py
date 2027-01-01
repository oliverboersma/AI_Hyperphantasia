"""Stage 2 of RESULTS.md: read the place that a story only hints at, out of a language model, before any question; write in another place; ask.

    python stage2.py run MODEL SEED...     python stage2.py score MODEL SEED...

READ  Two people, each somewhere else. The mean state over the words about one person, at layer READ, is given to a nearest-mean reader (shrunk covariance).
      It is fitted on other stories with other hints. Baselines, same stories: the best of 17 ways to guess the place from the words alone (counts, word embeddings, likeness of the words
      to the places' names), chosen after the fact in their favour, and the model's first layer.
EDIT  While the model reads the story, in the words about the first person only: take out the part that lies in the span of the nine mean states, and write in the
      mean of another place (times GAIN), at each of LAYERS. Then the story is over and the edit with it. Questions are asked afterwards. None was used to build it.
      Controls change the same words at the same layers by the same length: a random direction, and the same recipe with the places shuffled among the fitting stories.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hints import NAMES, OPEN, PLACES, TWO, question, side, split, story  # noqa: F401
from scenes import words

HERE, K = Path(__file__).resolve().parent, len(PLACES)
READ, LAYERS, GAIN = 14, range(8, 21), 3.0
ASKED = [(k, j) for k in TWO for j in (0, 1)] + [(k, 0) for k in ("work", "do", "place")]                   # question, and which of the two people


def stories(rng, n, pool):
    out = []
    for i in range(n):
        a = i % K
        b = int((a + rng.integers(1, K)) % K)
        t, x, y, A, B = story(rng, pool, PLACES[a], PLACES[b])
        out.append(dict(text=t, who=(x, y), at=(a, b), part=(A, B), to=int(rng.choice([c for c in range(K) if c not in (a, b)]))))
    return out


def where(s, spans, j):
    a = s["text"].index(s["part"][j])
    return [i for i, (x, y) in enumerate(spans) if y > a and x < a + len(s["part"][j]) and y > x]


def means(lm, S, layers):
    """{layer: [stories * 2, d]}: the mean state over the words about each person; and their places."""
    H, _ = lm.story([s["text"] for s in S], layers, lambda h, i, sp: np.stack([h[where(S[i], sp, j)].mean(0) for j in (0, 1)]))
    return {l: np.concatenate(v) for l, v in H.items()}, np.array([s["at"] for s in S]).reshape(-1)


def reader(X, y, Z):
    X, Z = X.astype(np.float64), Z.astype(np.float64)
    C = np.stack([X[y == c].mean(0) for c in range(K)])
    _, s, V = np.linalg.svd(X - C[y], full_matrices=False)
    v = s ** 2 / len(X)
    lam, mu = v.mean() + 1e-12, C.mean(0)
    G = ((C - mu) - ((C - mu) @ V.T * (v / (v + lam))) @ V) / lam
    return ((Z - mu) @ G.T - .5 * ((C - mu) * G).sum(1)).argmax(1)


def from_words(lm, F, R, y):
    """{name: predictions}: every way that was found to guess the place from the words alone, without the model. Names of people are left out."""
    E = lm.m.model.embed_tokens.weight.detach()
    ids = lambda S: [lm.tok(" " + s["part"][j].replace(s["who"][j], "").strip(), add_special_tokens=False).input_ids for s in S for j in (0, 1)]
    a, b = ids(F), ids(R)
    used = sorted({t for r in a + b for t in r})
    at = {t: i for i, t in enumerate(used)}
    V = E[used].float().numpy()
    freq = np.zeros(len(used))
    for r in a:
        freq[list({at[t] for t in r})] += 1
    n = lambda X: X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-9)
    mu, out = V[freq > 0].mean(0), {}
    bag = lambda ids: np.stack([np.bincount([at[t] for t in r], minlength=len(used)) for r in ids]).astype(float)
    out["word counts"] = reader(bag(a), y, bag(b))
    name = np.stack([E[lm.tok(" " + p, add_special_tokens=False).input_ids[0]].float().numpy() for p in PLACES])
    for kind, w in (("words", np.ones(len(used))), ("rare words", 1 / (1 + freq))):
        mean = lambda ids: np.stack([np.average(V[[at[t] for t in r]], axis=0, weights=w[[at[t] for t in r]]) for r in ids])
        X, Z = mean(a), mean(b)
        C, m = np.stack([X[y == c].mean(0) for c in range(K)]), X.mean(0)
        out[f"{kind}: nearest mean"] = reader(X, y, Z)
        out[f"{kind}: cosine"] = (n(Z - m) @ n(C - m).T).argmax(1)
        G = (X - m) @ (X - m).T
        for lam in (1e-2, 1, 100):
            out[f"{kind}: ridge {lam}"] = ((Z - m) @ (X - m).T @ np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), np.eye(K)[y] - 1 / K)).argmax(1)
        out[f"{kind}: likeness to the places' names"] = (n(Z - mu) @ n(name - name.mean(0)).T).argmax(1)
    S = n(V - mu) @ n(name - mu).T
    D = S - S.mean(1, keepdims=True)
    row = [[at[t] for t in r] for r in b]
    out["closest word to a place's name"] = np.array([S[r].max(0).argmax() for r in row])
    out["closest word, centred"] = np.array([D[r].max(0).argmax() for r in row])
    out["all words to the places' names"] = np.array([D[r].sum(0).argmax() for r in row])
    return out


def writer(C, to, at, tok, l, gain, kind="edit", length=None, draw=0):
    """The edit at one layer. C: the nine mean states. tok[r]: the token positions in story r. length: the edit whose change sets the length of a control."""
    T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32)
    mu, G = T(C.mean(0)), T(C - C.mean(0))
    Q = torch.linalg.svd(G, full_matrices=False)[2][:K - 1]
    U = torch.randn(len(to), len(mu), generator=torch.Generator().manual_seed(1000 * draw + l))
    U = U / U.norm(dim=1, keepdim=True)
    change = lambda z, r: gain * G[to[r]] - (z - mu) @ Q.T @ Q

    def f(h, rows, shift):
        h = h.clone()
        for j, r in enumerate(rows):
            p = [shift[j] + q for q in tok[r]]
            z = h[j, p]
            d = change(z, r)
            if kind == "random":
                d = d.norm(dim=1, keepdim=True) * U[r]
            if length is not None:
                d = d / d.norm(dim=1, keepdim=True).clamp(min=1e-6) * length(z, r).norm(dim=1, keepdim=True)
            h[j, p] = z + d
        return h
    f.change = change
    return f


def score_fn(lm):
    first = lambda w: sorted({lm.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())})
    W = {**words(lm.tok), **{k: [first(w) for w in v[1]] for k, v in TWO.items()}}
    return lambda lp, b, n: int(np.argmax([np.logaddexp.reduce(lp[t]) for t in W[ASKED[n][0]]]))


def truth(k, place):
    return side(k, PLACES[place]) if k in TWO else list(OPEN[k][1]).index(PLACES[place])


def tally(S, base, got):
    """Per story, for one condition: [hits, tries] of each measure. Only questions answered right without an edit are counted."""
    names = ("follows", "open", "same", "other")
    out = {k: np.zeros((len(S), 2)) for k in names}
    per = {k: [0, 0] for k in [q for q, j in ASKED if j == 0]}
    for i, s in enumerate(S):
        for n, (k, j) in enumerate(ASKED):
            old = truth(k, s["at"][j])
            if old is None or base[i][n] != old:
                continue
            if j == 1:
                out["other"][i] += (got[i][n] == old, 1)                                                     # the other person's answers should stay
                continue
            new = truth(k, s["to"])
            if new is None:
                continue
            if new == old:
                out["same"][i] += (got[i][n] == old, 1)                                                      # the edited scene gives the same answer
            else:
                out["open" if k in OPEN else "follows"][i] += (got[i][n] == new, 1)
                per[k][0] += got[i][n] == new
                per[k][1] += 1
    return {k: v.tolist() for k, v in out.items()}, per


def examine(lm, seed, nfit=270, nread=180, nedit=45, draws=2, say=print, layers=LAYERS, gain=GAIN, read=READ, conditions=None):
    t0, rng, (fitp, testp) = time.time(), np.random.default_rng(seed), split(seed)
    F, R, S = stories(rng, nfit, fitp), stories(rng, nread, testp), stories(rng, nedit, testp)
    need = sorted({*layers, read, 0})
    X, y = means(lm, F, need)
    out = dict(seed=seed, n=dict(fit=2 * nfit, read=2 * nread, edit=nedit))
    if nread:
        Z, yz = means(lm, R, [read, 0])
        hit = {"model": reader(X[read], y, Z[read]) == yz, "shuffled labels": reader(X[read], rng.permutation(y), Z[read]) == yz, "first layer": reader(X[0], y, Z[0]) == yz}
        hit.update({k: v == yz for k, v in from_words(lm, F, R, y).items()})
        out["read"] = {k: v.astype(int).tolist() for k, v in hit.items()}
        say("  read:", {k: round(float(v.mean()), 3) for k, v in hit.items()}, f"{time.time() - t0:.0f}s")
    C = {l: np.stack([X[l][y == c].mean(0) for c in range(K)]) for l in layers}
    text, to, at = [s["text"] for s in S], [s["to"] for s in S], [s["at"][0] for s in S]
    tok = [where(s, sp, 0) for s, sp in zip(S, lm.story(text, [0], lambda h, i, sp: 0)[1])]
    Q, sc = [[question(k, s["who"][j]) for k, j in ASKED] for s in S], score_fn(lm)
    real = {l: writer(C[l], to, at, tok, l, gain) for l in layers}
    J = {"edit": real}
    for d in range(draws):
        J[f"random {d}"] = {l: writer(C[l], to, at, tok, l, gain, "random", draw=seed * 10 + d) for l in layers}
        p = np.random.default_rng(seed * 10 + d).permutation(y)
        J[f"shuffled {d}"] = {l: writer(np.stack([X[l][p == c].mean(0) for c in range(K)]), to, at, tok, l, gain, length=real[l].change) for l in layers}
    base = lm.ask(text, Q, sc)
    right = [g == truth(k, s["at"][j]) for s, r in zip(S, base) for (k, j), g in zip(ASKED, r) if k in TWO and truth(k, s["at"][j]) is not None]
    out["right"] = float(np.mean(right))
    say(f"  two-answer questions right without an edit: {out['right']:.3f} {time.time() - t0:.0f}s")
    out["edit"], out["answers"], out["stories"] = {}, {"none": base}, S
    for name, e in J.items():
        if conditions and name not in conditions:
            continue
        got = lm.ask(text, Q, sc, e)
        out["answers"][name] = got
        out["edit"][name], per = tally(S, base, got)
        say(f"  {name:11s}", {k: f"{np.sum(v, 0)[0] / max(np.sum(v, 0)[1], 1):.2f} ({int(np.sum(v, 0)[1])})" for k, v in out["edit"][name].items()}, {k: f"{a}/{b}" for k, (a, b) in per.items() if b}, f"{time.time() - t0:.0f}s")
    return out


def file(model, seed):
    return HERE / f"results/stage2_{model.split('/')[-1]}_{seed}.json"


def run(model, *seeds):
    from lm import LM
    lm = None
    for s in map(int, seeds):
        if not file(model, s).exists():
            lm = lm or LM(model)
            print(model, "seed", s, flush=True)
            file(model, s).write_text(json.dumps(examine(lm, s, say=lambda *a: print(*a, flush=True))))


def interval(pairs, rng, n=4000):
    """Mean and 95% interval of f(stories) for a list of [stories, 2] arrays of [hits, tries]: stories are drawn again, with replacement. One array: a rate. Two: a difference."""
    A = [np.asarray(p) for p in pairs]
    rate = lambda a: a[..., 0].sum(-1) / np.maximum(a[..., 1].sum(-1), 1)
    i = rng.integers(0, len(A[0]), (n, len(A[0])))
    d, b = rate(A[0]) - (rate(A[1]) if len(A) > 1 else 0), rate(A[0][i]) - (rate(A[1][i]) if len(A) > 1 else 0)
    return float(d), float(np.quantile(b, .025)), float(np.quantile(b, .975))


def score(model, *seeds):
    """The committed marks of RESULTS.md, stage 2."""
    R, rng, ok = [json.loads(file(model, s).read_text()) for s in seeds], np.random.default_rng(0), []

    def check(name, values, mark, low=None, floor=None):
        good = all(v >= mark for v in values) and (low is None or low[1] > floor)
        ok.append(good)
        print(f"  {'PASS' if good else 'FAIL'}  {name}, at least {mark:.2f} in every seed: " + ", ".join(f"{v:.3f}" for v in values) + (f"; together {low[0]:.3f} [{low[1]:.3f}, {low[2]:.3f}], from above {floor:.2f}" if low else ""))
    print(model, "seeds", list(seeds), "| right without an edit:", ", ".join(f"{r['right']:.3f}" for r in R))
    people = lambda v: np.stack([np.asarray(v).reshape(-1, 2).sum(1), np.full(len(v) // 2, 2)], 1)                       # two people per story
    best = [max((k for k in r["read"] if k not in ("model", "shuffled labels")), key=lambda k: np.mean(r["read"][k])) for r in R]
    M, B = np.concatenate([people(r["read"]["model"]) for r in R]), np.concatenate([people(r["read"][b]) for r, b in zip(R, best)])
    check("S2a the place is read", [np.mean(r["read"]["model"]) for r in R], .90, interval([M], rng), .85)
    check("S2b ... above the best reading from the words", [np.mean(r["read"]["model"]) - np.mean(r["read"][b]) for r, b in zip(R, best)], .15, interval([M, B], rng), .10)
    print("        best from the words: " + ", ".join(f"{b} {np.mean(r['read'][b]):.3f}" for r, b in zip(R, best)) + "; shuffled labels " + ", ".join(f"{np.mean(r['read']['shuffled labels']):.3f}" for r in R))
    rate = lambda a: np.sum(a, 0)[0] / max(np.sum(a, 0)[1], 1)
    kinds = ("random", "shuffled")
    group = lambda r, kind, m: np.sum([v[m] for k, v in r["edit"].items() if k.startswith(kind)], 0)
    for name, m, mark, gap in (("S2c two-answer questions follow the edited place", "follows", .60, .20), ("S2d open questions follow it", "open", .60, .40)):
        check(name, [rate(r["edit"]["edit"][m]) for r in R], mark, interval([np.concatenate([r["edit"]["edit"][m] for r in R])], rng), mark)
        worst = max(kinds, key=lambda k: rate(np.concatenate([group(r, k, m) for r in R])))
        check(f"     ... above the better control ({worst})", [rate(r["edit"]["edit"][m]) - max(rate(group(r, k, m)) for k in kinds) for r in R], gap,
              interval([np.concatenate([r["edit"]["edit"][m] for r in R]), np.concatenate([group(r, worst, m) for r in R])], rng), gap / 2)
        print("        random " + ", ".join(f"{rate(group(r, 'random', m)):.3f}" for r in R) + "; shuffled " + ", ".join(f"{rate(group(r, 'shuffled', m)):.3f}" for r in R))
    check("S2e the other person's answers stay", [rate(r["edit"]["edit"]["other"]) for r in R], .90)
    check("S2f the edited person's answers stay where both places give the same one", [rate(r["edit"]["edit"]["same"]) for r in R], .75)
    print("STAGE 2", "PASSES" if all(ok) else "FAILS")
    return all(ok)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
