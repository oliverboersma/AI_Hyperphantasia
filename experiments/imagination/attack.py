"""Trying to kill stage 2 (RESULTS.md). Run after the confirmatory run; none of this was used to choose anything.

    python attack.py run MODEL SEED     python attack.py kinds MODEL SEED...  (no model needed)

erase     take the old place out and write nothing in. If that alone gave the flips, the picture would not matter.
where     other layers and other strengths. If only the chosen ones work, they were cherry-picked.
after     the reader, at a layer after the edit: which place does it see now, in the edited person's words and in the other person's?
reworded  ten questions in other words, never screened.
tell      no answer list at all: the model describes what the person sees, in its own words.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

import stage2 as S2
from hints import OPEN, PLACES, TWO, question, side, split

HERE, K = Path(__file__).resolve().parent, S2.K
AGAIN = {"indoors": ("Is {p} in the open air or under a roof?", ("open", "under"), 1), "nature": ("Did people make the place where {p} is, or did nature?", ("people", "nature"), 1), "building": ("Has {p} entered a building?", ("yes", "no"), 0),
         "outside": ("Is {p} outdoors right now?", ("yes", "no"), 0), "city": ("Is {p} closer to fields or to streets?", ("fields", "streets"), 1), "grass": ("Could {p} touch living grass there?", ("yes", "no"), 0),
         "clothes": ("Which suits {p} better now: sportswear or a normal shirt?", ("sports", "normal"), 0), "mind": ("Does the place where {p} is serve the mind or the body?", ("mind", "body"), 1),
         "health": ("Are the people near {p} mostly unwell or mostly healthy?", ("unwell", "healthy"), 1), "sport": ("Is {p} working out or resting?", ("working", "resting"), 1)}


def tell(lm, stories, ask, edit, n=28):
    """Greedy reply of n tokens to one question, after a story that was read under the edit."""
    out, rest = [], lm.rest(ask)
    pre = lm.tok.apply_chat_template([dict(role="user", content="@@")], tokenize=False, add_generation_prompt=True).split("@@")[0]
    enc = lambda t: lm.tok(t, add_special_tokens=False).input_ids
    for b, t in enumerate(stories):
        a = enc(pre + t)
        lm.keep, lm.edit = None, {l: (lambda h, f=f: f(h.float(), [b], [0]).to(h.dtype)) for l, f in edit.items()} if edit else None
        with torch.no_grad():
            past = lm.m(input_ids=torch.tensor([a]), use_cache=True, logits_to_keep=1).cache
            lm.edit, x, r = None, enc(rest.replace("{p}", S2_WHO[b])), []
            for _ in range(n):
                v = int(lm.m(input_ids=torch.tensor([x]), cache=past, use_cache=True, logits_to_keep=1).logits[0, -1].argmax())
                if v in (lm.tok.eos_token_id, lm.tok.convert_tokens_to_ids("<|im_end|>")):
                    break
                r.append(v)
                x = [v]
        out.append(lm.tok.decode(r).strip())
    return out


def run(model, seed, n=27):
    global S2_WHO
    from lm import LM
    lm, seed, t0 = LM(model), int(seed), time.time()
    rng, (fitp, testp) = np.random.default_rng(seed + 5000), split(seed)
    F, S = S2.stories(rng, 270, fitp), S2.stories(rng, n, testp)
    every = range(4, 29)
    X, y = S2.means(lm, F, list(every))
    C = {l: np.stack([X[l][y == c].mean(0) for c in range(K)]) for l in every}
    text, to, at = [s["text"] for s in S], [s["to"] for s in S], [s["at"][0] for s in S]
    tok = [S2.where(s, sp, 0) for s, sp in zip(S, lm.story(text, [0], lambda h, i, sp: 0)[1])]
    W = lambda ls, g, kind="edit": {l: S2.writer(C[l], to, at, tok, l, g, kind, draw=seed * 10) for l in ls}
    Q, sc = [[question(k, s["who"][j]) for k, j in S2.ASKED] for s in S], S2.score_fn(lm)
    base = lm.ask(text, Q, sc)
    out = dict(seed=seed, where={})
    rate = lambda v: [int(np.sum(v, 0)[0]), int(np.sum(v, 0)[1])]
    J = {"erase only": W(S2.LAYERS, 0.), "as committed": W(S2.LAYERS, 3.), "twice": W(S2.LAYERS, 2.), "four times": W(S2.LAYERS, 4.), "layers 4-16": W(range(4, 17), 3.), "layers 12-24": W(range(12, 25), 3.),
         "layers 16-28": W(range(16, 29), 3.), "layers 8-14": W(range(8, 15), 3.), "layers 14-20": W(range(14, 21), 3.)}
    show = lambda r: f"{r[0] / max(r[1], 1):.2f} ({r[1]})"
    for name, e in J.items():
        t, _ = S2.tally(S, base, lm.ask(text, Q, sc, e))
        out["where"][name] = {k: rate(v) for k, v in t.items()}
        print(f"  {name:14s}", {k: show(v) for k, v in out["where"][name].items()}, f"{time.time() - t0:.0f}s", flush=True)
    # the reader after the edit
    real, see = W(S2.LAYERS, 3.), {}
    for name, e in (("before", None), ("after", real)):
        p = [dict(ids=lm.tok(lm.tok.apply_chat_template([dict(role="user", content="@@")], tokenize=False, add_generation_prompt=True).split("@@")[0] + t, add_special_tokens=False).input_ids) for t in text]
        h = lm.run(p, {l: (lambda h, rows, shift, f=f: f(h.float(), list(rows), shift).to(h.dtype)) for l, f in e.items()} if e else None, keep=[24])[1][24]
        sp = lm.story(text, [0], lambda h, i, sp: 0)[1]
        Z = np.stack([h[i][S2.where(s, sp[i], j)].mean(0) for i, s in enumerate(S) for j in (0, 1)])
        r = S2.reader(X[24], y, Z).reshape(-1, 2)
        see[name] = dict(edited_old=float(np.mean(r[:, 0] == at)), edited_new=float(np.mean(r[:, 0] == to)), other=float(np.mean(r[:, 1] == [s["at"][1] for s in S])))
    out["reader"] = see
    print("  the reader at layer 24:", see, flush=True)
    # other words
    first = lambda w: sorted({lm.tok(v, add_special_tokens=False).input_ids[0] for v in (w, w.capitalize())})
    ks = list(AGAIN)
    V = {k: [first(w) for w in AGAIN[k][1]] for k in ks}
    R, RQ = {}, [[AGAIN[k][0].format(p=s["who"][0]) + " Answer with one word." for k in ks] for s in S]
    rs = lambda lp, b, q: int(np.argmax([np.logaddexp.reduce(lp[t]) for t in V[ks[q]]]))
    for name, e in (("none", None), ("edit", real), ("random", W(S2.LAYERS, 3., "random"))):
        R[name] = lm.ask(text, RQ, rs, e)
    flip = lambda k, p: None if side(k, PLACES[p]) is None else side(k, PLACES[p]) ^ AGAIN[k][2]
    use = [(i, q, flip(k, s["to"])) for i, s in enumerate(S) for q, k in enumerate(ks) if None not in (flip(k, s["at"][0]), flip(k, s["to"])) and flip(k, s["at"][0]) != flip(k, s["to"]) and R["none"][i][q] == flip(k, s["at"][0])]
    out["reworded"] = {name: [sum(R[name][i][q] == v for i, q, v in use), len(use)] for name in ("edit", "random")}
    print("  reworded questions follow:", {k: show(v) for k, v in out["reworded"].items()}, flush=True)
    # its own words
    S2_WHO, ask = [s["who"][0] for s in S], "Describe in one sentence what {p} sees around right now. Do not repeat the story."
    a, b = tell(lm, text[:12], ask, None), tell(lm, text[:12], ask, real)
    out["tell"] = [dict(story=s["text"], who=s["who"][0], true=PLACES[s["at"][0]], written=PLACES[s["to"]], before=x, after=z) for s, x, z in zip(S, a, b)]
    for t in out["tell"]:
        print(f"  [{t['true']} -> {t['written']}] before: {t['before']}\n      after: {t['after']}", flush=True)
    (HERE / f"results/attack_{model.split('/')[-1]}_{seed}.json").write_text(json.dumps(out, indent=1))


def kinds(model, *seeds):
    """From the confirmatory run: do flips happen between two indoor places too, where 'outdoors-ness' cannot help?"""
    from hints import OUT
    T = {}
    for s in seeds:
        r = json.loads(S2.file(model, s).read_text())
        base = r["answers"]["none"]
        for name, got in r["answers"].items():
            if name == "none":
                continue
            for i, t in enumerate(r["stories"]):
                a, c = PLACES[t["at"][0]], PLACES[t["to"]]
                kind = ("out" if a in OUT else "in") + " to " + ("out" if c in OUT else "in")
                for n, (k, j) in enumerate(S2.ASKED):
                    old, new = S2.truth(k, t["at"][j]), S2.truth(k, t["to"])
                    if j == 0 and None not in (old, new) and old != new and base[i][n] == old:
                        v = T.setdefault((kind, "open" if k in OPEN else "two answers"), {}).setdefault(name.split()[0], [0, 0])
                        v[0] += got[i][n] == new
                        v[1] += 1
    for k, v in sorted(T.items()):
        print(f"  {k[0]:11s} {k[1]:12s}", {n: f"{a / b:.2f} ({b})" for n, (a, b) in v.items()})
    return T


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
