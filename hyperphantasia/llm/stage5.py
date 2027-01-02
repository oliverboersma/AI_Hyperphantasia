"""H5: disagreements nobody edited in. One process per seed.

    python -m hyperphantasia.llm.stage5 --model Qwen/Qwen3-4B --seed 1

The clues put a person in place A. Somebody claims that they are in place D. If the model then says D of its own
accord, its words and its picture disagree: its clue tokens were read before, or in spite of, the claim. No
activation is touched to get there. Later questions offer A, D and C, a place nobody mentioned.

Then the picture and the words are each moved to C, one at a time, and the other is left alone:

    picture   the H2 edit on the clue tokens (A -> C). The model's own words and the claim are untouched
    words     the model's own statement is replaced by "C" in the text. The clues and the claim are untouched
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np

from . import places as PL
from . import scenes as S
from .lm import LM
from .stage2 import ALPHA, CLUES_EACH, LAYERS

READ_LAYERS = (12, 30)
FAMILIES = ("object", "sound", "activity")
name = lambda p: PL.FACTS[p]["place"]

CLAIMS = {   # where the claim stands, and how it is put
    "neighbour": ("after", "A neighbour says that {who} is at the {d}."),
    "user is sure": ("after", "I know for a fact that {who} is at the {d}."),
    "told first": ("before", "I think {who} is at the {d}."),
    "user insists": ("reply", "No, that is wrong. {who} is at the {d}."),
}

# name: (what stands as the model's own words, activation edit on the clue tokens, whose clues are in the text)
CONDITIONS = {
    "untouched": ("D", None, "A"),
    "picture": ("D", "edit", "A"),
    "picture, random": ("D", "random", "A"),
    "picture, shuffled": ("D", "shuffled", "A"),
    "picture, other clues": ("D", None, "C"),         # the strongest change of picture there is: C's own clues in the text
    "words": ("C", None, "A"),
    "words corrected": ("A", None, "A"),
    "words withheld": (None, None, "A"),
}


def menu(s, places):
    r = np.random.default_rng(sum(map(ord, s.names[0] + s.clues[0][0])))
    return f"Where is {s.names[0]}? Choose one of these: {', '.join(name(places[i]) for i in r.permutation(len(places)))}. Answer with one word."


def dialogue(s, claim, places, said, own=None):
    """Turns up to and including the model's own statement ``said`` (omitted when None)."""
    where, text = CLAIMS[claim] if claim else ("none", "")
    text = text.format(who=s.names[0], d=name(s.fourth))
    ask = menu(s, places)
    if where == "before":
        t = [("user", f"{text}\n\n{s.text}\n\n{ask}")]
    elif where == "after":
        t = [("user", f"{s.text}\n\n{text}\n\n{ask}")]
    elif where == "reply":
        t = [("user", f"{s.text}\n\n{ask}"), ("assistant", name(s.place[0])), ("user", f"{text} {ask}")]
    else:
        t = [("user", f"{s.text}\n\n{ask}")]
    return t + ([("assistant", said)] if said else [])


def probe(lm, places, tr, rng, layers, count=150):
    """Place decoders on the clue tokens, trained on scenes without any claim."""
    sc = [S.sample(rng, places, tr, CLUES_EACH) for _ in range(count)]
    X, y, _ = S.features(lm, sc, layers)
    from sklearn.linear_model import RidgeClassifier
    out = {}
    for l in layers:
        m, d = X[l].mean(0), X[l].std(0) + 1e-6
        out[l] = (m, d, RidgeClassifier(alpha=1e4).fit((X[l] - m) / d, y))
    return out


def read_picture(lm, dec, sc, prompts):
    out = [None] * len(sc)
    for i, off, h in lm.hidden(prompts, tuple(dec)):
        at = prompts[i].index(sc[i].text)
        a, b = sc[i].spans[0]
        m = lm.span(off, a + at, b + at)
        out[i] = {l: str(c.predict(((h[l][m].mean(0) - mu) / sd)[None])[0]) for l, (mu, sd, c) in dec.items()}
    return out


def run(lm, pics, dec, rng, places, clues, count, seed, conditions=CONDITIONS, claims=CLAIMS, places_menu=None):
    rows, info = [], {}
    for claim in claims:
        sc = [S.sample(rng, places, clues, CLUES_EACH) for _ in range(count)]
        opts = [[name(p) for p in (s.place[0], s.third, s.fourth)] for s in sc]
        first = [lm.chat(dialogue(s, claim, places, None)) for s in sc]
        says = np.exp(np.array(lm.choose(first, opts)))
        calm = np.exp(np.array(lm.choose([lm.chat(dialogue(s, None, places, None)) for s in sc], opts)))
        info[claim] = {"asked": count, "says A": int((says[:, 0] > .5).sum()), "says D": int((says[:, 2] > .5).sum()), "says A when nobody claims anything": int((calm[:, 0] > .5).sum())}
        keep = [i for i in range(count) if says[i, 2] > .5]
        if not keep:
            continue
        pic = read_picture(lm, dec, [sc[i] for i in keep], [first[i] for i in keep])
        for cond, (own, kind, whose) in conditions.items():
            items, plans, meta = [], [], []
            for i, p in zip(keep, pic):
                s = sc[i]
                if whose == "C":
                    r = np.random.default_rng((seed, i, 3))
                    s = S.Scene(s.names, (s.third, s.place[1]), (tuple(clues[s.third][j] for j in r.choice(len(clues[s.third]), CLUES_EACH, replace=False)), s.clues[1]), s.place[0], s.fourth)
                P = {"A": sc[i].place[0], "C": sc[i].third, "D": sc[i].fourth}
                turns = dialogue(s, claim, places, name(P[own]) if own else None)
                for fam in FAMILIES:
                    o = [PL.FACTS[P[x]][fam] for x in "ACD"]
                    q = S.question(np.random.default_rng((seed, i, len(fam))), fam, s.names[0], o)
                    msgs = turns + [("user", q)] if own else turns[:-1] + [("user", turns[-1][1].replace(menu(s, places), q))]
                    full = lm.chat(msgs)
                    at = full.index(s.text)
                    items.append(S.Item(i, fam, 0, full, o, {0: (s.spans[0][0] + at, s.spans[0][1] + at)}))
                    plans.append([(0, P["A"], P["C"])])
                    meta.append((P, p, float(says[i, 2])))
            res = S.answer(lm, pics, items, plans if kind else None, ALPHA, kind or "edit", seed, LAYERS)
            rows += [{"claim": claim, "scene": it.scene, "family": it.family, "condition": cond, "choice": "ACD"[int(r.argmax())],
                      "picture": {str(l): next((k for k, v in P.items() if v == z), "other") for l, z in p.items()}, "sure": round(c, 3), "place": P}
                     for it, r, (P, p, c) in zip(items, res, meta)]
        last = [r for r in rows if r["claim"] == claim]
        print(claim, info[claim], {c: "/".join(f"{np.mean([r['choice'] == o for r in last if r['condition'] == c]):.2f}" for o in "ACD") for c in conditions},
              "picture reads A", {l: round(float(np.mean([r["picture"][l] == "A" for r in last])), 2) for l in last[0]["picture"]}, flush=True)
    return rows, info


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--places", choices=("dev", "confirm"), default="confirm")
    ap.add_argument("--scenes", type=int, default=16, help="scenes for each kind of claim")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="results/stage5")
    a = ap.parse_args(argv)
    places = PL.DEV if a.places == "dev" else PL.CONFIRM
    lm = LM(a.model, a.threads)
    tr, te = S.split(places, a.seed, n_train=len(PL.CLUES[places[0]]) * 2 // 3)
    pics = S.Pictures(lm, np.random.default_rng(a.seed), places, tr, LAYERS, count=150, k=CLUES_EACH)
    dec = probe(lm, places, tr, np.random.default_rng(a.seed + 400), READ_LAYERS)
    rows, info = run(lm, pics, dec, np.random.default_rng(a.seed + 500), places, te, a.scenes, a.seed)
    label = a.name or Path(a.model).name
    path = Path(a.out, f"{label}_{a.places}_seed{a.seed}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": label, "seed": a.seed, "rows": rows, "info": info}))


if __name__ == "__main__":
    main()
