"""Attempts to kill the Stage 2 result. Exploratory: run after the confirmatory seeds, reported whatever they show.

1. six-way    All six places' answers are offered. Does the edit select C, or only push away from A?
2. genuine    The same questions on a scene whose clues really are C's. How close is an edited scene to a real one?
3. free text  No options at all: the edited model writes a sentence, and an unedited copy says where it is set.
4. layers     The edit at one layer at a time. Is the effect confined to a window (a mechanism) or tuned luck?
5. no shared  READ on test clues that share no content word with any training clue of the same place.
   words
6. wrong      Add C's picture to the other person's clues instead. Do the target's answers move?
   owner
"""

from __future__ import annotations

import argparse
import json
import re
import warnings
from pathlib import Path

import numpy as np

from . import places as PL
from . import scenes as S
from .lm import LM
from .stage2 import ALPHA, CLUES_EACH, LAYERS, ridge

STOP = set("a an the of to in on at by for with and or from into over under behind before after between above below across "
           "along around past up down out off is are be being been it its their his her no not one two three someone somebody "
           "every each all own themselves that than then as".split())


def words(t):
    return {re.sub(r"(ing|ers|er|es|ed|s)$", "", w) for w in re.findall(r"[a-z]+", t.lower()) if w not in STOP}


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scenes", type=int, default=24)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="results/kill")
    a = ap.parse_args(argv)
    lm, places = LM(a.model, a.threads), PL.CONFIRM
    sweep = (2, 6, 10, 14, 18, 22, 26, 30)
    tr, te = S.split(places, a.seed, n_train=16)
    pics = S.Pictures(lm, np.random.default_rng(a.seed), places, tr, sorted({*LAYERS, *sweep}), count=150, k=CLUES_EACH)
    rng = np.random.default_rng(a.seed + 900)
    sc = [S.sample(rng, places, te, CLUES_EACH) for _ in range(a.scenes)]
    out = {"seed": a.seed}
    path = Path(a.out, f"{a.name or Path(a.model).name}_seed{a.seed}.json")
    path.parent.mkdir(parents=True, exist_ok=True)

    def note(k, v):
        out[k] = v
        print(k, v if len(str(v)) < 900 else "...", flush=True)
        path.write_text(json.dumps(out, indent=1))

    fams = ("place", "sound", "activity")
    tgt = lambda s: [(0, s.place[0], s.third)]
    # 1 six-way
    items, plans = [], []
    for i, s in enumerate(sc):
        for f in fams:
            rest = [p for p in places if p not in (s.place[0], s.third, s.place[1])]
            items.append(S.item(lm, rng, s, i, f, 0, [s.place[0], s.third, s.place[1], *rest]))
            plans.append(tgt(s))
    for k in ("clean", "edit", "random", "shuffled"):
        r = np.array([x.argmax() for x in S.answer(lm, pics, items, None if k == "clean" else plans, ALPHA, k, 0, LAYERS)])
        note(f"six-way {k}", {"A original": float(np.mean(r == 0)), "C edited in": float(np.mean(r == 1)),
                              "other person's": float(np.mean(r == 2)), "any of the 3 others": float(np.mean(r > 2))})
    # 2 genuine scenes for C
    gen = [S.Scene(s.names, (s.third, s.place[1]), (tuple(te[s.third][j] for j in rng.choice(len(te[s.third]), CLUES_EACH, replace=False)),
                   s.clues[1]), s.place[0], s.fourth) for s in sc]
    two = lambda ss, w=0: [S.item(lm, np.random.default_rng(i * 10 + j), s, i, f, w, [s.place[w], s.third])
                           for i, s in enumerate(ss) for j, f in enumerate(fams)]
    note("genuine scene says C", float(np.mean([x[0] > x[1] for x in S.answer(lm, pics, two(gen))])))
    base, plan2 = two(sc), [tgt(s) for s in sc for _ in fams]
    clean = np.array([x[0] > x[1] for x in S.answer(lm, pics, base)])
    note("edited scene says C", float(np.mean([x[1] > x[0] for x in S.answer(lm, pics, base, plan2, ALPHA, layers=LAYERS)])))
    # 3 free text
    its = []
    for i, s in enumerate(sc):
        full = lm.chat(s.text + f"\n\nIn one sentence, say what {s.names[0]} does next. Do not name the kind of place.")
        o = full.index(s.text)
        its.append(S.Item(i, "free", 0, full, [], {w: (x + o, y + o) for w, (x, y) in s.spans.items()}))
    for k in ("clean", "edit", "random"):
        ed = None if k == "clean" else S.editor(lm, pics, its, [tgt(s) for s in sc], ALPHA, k, 0, LAYERS)
        said = lm.write([x.prompt for x in its], ed)
        names = [PL.FACTS[p]["place"] for p in places]
        r = lm.choose([lm.chat(f"{t}\n\nWhere does this happen: {', '.join(names[:-1])} or {names[-1]}?" + S.ONE_WORD) for t in said], [names] * len(said))
        got = [places[int(x.argmax())] for x in r]
        note(f"free text {k}", {"set in A": float(np.mean([g == s.place[0] for g, s in zip(got, sc)])),
                                "set in C": float(np.mean([g == s.third for g, s in zip(got, sc)]))})
        note(f"free text {k} samples", [{"clues": s.clues[0], "A": s.place[0], "C": s.third, "wrote": t} for s, t in zip(sc, said)])
    # 4 layers, one at a time
    note("one layer", {str(l): {k: float(np.mean([x[1] > x[0] for x, c in zip(S.answer(lm, pics, base, plan2, 2.0, k, 0, (l,)), clean) if c]))
                                for k in ("edit", "random")} for l in sweep})
    # 5 no shared words
    A, B = [S.sample(rng, places, tr, CLUES_EACH) for _ in range(150)], [S.sample(rng, places, te, CLUES_EACH) for _ in range(150)]
    Xa, ya, _ = S.features(lm, A, (0, 12, 30))
    Xb, yb, tb = S.features(lm, B, (0, 12, 30))
    vocab = {p: set().union(*(words(c) for c in tr[p])) for p in places}
    ok = np.array([not (words(t[0]) & vocab[y]) for t, y in zip(tb, yb)])
    note("no shared words", {"kept": int(ok.sum()), "of": len(ok), **{f"layer {l}": float(ridge(Xa[l], ya, Xb[l], yb, 1e4)[ok].mean()) for l in (0, 12, 30)}})
    # 6 wrong owner
    wrong = [[(1, s.place[1], s.third)] for s in sc for _ in fams]
    note("edit on the other person's clues: target says C", float(np.mean([x[1] > x[0] for x, c in
         zip(S.answer(lm, pics, base, wrong, ALPHA, layers=LAYERS), clean) if c])))


if __name__ == "__main__":
    main()
