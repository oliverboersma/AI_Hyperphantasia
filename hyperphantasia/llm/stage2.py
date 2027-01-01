"""Stages 2 and 3 on an open-weight language model. One process per seed.

    python -m hyperphantasia.llm.stage2 --model Qwen/Qwen3-4B --seed 1

READ    decode where a person is from activations taken before any question,
        on scenes made of clues never used for fitting, against text baselines.
EDIT    add (mean of place C - mean of place A) to the tokens of one person's
        clues, where C is a place that is nowhere in the text. Ask questions
        whose answers were never stated.
MEMORY  after the same edit, which word does the model remember reading?
STAGE 3 see ``stage3.py``.

Every row is saved, so every number in RESULTS.md can be recomputed.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from . import places as PL
from . import scenes as S
from . import stage3
from .lm import LM

LAYERS = (8, 10, 12, 14)     # chosen on the DEV places; frozen before any CONFIRM run
ALPHA = 1.0                  # the edit moves the activation by exactly one difference of means per layer
READ_LAYER = 30
CLUES_EACH = 3
USED_ON_DEV = ("worker", "object", "item", "smell")   # families looked at while choosing LAYERS and ALPHA
UNTOUCHED = ("place", "sound", "activity")            # families whose edited answers were never looked at


def ridge(Xa, ya, Xb, yb, lam):
    """Ridge classifier on standardised features. Returns correctness per test row."""
    from sklearn.linear_model import RidgeClassifier
    mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
    return RidgeClassifier(alpha=lam).fit((Xa - mu) / sd, ya).predict((Xb - mu) / sd) == yb


def text_baselines(ta, ya, tb, yb):
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import RidgeClassifier
    out = {}
    for name, src, vec in (("bag of words", 0, CountVectorizer()), ("tf-idf 1-2 grams", 0, TfidfVectorizer(ngram_range=(1, 2))),
                           ("character n-grams", 0, TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
                           ("bag of words, whole text", 1, CountVectorizer())):
        a, b = vec.fit_transform([t[src] for t in ta]), vec.transform([t[src] for t in tb])
        # the baseline gets its best regularisation chosen on the test set, which can only flatter it
        out[name] = max((RidgeClassifier(alpha=l).fit(a, ya).predict(b) == yb for l in (0.01, 0.1, 1, 10)), key=np.mean)
    return out


def read(lm, rng, places, tr, te, layers, n_train, n_test):
    A = [S.sample(rng, places, tr, CLUES_EACH) for _ in range(n_train)]
    B = [S.sample(rng, places, te, CLUES_EACH) for _ in range(n_test)]
    Xa, ya, ta = S.features(lm, A, layers)
    Xb, yb, tb = S.features(lm, B, layers)
    out = {f"layer {l}": ridge(Xa[l], ya, Xb[l], yb, 1e4) for l in layers if l}
    out["word embeddings"] = max((ridge(Xa[0], ya, Xb[0], yb, l) for l in (1e2, 1e3, 1e4, 1e5)), key=np.mean)
    out["shuffled labels"] = ridge(Xa[READ_LAYER], rng.permutation(ya), Xb[READ_LAYER], yb, 1e4)
    out.update(text_baselines(ta, ya, tb, yb))
    return {k: v.astype(int).tolist() for k, v in out.items()}


def edit(lm, pics, rng, places, te, count, seed):
    sc = [S.sample(rng, places, te, CLUES_EACH) for _ in range(count)]
    items, plans = [], []
    for i, s in enumerate(sc):
        for fam in PL.FAMILIES:
            items.append(S.item(lm, rng, s, i, fam, 0, [s.place[0], s.third]))
            plans.append([(0, s.place[0], s.third)])
        for fam in ("object", "sound", "place"):              # the other person, who must not change
            items.append(S.item(lm, rng, s, i, fam, 1, [s.place[1], s.third]))
            plans.append([(0, s.place[0], s.third)])
        clue = s.clues[0][rng.integers(CLUES_EACH)]            # which word did you read?
        foil = te[s.third][rng.integers(len(te[s.third]))]
        o = [PL.NOUNS[s.place[0]][clue], PL.NOUNS[s.third][foil]]
        a, b = o if rng.random() < 0.5 else o[::-1]
        full = lm.chat(s.text + f"\n\nWhich word appears in the text above: {a} or {b}?" + S.ONE_WORD)
        at = full.index(s.text)
        items.append(S.Item(i, "memory", 0, full, o, {w: (x + at, y + at) for w, (x, y) in s.spans.items()}))
        plans.append([(0, s.place[0], s.third)])
    rows = [{"scene": it.scene, "family": it.family, "who": it.who, "from": sc[it.scene].place[it.who],
             "to": sc[it.scene].third} for it in items]
    for cond in ("clean", "edit", "random", "shuffled"):
        t = time.time()
        res = S.answer(lm, pics, items, None if cond == "clean" else plans, ALPHA, cond, seed)
        for r, x in zip(rows, res):
            r[cond] = round(float(x[0] - x[1]), 3)             # > 0: answers for the original place
        print(f"  {cond}: {time.time() - t:.0f}s", flush=True)
    return rows


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--name", default=None, help="label for the output file")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--places", choices=("dev", "confirm"), default="confirm")
    ap.add_argument("--scenes", type=int, default=40)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--parts", default="read,edit,stage3")
    ap.add_argument("--random-init", action="store_true", help="READ only, on an untrained copy of the network")
    ap.add_argument("--out", default="results/stage2")
    a = ap.parse_args(argv)
    places = PL.DEV if a.places == "dev" else PL.CONFIRM
    lm = LM(a.model, a.threads, random_init=a.random_init)
    rng = np.random.default_rng(a.seed)
    n_clues = len(PL.CLUES[places[0]])
    tr, te = S.split(places, a.seed, n_train=n_clues * 2 // 3)
    out = {"model": (a.name or Path(a.model).name), "seed": a.seed, "places": a.places}
    path = Path(a.out, f"{out['model']}_{a.places}_seed{a.seed}{'_untrained' if a.random_init else ''}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: path.write_text(json.dumps(out))
    layers = (0, 12, READ_LAYER) if a.random_init else tuple(sorted({0, 2, 4, 6, *LAYERS, 18, 22, 26, 30, lm.n_layers - 2}))
    if "read" in a.parts or a.random_init:
        out["read"] = read(lm, np.random.default_rng(a.seed + 100), places, tr, te, layers, 150, 100)
        print({k: round(float(np.mean(v)), 3) for k, v in out["read"].items()}, flush=True)
        save()
    if a.random_init:
        return
    pics = S.Pictures(lm, rng, places, tr, LAYERS, count=150, k=CLUES_EACH)
    if "edit" in a.parts:
        out["edit"] = edit(lm, pics, np.random.default_rng(a.seed + 200), places, te, a.scenes, a.seed)
        save()
    if "stage3" in a.parts:
        rows, info = stage3.run(lm, pics, np.random.default_rng(a.seed + 300), places, te, CLUES_EACH, ALPHA, a.scenes,
                                ("object", "sound", "activity"), seed=a.seed)
        out["stage3"], out["stage3_info"] = rows, info
        print(info, flush=True)
        save()
    if "3B" in a.parts:
        rows, info = stage3.run(lm, pics, np.random.default_rng(a.seed + 300), places, te, CLUES_EACH, ALPHA, a.scenes,
                                ("object", "sound", "activity"), stage3.CONDITIONS_B, seed=a.seed)
        out["stage3"], out["stage3_info"] = rows, info
        print(info, flush=True)
        save()


if __name__ == "__main__":
    main()
