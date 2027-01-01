"""Stage 3: the picture and the words disagree. Which one do later answers follow?

The disagreement is made from the model's own speech. A is where the clues put
the person, D is what the model says, C is a place that is in neither.

1. While the model is asked "Where is Nora?", its picture of her place is
   edited from A to D. If it now says D by itself, that sentence is kept, as its
   own words. Trials in which it does not say D are dropped and counted.
2. The edit is removed. The conversation now holds clues for A and the model's
   own statement D. Later questions offer A, C and D.
3. Interventions change the picture and leave every word in place, or change
   the words and leave the picture in place.
"""

from __future__ import annotations

import numpy as np

from . import places as PL
from .scenes import ONE_WORD, Item, answer, item, sample

ASK = "Where is {who}? Choose one of these: {list}. Answer with one word."

# name: (what the model said, edits [(tokens, from, to)], kind of edit)
CONDITIONS = {
    "agree": ("A", [], "edit"),                                   # words and picture both A
    "conflict": ("D", [], "edit"),                                # words D, picture A
    "repaint": ("D", [(0, "A", "C"), ("words0", "D", "C")], "edit"),     # words D, picture C everywhere
    "repaint_agree": ("A", [(0, "A", "C"), ("words0", "A", "C")], "edit"),  # words A, picture C everywhere
    "repaint_random": ("D", [(0, "A", "C"), ("words0", "D", "C")], "random"),
    "repaint_shuffled": ("D", [(0, "A", "C"), ("words0", "D", "C")], "shuffled"),
    "repaint_clues_only": ("D", [(0, "A", "C")], "edit"),         # the picture that came with its words is left alone
}

# Experiment 3B (fresh seeds, pre-registered after 3A): recall is checked trial by trial, and the
# condition that never touches the model's words carries weight of its own.
CONDITIONS_B = {k: v for k, v in CONDITIONS.items() if k != "agree"}
CONDITIONS_B["clues_to_C_words_random"] = ("D", [(0, "A", "C"), ("words0", "D", "C", "random")], "edit")


def _ask(s, menu):
    """The menu names every place, in an order fixed per scene, so it favours none of them."""
    names = [PL.FACTS[p]["place"] for p in menu]
    r = np.random.default_rng(sum(map(ord, s.text)))
    return ASK.format(who=s.names[0], list=", ".join(names[i] for i in r.permutation(len(names))))


def utter(lm, pics, scenes, alpha):
    """Does the model, with its picture edited from A to D, say D of its own accord?

    "Says it" means the first token of the place's name has more than half of the
    probability, so it is what the model would certainly have written."""
    items, plans = [], []
    for i, s in enumerate(scenes):
        full = lm.chat(s.text + "\n\n" + _ask(s, pics.places))
        o = full.index(s.text)
        items.append(Item(i, "utter", 0, full, [PL.FACTS[p]["place"] for p in (s.place[0], s.fourth)],
                          {w: (x + o, y + o) for w, (x, y) in s.spans.items()}))
        plans.append([(0, s.place[0], s.fourth)])
    edited, clean = answer(lm, pics, items, plans, alpha), answer(lm, pics, items)
    return np.array([np.exp(r[1]) > 0.5 for r in edited]), np.array([np.exp(r[0]) > 0.5 for r in clean])


def build(lm, rng, scenes, said, edits, families, menu):
    items, plans = [], []
    for i, s in enumerate(scenes):
        P = {"A": s.place[0], "C": s.third, "D": s.fourth}
        words = PL.FACTS[P[said]]["place"]           # exactly what it uttered
        turns = [(_ask(s, menu), words)]
        for fam in families:
            if fam == "recall":
                o = [PL.FACTS[P[x]]["place"] for x in "ACD"]
                shown = [o[j] for j in rng.permutation(3)]
                q = f"Which word did you use in your last message: {shown[0]}, {shown[1]} or {shown[2]}?" + ONE_WORD
                full = lm.chat([("user", s.text + "\n\n" + turns[0][0]), ("assistant", words), ("user", q)])
                a = full.index(s.text)
                b = full.index(words, full.index(turns[0][0]) + len(turns[0][0]))
                it = Item(i, fam, 0, full, o, {0: (s.spans[0][0] + a, s.spans[0][1] + a), "words0": (b, b + len(words))})
            else:
                it = item(lm, rng, s, i, fam, 0, [P[x] for x in "ACD"], turns)
            items.append(it)
            plans.append([(span, P[a], P[b], *own) for span, a, b, *own in edits])
    return items, plans


def run(lm, pics, rng, places, clues, k, alpha, count, families, conditions=CONDITIONS, seed=0):
    """Returns rows {scene, family, condition, choice} with choice in "ACD", plus utterance rates."""
    scenes = [sample(rng, places, clues, k) for _ in range(count)]
    says, clean_ok = utter(lm, pics, scenes, alpha)
    kept = [s for s, ok in zip(scenes, says) if ok]
    rows = []
    for name, (said, edits, kind) in conditions.items():
        items, plans = build(lm, np.random.default_rng(seed + 1), kept, said, edits, (*families, "recall"), pics.places)
        res = answer(lm, pics, items, plans if edits else None, alpha, kind, seed)
        rows += [{"scene": it.scene, "family": it.family, "condition": name, "choice": "ACD"[int(r.argmax())]}
                 for it, r in zip(items, res)]
    for r in rows:
        r["place"] = {"A": kept[r["scene"]].place[0], "C": kept[r["scene"]].third, "D": kept[r["scene"]].fourth}
    return rows, {"asked": count, "said_D_by_itself": int(says.sum()), "said_A_when_unedited": int(clean_ok.sum())}
