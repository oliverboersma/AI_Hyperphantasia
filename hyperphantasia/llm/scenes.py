"""Scenes in which two people are in two unnamed places, and questions about what was never said."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import places as PL

ONE_WORD = " Answer with one word."


@dataclass
class Scene:
    names: tuple[str, str]
    place: tuple[str, str]           # never named in the text
    clues: tuple[tuple, tuple]
    third: str                       # a place that is nowhere in the text
    fourth: str
    text: str = ""
    spans: dict = field(default_factory=dict)   # who -> character range of that person's clues

    def __post_init__(self):
        t = f"{self.names[0]} and {self.names[1]} are in two different places."
        for w in (0, 1):
            t += f"\n\nAround {self.names[w]}: "
            body = " ".join(c + "." for c in self.clues[w])
            self.spans[w] = (len(t), len(t) + len(body))
            t += body
        self.text = t


def split(places, seed: int, n_train: int = 10):
    """Each place's clues, divided into clues for building directions and unseen clues for testing."""
    rng = np.random.default_rng(seed)
    tr, te = {}, {}
    for p in places:
        o = rng.permutation(len(PL.CLUES[p]))
        tr[p], te[p] = [PL.CLUES[p][i] for i in o[:n_train]], [PL.CLUES[p][i] for i in o[n_train:]]
    return tr, te


def sample(rng, places, clues, k: int = 2) -> Scene:
    a, b, c, d = (places[i] for i in rng.permutation(len(places))[:4])
    names = tuple(PL.NAMES[i] for i in rng.choice(len(PL.NAMES), 2, replace=False))
    pick = lambda p: tuple(clues[p][i] for i in rng.choice(len(clues[p]), k, replace=False))
    return Scene(names, (a, b), (pick(a), pick(b)), c, d)


@dataclass
class Item:
    """One question. ``options[0]`` is what the unedited scene implies."""
    scene: int
    family: str
    who: int
    prompt: str
    options: list[str]
    spans: dict                      # name -> character range in ``prompt``


def question(rng, family, who, options) -> str:
    o = [options[i] for i in rng.permutation(len(options))]
    q = PL.FAMILIES[family]
    if len(o) == 2:
        return q.format(who=who, a=o[0], b=o[1]) + ONE_WORD
    art = "a {}" if "a {a}" in q else "{}"
    lst = ", ".join(art.format(x) for x in o[:-1]) + " or " + art.format(o[-1])
    return q.split(": ")[0].format(who=who).replace("more likely", "most likely").replace("more useful", "most useful") \
        + ": " + lst + "?" + ONE_WORD


def item(lm, rng, s: Scene, idx: int, family: str, who: int, options_from: list[str], turns=(), key=None) -> Item:
    """``turns``: (user question, assistant reply) exchanges placed between the scene and this question."""
    opts = [PL.FACTS[p][family] for p in options_from]
    q = question(rng, family, s.names[who], opts)
    msgs, head = [], s.text + "\n\n"
    for u, a in turns:
        msgs += [("user", head + u), ("assistant", a)]
        head = ""
    full = lm.chat(msgs + [("user", head + q)])
    o = full.index(s.text)
    spans = {w: (x + o, y + o) for w, (x, y) in s.spans.items()}
    at = o
    for k, (u, a) in enumerate(turns):
        at = full.index(a, full.index(u, at) + len(u))
        spans[f"words{k}"] = (at, at + len(a))
    return Item(idx, family, who, full, opts, spans)


# ------------------------------------------------------------------ pictures
class Pictures:
    """Mean activation over a person's clue tokens, per place and layer: what each place looks like inside."""

    def __init__(self, lm, rng, places, clues, layers, count: int = 150, k: int = 2):
        sc = [sample(rng, places, clues, k) for _ in range(count)]
        self.layers, self.places = tuple(layers), tuple(places)
        self.X, self.y, self.text = features(lm, sc, layers)
        self.mean = {l: {p: self.X[l][self.y == p].mean(0) for p in places} for l in layers}
        perm = rng.permutation(len(self.y))
        self.shuffled = {l: {p: self.X[l][self.y[perm] == p].mean(0) for p in places} for l in layers}

    def delta(self, layer, old, new, kind, rng):
        """``edit``, or a control of exactly the same length: ``random`` direction or ``shuffled`` labels."""
        v = self.mean[layer][new] - self.mean[layer][old]
        if kind == "edit":
            return v
        u = rng.standard_normal(len(v)) if kind == "random" else self.shuffled[layer][new] - self.shuffled[layer][old]
        return u / np.linalg.norm(u) * np.linalg.norm(v)


def features(lm, sc, layers):
    """Activations read before any question: one row per person per scene."""
    prompts, offs = [], []
    for s in sc:
        full = lm.chat(s.text)
        prompts.append(full)
        offs.append(full.index(s.text))
    X = {l: [None] * (2 * len(sc)) for l in layers}
    for i, off, h in lm.hidden(prompts, layers):
        for w in (0, 1):
            a, b = sc[i].spans[w]
            m = lm.span(off, a + offs[i], b + offs[i])
            for l in layers:
                X[l][2 * i + w] = h[l][m].mean(0)
    y = np.array([s.place[w] for s in sc for w in (0, 1)])
    text = [(" ".join(s.clues[w]), s.text) for s in sc for w in (0, 1)]
    return {l: np.stack(v) for l, v in X.items()}, y, text


def editor(lm, pics: Pictures, items, plans, alpha, kind="edit", seed=0, layers=None):
    """``plans[i]``: list of (span name, old place, new place)."""
    rng = np.random.default_rng(seed)

    def edits(i, off):
        out = []
        for span, old, new, *own in plans[i]:              # an entry may carry its own kind of edit
            m = lm.span(off, *items[i].spans[span])
            for l in layers or pics.layers:
                out.append((l, np.outer(m, alpha * pics.delta(l, old, new, own[0] if own else kind, rng)).astype(np.float32)))
        return out
    return edits


def answer(lm, pics: Pictures, items, plans=None, alpha=1.0, kind="edit", seed=0, layers=None, bs=16):
    """Log-probabilities of each item's options, optionally with an edit."""
    edits = None if plans is None else editor(lm, pics, items, plans, alpha, kind, seed, layers)
    return lm.choose([i.prompt for i in items], [i.options for i in items], edits, bs=bs)
