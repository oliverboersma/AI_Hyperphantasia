"""What each part of a scene looks like inside, and edits that change one part.

Nothing is ever built from the combination it is tested on:

* a place edit that should end at "mountain, winter" is built from summer scenes only;
* a season edit that should end at "lake, winter" is built from every place except the lake.

``label`` is the rival account. It is built the same way from the bare word ("lake", "winter") instead of clues.
"""

from __future__ import annotations

import numpy as np

from . import parts as P

CARRIERS = ("{who} is at the {w}.", "This is a {w}.", "{who} thinks about the {w}.", "Around {who}: {w}.", "The {w}.", "It is {w}.", "{w}", "{who} said: {w}.")


class Parts:
    def __init__(self, lm, rng, places, bank, layers, per_cell=20, k=3):
        self.layers, self.places = tuple(layers), tuple(places)
        self.scenes = [P.sample(rng, places, bank, k, (p, s)) for p in places for s in P.SEASONS for _ in range(per_cell)]
        self.cell = [(s.place[0], s.season[0]) for s in self.scenes]
        self.X = clue_means(lm, self.scenes, layers)                                   # layer -> [scenes, d]
        self.cells = {c: np.array([x == c for x in self.cell]) for c in dict.fromkeys(self.cell)}
        self.label = self._labels(lm)

    def _labels(self, lm):
        words = {**{p: P.NOUN[p] for p in self.places}, **{s: s for s in P.SEASONS}}
        prompts, spans, key = [], [], []
        for w, text in words.items():
            for i, c in enumerate(CARRIERS):
                full = lm.chat(c.format(who=P.NAMES[i], w=text))
                at = full.rindex(text)
                prompts.append(full), spans.append((at, at + len(text))), key.append(w)
        acc = {l: {w: [] for w in words} for l in self.layers}
        for i, off, h in lm.hidden(prompts, self.layers):
            m = lm.span(off, *spans[i])
            for l in self.layers:
                acc[l][key[i]].append(h[l][m].mean(0))
        return {l: {w: np.mean(v, 0) for w, v in acc[l].items()} for l in self.layers}

    def _mean(self, l, cell, perm=None):
        X = self.X[l] if perm is None else self.X[l][perm]
        return X[self.cells[cell]].mean(0)

    def _raw(self, l, part, scene, new, perm=None, final=None):
        """``final``: the (place, season) that the whole plan ends at. That cell is never used."""
        a, s = scene.place[0], scene.season[0]
        if part == "place":
            o = P.other(final[1])
            return self._mean(l, (new, o), perm) - self._mean(l, (a, o), perm)
        rest = [p for p in self.places if p not in (a, final[0])]
        return np.mean([self._mean(l, (p, new), perm) - self._mean(l, (p, s), perm) for p in rest], 0)

    def delta(self, l, part, scene, new, kind, rng, perm=None, final=None):
        """``clue``; or, at exactly the same length, ``label``, ``random`` or ``shuffled``."""
        v = self._raw(l, part, scene, new, None, final)
        if kind == "clue":
            return v
        if kind == "label":
            u = self.label[l][new] - self.label[l][scene.place[0] if part == "place" else scene.season[0]]
        else:
            u = rng.standard_normal(len(v)) if kind == "random" else self._raw(l, part, scene, new, perm, final)
        return u / np.linalg.norm(u) * np.linalg.norm(v)


def clue_means(lm, sc, layers, who=0):
    prompts = [lm.chat(s.text) for s in sc]
    X = {l: [None] * len(sc) for l in layers}
    for i, off, h in lm.hidden(prompts, layers):
        at = prompts[i].index(sc[i].text)
        m = lm.span(off, sc[i].spans[who][0] + at, sc[i].spans[who][1] + at)
        for l in layers:
            X[l][i] = h[l][m].mean(0)
    return {l: np.stack(v) for l, v in X.items()}


def final_cell(scene, plan):
    new = dict(plan)
    return new.get("place", scene.place[0]), new.get("season", scene.season[0])


def editor(lm, pics, items, scenes, plans, kind, seed, layers, who=0):
    """``plans[i]``: {part: (new value, strength)}. Every item gets its own random direction or its own shuffle of labels."""
    def edits(i, off):
        rng = np.random.default_rng((seed, i, 7))
        perm = rng.permutation(len(pics.scenes)) if kind == "shuffled" else None
        m, sc = lm.span(off, *items[i].spans[who]), scenes[items[i].scene]
        fin = final_cell(sc, {k: v for k, (v, _) in plans[i].items()})
        return [(l, np.outer(m, sum(x * pics.delta(l, part, sc, new, kind, rng, perm, fin) for part, (new, x) in plans[i].items())).astype(np.float32))
                for l in layers]
    return edits
