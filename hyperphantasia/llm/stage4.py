"""H4: is the picture a scene with parts, or a label? One process per seed.

    python -m hyperphantasia.llm.stage4 --model Qwen/Qwen3-4B --seed 1

READ     decode place and season from the same clue tokens, on combinations absent from training.
EDIT     change one part and ask about both.
COMBINE  ask what follows only from both parts together.
LABEL    do all of it again with edits built from the bare words instead of from clues.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from . import partpics as PP
from . import parts as P
from .lm import LM
from .stage2 import ridge, text_baselines

LAYERS = (8, 10, 12, 14)              # carried over from H2
STRENGTH = {"place": 2.0, "season": 1.0}    # chosen on the DEV places
LABEL_EXTRA = {"place": 1.5, "season": 1.5}  # the rival gets a second strength, and is scored on its better one
READ_LAYERS = (0, 4, 8, 12, 20, 30)
FAMILIES = ("act", "thing", "place", "season", "month")
CLUES_EACH = 3


def read(lm, rng, places, tr, te, layers, n_train=300, n_test=120, style="list"):
    """``style`` is the style of the test scenes. Training scenes are always plain lists."""
    A = [P.sample(rng, places, tr, CLUES_EACH) for _ in range(n_train)]
    P.STYLE = style
    B = [P.sample(rng, places, te, CLUES_EACH) for _ in range(n_test)]
    P.STYLE = "list"
    Xa, Xb = PP.clue_means(lm, A, layers), PP.clue_means(lm, B, layers)
    get = lambda S, k: np.array([getattr(s, k)[0] for s in S])
    ta, tb = np.array([s.text for s in A]), np.array([s.text for s in B])
    out = {}
    for part, oth in (("place", "season"), ("season", "place")):
        y, z, u, v = get(A, part), get(B, part), get(A, oth), get(B, oth)
        res = {}
        for held in sorted(set(v)):
            # place: train on one season, test on the other. season: train on five places, test on the sixth
            i, j = u != held, v == held
            row = {("word embeddings" if l == 0 else f"layer {l}"):
                   max((ridge(Xa[l][i], y[i], Xb[l][j], z[j], g) for g in ((1e2, 1e3, 1e4, 1e5) if l == 0 else (1e4,))), key=np.mean) for l in layers}
            row["shuffled labels"] = ridge(Xa[layers[-1]][i], rng.permutation(y[i]), Xb[layers[-1]][j], z[j], 1e4)
            row.update(text_baselines([(t, t) for t in ta[i]], y[i], [(t, t) for t in tb[j]], z[j]))
            for k, w in row.items():
                res.setdefault(k, np.zeros(n_test, int))[j] = w
        out[part] = {k: w.tolist() for k, w in res.items()}
    return out


def conditions():
    """name -> (kind, {part: strength})"""
    out = {"clean": None}
    for part in ("place", "season"):
        for kind in ("clue", "label", "random", "shuffled"):
            out[f"{part}/{kind}"] = (kind, {part: STRENGTH[part]})
        out[f"{part}/label2"] = ("label", {part: LABEL_EXTRA[part]})
    for kind in ("clue", "label"):        # both parts at once: reported, no criterion
        out[f"both/{kind}"] = (kind, dict(STRENGTH))
    return out


def edit(lm, pics, rng, places, bank, per_cell, seed, bs=32, conds=None):
    sc = []
    for a in places:
        for s in P.SEASONS:
            cs = rng.permutation([p for p in places if p != a])
            for j in range(per_cell):
                x = P.sample(rng, places, bank, CLUES_EACH, (a, s))
                x.third = str(cs[j % len(cs)])
                sc.append(x)
    items = [P.ask(lm, rng, x, i, f, 0) for i, x in enumerate(sc) for f in FAMILIES]
    rows = [{"scene": it.scene, "family": it.family, "place": sc[it.scene].place[0], "season": sc[it.scene].season[0],
             "third": sc[it.scene].third, "out": {}} for it in items]
    for name, spec in (conds or conditions()).items():
        t, ed = time.time(), None
        if spec:
            kind, st = spec
            new = lambda s: {"place": s.third, "season": P.other(s.season[0])}
            ed = PP.editor(lm, pics, items, sc, [{k: (new(sc[it.scene])[k], x) for k, x in st.items()} for it in items], kind, seed, LAYERS)
        for r, x in zip(rows, lm.choose([i.prompt for i in items], [i.options for i in items], ed, bs=bs)):
            r["out"][name] = [round(float(v - x.max()), 2) for v in x]
        print(f"  {name}: {time.time() - t:.0f}s", flush=True)
    # the ceiling: unedited scenes whose clues really are those of the edited combination, asked the same way
    for name in ("place", "season"):
        gen = []
        for s in sc:
            g = P.sample(rng, places, bank, CLUES_EACH, (s.third, s.season[0]) if name == "place" else (s.place[0], P.other(s.season[0])))
            g.third = s.place[0] if name == "place" else s.third
            gen.append(g)
        it = [P.ask(lm, rng, g, i, f, 0) for i, g in enumerate(gen) for f in P.BOTH]
        rows += [{"scene": i.scene, "family": i.family, "genuine": name, "right": int(np.argmax(x) == 0)}
                 for i, x in zip(it, lm.choose([i.prompt for i in it], [i.options for i in it], bs=bs))]
    return rows


def main(argv=None):
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--name", default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--places", choices=("dev", "confirm"), default="confirm")
    ap.add_argument("--per-cell", type=int, default=4, help="test scenes for each place and season")
    ap.add_argument("--build", type=int, default=30, help="scenes per combination for building edits")
    ap.add_argument("--style", choices=("list", "letter"), default="list")
    ap.add_argument("--no-both", dest="both", action="store_false", help="skip the edit of both parts at once")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--random-init", action="store_true", help="READ only, on an untrained copy of the network")
    ap.add_argument("--out", default="results/stage4")
    a = ap.parse_args(argv)
    places = P.DEV if a.places == "dev" else P.CONFIRM
    lm = LM(a.model, a.threads, random_init=a.random_init)
    tr, te = P.split(places, a.seed)
    name = a.name or Path(a.model).name
    path = Path(a.out, f"{name}_{a.places}_seed{a.seed}{'_untrained' if a.random_init else ''}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    out = {"model": name, "seed": a.seed, "style": a.style}
    out["read"] = read(lm, np.random.default_rng(a.seed + 100), places, tr, te, (0, 12, 30) if a.random_init else READ_LAYERS, style=a.style)
    print({k: {n: round(float(np.mean(w)), 2) for n, w in v.items()} for k, v in out["read"].items()}, flush=True)
    if not a.random_init:
        pics = PP.Parts(lm, np.random.default_rng(a.seed), places, tr, LAYERS, per_cell=a.build, k=CLUES_EACH)
        conds = {k: v for k, v in conditions().items() if a.both or not k.startswith("both")}
        P.STYLE = a.style                # edits are built from plain lists, whatever the test scenes look like
        out["edit"] = edit(lm, pics, np.random.default_rng(a.seed + 200), places, te, a.per_cell, a.seed, conds=conds)
    path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
