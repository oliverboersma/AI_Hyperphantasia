"""Apply the H5 criteria in PREREGISTRATION.md: in disagreements nobody edited in, picture or words?

    python -m hyperphantasia.llm.analysis5 --folder results/stage5 --model qwen3-4b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis import boot, fmt

LAYER = "30"
CONDS = ("untouched", "picture", "picture, random", "picture, shuffled", "picture, other clues", "words", "words corrected", "words withheld")


def load(folder, model, places="confirm"):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob(f"{model}_{places}_seed*.json"))]


def groups(D, conds=CONDS, claim=None, apart=True):
    """Per seed, per scene: [conditions x (A, C, D)] shares, plus whether the picture predicted each untouched answer."""
    gs = []
    for d in D:
        sc = {}
        for r in d["rows"]:
            if (claim is None or r["claim"] == claim) and (not apart or r["picture"][LAYER] != "D"):
                sc.setdefault((r["claim"], r["scene"]), []).append(r)
        g = []
        for rows in sc.values():
            sh = [[np.mean([r["choice"] == o for r in rows if r["condition"] == c]) for o in "ACD"] for c in conds]
            pic = np.mean([r["choice"] == r["picture"][LAYER] for r in rows if r["condition"] == "untouched"])
            g.append(np.array([np.ravel(sh).tolist() + [pic]]))
        gs.append(g)
    return gs


def stats(D, claim=None):
    g = groups(D, claim=claim)
    at = lambda r, c, o: r[:, CONDS.index(c) * 3 + "ACD".index(o)].mean()
    gain = lambda r, c: at(r, c, "C") - at(r, "untouched", "C")
    out = {f"{c} {o}": boot(g, lambda r, c=c, o=o: at(r, c, o)) for c in CONDS for o in "ACD"}
    out["picture predicts"] = boot(g, lambda r: r[:, -1].mean())
    out["words predict"] = boot(g, lambda r: at(r, "untouched", "D"))
    out["prediction, picture minus words"] = boot(g, lambda r: r[:, -1].mean() - at(r, "untouched", "D"))
    for c in ("picture", "picture, other clues", "words"):
        out[f"gain, {c}"] = boot(g, lambda r, c=c: gain(r, c))
    out["gain, picture minus words"] = boot(g, lambda r: gain(r, "picture") - gain(r, "words"))
    out["gain, other clues minus words"] = boot(g, lambda r: gain(r, "picture, other clues") - gain(r, "words"))
    out["picture over best control"] = boot(g, lambda r: at(r, "picture", "C") - max(at(r, "picture, random", "C"), at(r, "picture, shuffled", "C")))
    out["said D kept, words corrected"] = boot(g, lambda r: at(r, "untouched", "D") - at(r, "words corrected", "D"))
    return out, sum(map(len, g))


def verdict(T):
    p, g = T["prediction, picture minus words"], T["gain, picture minus words"]
    if p[1] > 0 and g[1] > 0:
        return "YES: the picture drives"
    if p[2] < 0 and g[2] < 0:
        return "NO: the words drive"
    return "UNRESOLVED"


def report(folder, model):
    D = load(folder, model)
    if not D:
        return None
    T, n = stats(D)
    tot = {k: {x: sum(d["info"][k][x] for d in D) for x in D[0]["info"][k]} for k in D[0]["info"]}
    print(f"\nH5  {model} ({folder}): {len(D)} seeds, {n} scenes in which model and picture disagree\n  ", tot)
    for c in CONDS:
        print(f"  {c:22s}", "  ".join(f"{o} {fmt(T[f'{c} {o}'])}" for o in "ACD"))
    for k, v in list(T.items())[len(CONDS) * 3:]:
        print(f"  {k:34s} {fmt(v)}")
    for c in tot:
        t, m = stats(D, c)
        print(f"  {c:14s} n={m:3d}  words predict {fmt(t['words predict'])}  picture {fmt(t['picture predicts'])}  gain: words {fmt(t['gain, words'])}  picture {fmt(t['gain, picture'])}")
    print("  H5 verdict:", verdict(T))
    return T


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/stage5")
    ap.add_argument("--model", default="qwen3-4b")
    a = ap.parse_args()
    report(a.folder, a.model)
