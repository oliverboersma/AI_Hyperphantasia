"""The talk of a place and the facts of a place sit at different depths (RESULTS.md, "depth"). Stage 2's edit, same strength, in early or in late layers only.

    python depth.py run MODEL SEED...     python depth.py score MODEL SEED...
"""
import json
import sys
from pathlib import Path

import numpy as np

import stage2 as S2

HERE = Path(__file__).resolve().parent
WHERE = {"early": range(8, 15), "late": range(16, 29)}


def file(model, seed, w):
    return HERE / f"results/depth_{model.split('/')[-1]}_{seed}_{w}.json"


def run(model, *seeds):
    from lm import LM
    lm = None
    for s in map(int, seeds):
        for w, layers in WHERE.items():
            if not file(model, s, w).exists():
                lm = lm or LM(model)
                print(model, s, w, flush=True)
                file(model, s, w).write_text(json.dumps(S2.examine(lm, s, nread=0, draws=1, layers=layers, conditions=("edit", "random 0"), say=lambda *a: print(*a, flush=True))))


def score(model, *seeds):
    rate, rng, ok = lambda a: np.sum(a, 0)[0] / max(np.sum(a, 0)[1], 1), np.random.default_rng(0), []
    R = {w: [json.loads(file(model, s, w).read_text())["edit"] for s in seeds] for w in WHERE}
    g = lambda w, m, c="edit": [rate(r[c][m]) for r in R[w]]
    for name, v, good, what in (("D1 early: two-answer questions follow", g("early", "follows"), lambda v: v >= .6, "at least 0.60"), ("D2 late: open questions follow", g("late", "open"), lambda v: v >= .6, "at least 0.60"),
                                ("D3 late: two-answer questions follow", g("late", "follows"), lambda v: v <= .3, "at most 0.30")):
        ok.append(all(map(good, v)))
        print(f"  {'PASS' if ok[-1] else 'FAIL'}  {name}, {what} in every seed: " + ", ".join(f"{x:.3f}" for x in v))
    d = S2.interval([np.concatenate([r["edit"]["follows"] for r in R[w]]) for w in ("early", "late")], rng)
    ok.append(d[1] > .2)
    print(f"  {'PASS' if ok[-1] else 'FAIL'}  D4 early minus late, two-answer questions, together: {d[0]:.3f} [{d[1]:.3f}, {d[2]:.3f}], from above 0.20")
    print("        for information: " + "; ".join(f"{w} {n} {np.mean(g(w, m, c)):.3f}" for w in WHERE for n, m, c in (("open", "open", "edit"), ("two-answer", "follows", "edit"), ("random open", "open", "random 0"), ("random two-answer", "follows", "random 0"))))
    return all(ok)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
