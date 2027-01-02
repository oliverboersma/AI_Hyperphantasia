"""Apply the H4 criteria in PREREGISTRATION.md to the saved rows.

    python -m hyperphantasia.llm.analysis4 --folder results/stage4 --model qwen3-4b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis import TEXT, boot, fmt

COMB = ("act", "thing")
CONTROLS = ("random", "shuffled")
OPT = {"A own": 0, "A other": 1, "C own": 2, "C other": 3}
GOAL = {"place": "C own", "season": "A other", "both": "C other"}


def load(folder, model, places="confirm"):
    out = []
    for p in sorted(Path(folder).glob(f"{model}_{places}_seed*.json")):
        if "untrained" in p.name:
            continue
        d, u = json.loads(p.read_text()), p.with_name(p.stem + "_untrained.json")
        if u.exists():
            d["untrained"] = json.loads(u.read_text())["read"]
        out.append(d)
    return out


def read_stats(D, layers=(12, 30)):
    out = {}
    for part in ("place", "season"):
        acc = {k: float(np.mean([np.mean(d["read"][part][k]) for d in D])) for k in D[0]["read"][part]}
        rivals = {k: [np.array(d["read"][part][k]) for d in D] for k in TEXT}
        if all("untrained" in d for d in D):
            for l in layers:
                rivals[f"untrained, layer {l}"] = [np.array(d["untrained"][part][f"layer {l}"]) for d in D]
                acc[f"untrained, layer {l}"] = float(np.mean([r.mean() for r in rivals[f"untrained, layer {l}"]]))
        best = max(rivals, key=acc.get)
        o = {"accuracy": acc, "best baseline": best, "untrained included": all("untrained" in d for d in D)}
        for l in layers:
            g = [[np.array([[x, y]], float) for x, y in zip(d["read"][part][f"layer {l}"], b)] for d, b in zip(D, rivals[best])]
            o[f"layer {l}"] = boot(g, lambda r: r[:, 0].mean())
            o[f"layer {l} margin"] = boot(g, lambda r: (r[:, 0] - r[:, 1]).mean())
        out[part] = o
    return out


def table(D, families, conds, hit, clean_ok=True):
    """One list per seed of per-scene arrays [questions x conditions]; ``hit(row, condition) -> bool``."""
    gs = []
    for d in D:
        sc = {}
        for r in d["edit"]:
            if "out" in r and r["family"] in families and (not clean_ok or np.argmax(r["out"]["clean"]) == 0):
                sc.setdefault(r["scene"], []).append([float(hit(r, c)) for c in conds])
        gs.append([np.array(v) for v in sc.values()])
    return gs


def share(D, families, cond, option):
    return boot(table(D, families, [cond], lambda r, c: np.argmax(r["out"][c]) == option), lambda r: r.mean())


def contrast(D, families, a, others, option, other_option=None):
    """share(a) - max(share(others)), paired by question. With ``other_option``: two options under the same edit."""
    if other_option is not None:
        g = table(D, families, [option, other_option], lambda r, o: np.argmax(r["out"][a]) == o)
        return boot(g, lambda r: r[:, 0].mean() - r[:, 1].mean())
    return boot(table(D, families, [a, *others], lambda r, c: np.argmax(r["out"][c]) == option), lambda r: r[:, 0].mean() - r[:, 1:].mean(0).max())


def edit_stats(D):
    out = {"clean": {f: boot(table(D, (f,), ["clean"], lambda r, c: np.argmax(r["out"][c]) == 0, False), lambda r: r.mean())
                     for f in ("act", "thing", "place", "season", "month")}}
    out["clean"]["combination"] = boot(table(D, COMB, ["clean"], lambda r, c: np.argmax(r["out"][c]) == 0, False), lambda r: r.mean())
    for name in ("place", "season"):
        out[f"ceiling {name}"] = boot([[np.array([[r["right"]]]) for r in d["edit"] if r.get("genuine") == name] for d in D], lambda r: r.mean())
    for c in D[0]["edit"][0]["out"]:
        if c != "clean":
            out[c] = {"place changes": share(D, ("place",), c, 1), "season changes": share(D, ("season", "month"), c, 1),
                      **{o: share(D, COMB, c, k) for o, k in OPT.items()}}
    return out


def criteria(D, R, E):
    ok, pt = [], {}
    add = lambda name, got, passed: ok.append((name, got, bool(passed)))
    add("gate    unedited combination accuracy >= 0.50 (chance 0.25)", fmt(E["clean"]["combination"]), E["clean"]["combination"][0] >= .50)
    for part, lo, mg in (("place", .85, .25), ("season", .90, .15)):
        r = R[part]
        add(f"READ    {part}: layers 12 and 30 >= {lo}, margin >= {mg}, interval > 0",
            f"{r['layer 12'][0]:.2f}, {r['layer 30'][0]:.2f}; margins {fmt(r['layer 12 margin'])}, {fmt(r['layer 30 margin'])}",
            all(r[f"layer {l}"][0] >= lo and r[f"layer {l} margin"][0] >= mg and r[f"layer {l} margin"][1] > 0 for l in (12, 30)))
    fam = {"place": ("place",), "season": ("season", "month")}
    for part, oth in (("place", "season"), ("season", "place")):
        e = E[f"{part}/clue"]
        m = contrast(D, fam[part], f"{part}/clue", [f"{part}/{c}" for c in CONTROLS], 1)
        add(f"PARTS   {part} edit: its answers change >= 0.70, other part's <= 0.20", f"{fmt(e[part + ' changes'])}, other {fmt(e[oth + ' changes'])}",
            e[part + " changes"][0] >= .70 and e[oth + " changes"][0] <= .20)
        add(f"PARTS   {part} edit: margin over best control >= 0.40, interval > 0.30", fmt(m), m[0] >= .40 and m[1] > .30)
    for part, lo, mg, ci in (("place", .40, .25, .10), ("season", .50, .30, .15)):
        k, c = OPT[GOAL[part]], f"{part}/clue"
        m = contrast(D, COMB, c, [f"{part}/{x}" for x in CONTROLS], k)
        w = contrast(D, COMB, c, None, k, OPT["C other"])
        add(f"COMBINE {part} edit: new combination >= {lo}, over control >= {mg}, interval > {ci}", f"{fmt(E[c][GOAL[part]])}, margin {fmt(m)}",
            E[c][GOAL[part]][0] >= lo and m[0] >= mg and m[1] > ci)
        add(f"COMBINE {part} edit: beats the same edit with the other part also changed", fmt(w), w[1] > 0)
    # the rival. One strength per part, whichever gives it more right combinations
    for part, oth in (("place", "season"), ("season", "place")):
        best = max((f"{part}/label", f"{part}/label2"), key=lambda c: E[c][GOAL[part]][0])
        pt[part] = {"rival": best, "own": contrast(D, fam[part], f"{part}/clue", [best], 1), "other": contrast(D, fam[oth], f"{part}/clue", [best], 1),
                    "combination": contrast(D, COMB, f"{part}/clue", [best], OPT[GOAL[part]])}
    g = []
    for d in D:      # both parts pooled: clue hits and label hits on the combination each edit aims at
        sc = {}
        for r in d["edit"]:
            if "out" in r and r["family"] in COMB and np.argmax(r["out"]["clean"]) == 0:
                for part in ("place", "season"):
                    sc.setdefault(r["scene"], []).append([float(np.argmax(r["out"][c]) == OPT[GOAL[part]]) for c in (f"{part}/clue", pt[part]["rival"])])
        g.append([np.array(v) for v in sc.values()])
    pooled = boot(g, lambda r: (r[:, 0] - r[:, 1]).mean())
    parts_ok = all(x[2] for x in ok)
    matches = all(pt[p]["own"][2] < .10 and pt[p]["combination"][2] < .10 and pt[p]["other"][0] > -.10 for p in pt)
    richer = pooled[1] > 0
    if not parts_ok:
        verdict = "NOT SHOWN: at least one criterion on separate parts failed"
    elif richer:
        verdict = "SCENE WITH PARTS: the parts are separate, and clues carry more than the bare words"
    elif matches:
        verdict = "JUST A LABEL, one for each part: the parts are separate, but the bare words do everything the clues do"
    else:
        verdict = "SEPARATE PARTS; whether they are richer than labels is unresolved"
    return ok, pt, pooled, verdict


def report(folder, model):
    D = load(folder, model)
    if not D:
        return None
    R, E = read_stats(D), edit_stats(D)
    print(f"\nH4  {model}  ({folder}): {len(D)} seeds")
    for part, r in R.items():
        print(f"  READ {part}:", {k: round(v, 2) for k, v in r["accuracy"].items()}, "| best baseline:", r["best baseline"],
              "" if r["untrained included"] else "(untrained missing)")
    print("  unedited accuracy:", {k: fmt(v) for k, v in E["clean"].items()})
    print("  genuine scenes of the target combination: place", fmt(E["ceiling place"]), " season", fmt(E["ceiling season"]))
    print(f"  {'edit':18s} {'place changes':20s} {'season changes':20s} combination: " + "  ".join(f"{o:18s}" for o in OPT))
    for c, e in E.items():
        if "/" in c:
            print(f"  {c:18s} {fmt(e['place changes']):20s} {fmt(e['season changes']):20s}              " + "  ".join(f"{fmt(e[o]):18s}" for o in OPT))
    ok, pt, pooled, verdict = criteria(D, R, E)
    for name, got, p in ok:
        print(f"  {'PASS' if p else 'FAIL'}  {name:78s} {got}")
    print("  LABEL   clue edit minus bare-word edit:", {p: {k: v if k == "rival" else fmt(v) for k, v in x.items()} for p, x in pt.items()}, "| combinations pooled", fmt(pooled))
    print("  H4 verdict:", verdict)
    return R, E, ok, pt, pooled, verdict


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/stage4")
    ap.add_argument("--model", default="qwen3-4b")
    a = ap.parse_args()
    report(a.folder, a.model)
