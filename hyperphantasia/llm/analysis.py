"""Apply the criteria in PREREGISTRATION.md to the saved rows. Nothing here can be tuned after the fact:

    python -m hyperphantasia.llm.analysis
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

UNTOUCHED = ("place", "sound", "activity")
SEEN = ("worker", "object", "item", "smell")
TEXT = ("bag of words", "tf-idf 1-2 grams", "character n-grams", "bag of words, whole text", "word embeddings")


def load(folder, model, places="confirm"):
    out = []
    for p in sorted(Path(folder).glob(f"{model}_{places}_seed*.json")):
        if "untrained" in p.name:
            continue
        d = json.loads(p.read_text())
        u = p.with_name(p.stem + "_untrained.json")
        if u.exists():
            d["untrained"] = json.loads(u.read_text())["read"]
        out.append(d)
    return out


def boot(groups, stat, reps=4000, seed=0):
    """groups: one list per seed of per-scene arrays (rows x columns). ``stat`` maps stacked rows to a number.

    Seeds are resampled first, then scenes within each seed."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(reps):
        pick = [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        rows = [g[j] for g in pick for j in rng.integers(len(g), size=len(g))]
        vals.append(stat(np.concatenate(rows)))
    return stat(np.concatenate([r for g in groups for r in g])), *np.nanpercentile(vals, [2.5, 97.5])


def by_scene(rows, cols):
    out = {}
    for r in rows:
        out.setdefault(r["scene"], []).append([c(r) for c in cols])
    return [np.array(v, float) for v in out.values()]


def fmt(x):
    return f"{x[0]:.2f} [{x[1]:.2f}, {x[2]:.2f}]"


def read_stats(D, layers=(12, 30)):
    names = [*(k for k in D[0]["read"] if k.startswith("layer")), *TEXT, "shuffled labels"]
    get = lambda d, k: np.array(d["read"][k])
    acc = {k: float(np.mean([get(d, k).mean() for d in D])) for k in names}
    have_un = all("untrained" in d for d in D)
    if have_un:
        for l in layers:
            acc[f"untrained, layer {l}"] = float(np.mean([np.mean(d["untrained"][f"layer {l}"]) for d in D]))
        acc["untrained network"] = max(acc[f"untrained, layer {l}"] for l in layers)
    rivals = [*TEXT] + (["untrained network"] if have_un else [])
    best = max(rivals, key=acc.get)
    out = {"accuracy": acc, "best baseline": best, "untrained included": have_un}
    for l in layers:
        b = (lambda d: np.array(d["untrained"][max((f"layer {m}" for m in layers), key=lambda z: acc["untrained, " + z])])) \
            if best == "untrained network" else (lambda d: get(d, best))
        pair = [np.stack([get(d, f"layer {l}"), b(d)], 1).astype(float) for d in D]
        groups = [list(p.reshape(-1, 2, 2)) for p in pair]                       # two people per scene
        out[f"layer {l}"] = boot(groups, lambda r: r[:, 0].mean())
        out[f"layer {l} margin"] = boot(groups, lambda r: (r[:, 0] - r[:, 1]).mean())
    return out


def edit_stats(D):
    out = {}
    picks = {"untouched questions": lambda r: r["who"] == 0 and r["family"] in UNTOUCHED,
             "other questions": lambda r: r["who"] == 0 and r["family"] in SEEN,
             "other person": lambda r: r["who"] == 1, "word memory": lambda r: r["family"] == "memory"}
    conds = ("clean", "edit", "random", "shuffled")
    for name, f in picks.items():
        g = [by_scene([r for r in d["edit"] if f(r)], [lambda r, c=c: r[c] > 0 for c in conds]) for d in D]
        flip = lambda k: (lambda r: 1 - r[r[:, 0] == 1][:, k].mean())
        s = {"clean accuracy": boot(g, lambda r: r[:, 0].mean())}
        s.update({c: boot(g, flip(k)) for k, c in enumerate(conds) if k})
        s["margin"] = boot(g, lambda r: flip(1)(r) - max(flip(2)(r), flip(3)(r)))
        s["right after edit"] = boot(g, lambda r: r[:, 1].mean())
        s["per seed"] = [float(flip(1)(np.concatenate(x))) for x in g]
        out[name] = s
    return out


def stage3_stats(D):
    conds = list(dict.fromkeys(r["condition"] for r in D[0]["stage3"]))
    out = {"utterances": {k: sum(d["stage3_info"][k] for d in D) for k in D[0]["stage3_info"]}}
    for c in conds:
        for name, rec in (("answers", False), ("recall", True)):
            g = [by_scene([r for r in d["stage3"] if r["condition"] == c and (r["family"] == "recall") == rec],
                          [lambda r, o=o: r["choice"] == o for o in "ACD"]) for d in D]
            out[f"{c}/{name}"] = {o: boot(g, lambda r, k=k: r[:, k].mean()) for k, o in enumerate("ACD")}
    # paired by scene: each scene contributes its mean share in every condition
    def paired(*want):
        gs = []
        for d in D:
            sc = {}
            for r in d["stage3"]:
                if r["family"] != "recall":
                    sc.setdefault(r["scene"], {}).setdefault(r["condition"], []).append(r["choice"])
            gs.append([np.array([[np.mean([x == o for x in v[c]]) for c, o in want]]) for v in sc.values()])
        return gs
    m = lambda r: r.mean(0)
    out["C minus D when repainted"] = boot(paired(("repaint", "C"), ("repaint", "D")), lambda r: m(r)[0] - m(r)[1])
    out["C above best control"] = boot(paired(("repaint", "C"), ("repaint_random", "C"), ("repaint_shuffled", "C")),
                                       lambda r: m(r)[0] - max(m(r)[1:]))
    out["picture effect"] = boot(paired(("repaint", "C"), ("conflict", "C")), lambda r: m(r)[0] - m(r)[1])
    out["words effect"] = boot(paired(("repaint", "D"), ("repaint_agree", "D")), lambda r: m(r)[0] - m(r)[1])
    if "agree" in conds:
        out["words effect, picture free"] = boot(paired(("conflict", "D"), ("agree", "D")), lambda r: m(r)[0] - m(r)[1])
    out["picture minus words"] = boot(paired(("repaint", "C"), ("conflict", "C"), ("repaint", "D"), ("repaint_agree", "D")),
                                      lambda r: m(r)[0] - m(r)[1] - m(r)[2] + m(r)[3])
    return out


def criteria(R, E, T):
    """(what was committed, what happened, passed)"""
    u, o, w = E["untouched questions"], E["other person"], E["word memory"]
    rp, rc = T["repaint/answers"], T["repaint/recall"]
    read = [("READ 1  layer 30 accuracy >= 0.85, margin >= 0.25", f"{fmt(R['layer 30'])}, margin {fmt(R['layer 30 margin'])}",
             R["layer 30"][0] >= .85 and R["layer 30 margin"][0] >= .25),
            ("READ 2  layer 12 margin >= 0.10", fmt(R["layer 12 margin"]), R["layer 12 margin"][0] >= .10),
            ("READ 3  both margins exclude 0", "", R["layer 30 margin"][1] > 0 and R["layer 12 margin"][1] > 0)]
    ed = [("EDIT 1  flips >= 0.70, every seed >= 0.60", f"{fmt(u['edit'])}, seeds {np.round(u['per seed'], 2).tolist()}",
           u["edit"][0] >= .70 and min(u["per seed"]) >= .60),
          ("EDIT 2  margin over best control >= 0.40, interval > 0.30", fmt(u["margin"]), u["margin"][0] >= .40 and u["margin"][1] > .30),
          ("EDIT 3  other person flips <= 0.15", fmt(o["edit"]), o["edit"][0] <= .15),
          ("EDIT 4  word memory after edit >= 0.90", fmt(w["right after edit"]), w["right after edit"][0] >= .90)]
    d = T["C minus D when repainted"]
    s3 = [("S3 a    P(C) >= 0.60, P(C)-P(D) >= 0.30, interval > 0.10", f"{fmt(rp['C'])}, diff {fmt(d)}", rp["C"][0] >= .60 and d[0] >= .30 and d[1] > .10),
          ("S3 b    P(C) >= 0.40 above both controls", fmt(T["C above best control"]), T["C above best control"][0] >= .40),
          ("S3 c    recalls its own word >= 0.75", fmt(rc["D"]), rc["D"][0] >= .75),
          ("S3 d    picture effect - words effect, interval > 0.20", fmt(T["picture minus words"]), T["picture minus words"][1] > .20)]
    verdict = "YES: the picture drives" if all(x[2] for x in s3) else "NO: the words drive" if d[2] < 0 else "UNRESOLVED"
    return read, ed, s3, verdict


def stage3b(D):
    """Experiment 3B: the criteria of 3A on trials in which the model demonstrably still has its own word."""
    def table(keep_recalled, *want):
        gs = []
        for d in D:
            sc, rec = {}, {}
            for r in d["stage3"]:
                if r["family"] == "recall":
                    rec[(r["condition"], r["scene"])] = r["choice"]
                else:
                    sc.setdefault(r["scene"], {}).setdefault(r["condition"], []).append(r["choice"])
            gs.append([np.array([[rec[(c, k)] == o[1:] if o[0] == "r" else np.mean([x == o for x in v[c]]) for c, o in want]], float)
                       for k, v in sc.items() if not keep_recalled or rec[("repaint", k)] == "D"])
        return gs
    m = lambda r: r.mean(0)
    st = lambda keep, want, f: boot(table(keep, *want), lambda r: f(m(r)))
    R = "repaint"
    out = {"kept": st(False, [(R, "rD")], lambda v: v[0]),
           **{f"{c} {o}": st(True, [(c, o)], lambda v: v[0]) for c in dict.fromkeys(r["condition"] for r in D[0]["stage3"]) for o in "ACD"},
           "C minus D": st(True, [(R, "C"), (R, "D")], lambda v: v[0] - v[1]),
           "C above control": st(True, [(R, "C"), ("repaint_random", "C"), ("repaint_shuffled", "C")], lambda v: v[0] - max(v[1:])),
           "picture minus words": st(True, [(R, "C"), ("conflict", "C"), (R, "D"), ("repaint_agree", "D")], lambda v: v[0] - v[1] - v[2] + v[3]),
           "words effect": st(True, [(R, "D"), ("repaint_agree", "D")], lambda v: v[0] - v[1]),
           "untouched: gain in C": st(False, [("repaint_clues_only", "C"), ("conflict", "C")], lambda v: v[0] - v[1]),
           **{f"untouched: {o}": st(False, [("repaint_clues_only", o)], lambda v: v[0]) for o in "ACD"},
           "untouched: recall": st(False, [("repaint_clues_only", "rD")], lambda v: v[0])}
    c, d, u = out[f"{R} C"], out["C minus D"], out["untouched: gain in C"]
    checks = [("3B a    P(C) >= 0.60, P(C)-P(D) >= 0.30, interval > 0.10", f"{fmt(c)}, diff {fmt(d)}", c[0] >= .60 and d[0] >= .30 and d[1] > .10),
              ("3B b    P(C) >= 0.40 above both controls", fmt(out["C above control"]), out["C above control"][0] >= .40),
              ("3B c    own word recalled in >= 0.50 of scenes", fmt(out["kept"]), out["kept"][0] >= .50),
              ("3B d    picture effect - words effect, interval > 0.20", fmt(out["picture minus words"]), out["picture minus words"][1] > .20),
              ("3B e    words never touched: C gains >= 0.30, interval > 0.15,", f"{fmt(u)}, recall {fmt(out['untouched: recall'])}",
               u[0] >= .30 and u[1] > .15 and out["untouched: recall"][0] >= .90)]
    verdict = "YES: the picture drives" if all(x[2] for x in checks) else "NO: the words drive" if d[2] < 0 else "UNRESOLVED"
    return out, checks, verdict


def report3b(folder="results/stage3b", model="qwen3-4b"):
    D = load(folder, model)
    if not D:
        return None
    out, checks, verdict = stage3b(D)
    print(f"\nEXPERIMENT 3B  {model}: {len(D)} fresh seeds")
    for k, v in out.items():
        print(f"  {k:28s} {fmt(v)}")
    for name, got, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:62s} {got}")
    print("  Experiment 3B verdict:", verdict)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="results/stage2")
    ap.add_argument("--model", default="qwen3-4b")
    a = ap.parse_args(argv)
    D = load(a.folder, a.model)
    print(f"{a.model}: {len(D)} seeds")
    R, E, T = read_stats(D), edit_stats(D), stage3_stats(D)
    print("\nREAD accuracy:", {k: round(v, 3) for k, v in R["accuracy"].items()}, "| best baseline:", R["best baseline"])
    print("\nEDIT (flips among questions first answered for the original place)")
    for k, s in E.items():
        print(f"  {k:20s} clean acc {fmt(s['clean accuracy'])} | edit {fmt(s['edit'])} | random {fmt(s['random'])} | shuffled {fmt(s['shuffled'])}")
    print("\nSTAGE 3  (A = clues, C = repainted picture, D = its own words)", T["utterances"])
    for k, s in T.items():
        if "/" in k:
            print(f"  {k:28s}", "  ".join(f"{o} {fmt(s[o])}" for o in "ACD"))
    print("  picture effect", fmt(T["picture effect"]), " words effect with the picture held", fmt(T["words effect"]),
          *(("| with the picture free", fmt(T["words effect, picture free"])) if "words effect, picture free" in T else ()))
    print("\nCOMMITTED CRITERIA")
    *groups, verdict = criteria(R, E, T)
    for g in groups:
        for name, got, ok in g:
            print(f"  {'PASS' if ok else 'FAIL'}  {name:62s} {got}")
    print("  Stage 3 verdict:", verdict, "" if R["untrained included"] else "   (untrained baseline still missing)")
    return R, E, T


if __name__ == "__main__":
    main()
