"""The main figure, and the verdicts, from one command:

    python -m hyperphantasia.figure            # from the saved rows in results/ (seconds)
    python -m hyperphantasia.figure --rerun    # everything from scratch: trains, downloads Qwen3-4B, hours on a CPU
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
PICTURE, WORDS, CLUES, CONTROL = "#257de0", "#f47230", "#00b894", "#b4b4b4"


def stage1(folder="results/stage1"):
    return [json.loads(p.read_text()) for p in sorted(Path(folder).glob("seed*.json"))]


def stage1_report(S, name="STAGE 1"):
    from .detect import verdict as V
    print(f"\n{name}: {len(S)} seeds")
    for arm in ("full", "isolated", "early"):
        r = [s[arm] for s in S]
        row = lambda f: " ".join(f"{f(x):.2f}" for x in r)
        print(f"  {arm:9s} comp5 {row(lambda x: x['behaviour']['comp5'])} | deep6 {row(lambda x: x['behaviour']['deep6'])} | "
              f"rank read-out {row(lambda x: x['representation']['trained'])} | follows rank swap {row(lambda x: x['causation']['rank']['follows_edit'])} | "
              f"{', '.join(x['verdict'] for x in r)}")
    get = lambda arm: [s[arm] for s in S]
    checks = [("S1 1  full net >= 0.90 on comp5 and deep6, 5/5 seeds", all(min(x["behaviour"]["comp5"], x["behaviour"]["deep6"]) >= V.COMPOSE_OK for x in get("full"))),
              ("S1 2  detector fires ('standing scene') on full, 5/5", all(x["verdict"] == "standing scene" for x in get("full"))),
              ("S1 3  'no imagination' on the isolated control, 5/5", all(x["verdict"] == "no imagination" for x in get("isolated"))),
              ("S1 4  never 'no imagination' on the undertrained net", all(x["verdict"] != "no imagination" for x in get("early")))]
    for name, ok in checks:
        print(f"  {'PASS' if ok and len(S) >= 5 else 'FAIL'}  {name}")


def draw(S, R, E, T, path):
    """T: {condition/answers: {option: (mean, lo, hi)}, condition/recall: {"D": ...}}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": SOFT,
                         "xtick.color": SOFT, "ytick.color": SOFT, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(2, 2, figsize=(11, 8.6), gridspec_kw={"hspace": 0.52, "wspace": 0.26})
    fig.subplots_adjust(left=0.07, right=0.975, top=0.85, bottom=0.075)
    fig.text(0.07, 0.965, "Editing what a language model pictures changes its answers, not its memory of the words", fontsize=14, weight="bold")
    fig.text(0.07, 0.935, "Qwen3-4B, text only. Places are never named in the text. 5 seeds, unseen places and clues, 95% intervals.", color=SOFT, fontsize=10)

    def title(a, letter, head, sub):
        a.text(0, 1.14, f"{letter}  {head}", transform=a.transAxes, fontsize=11, weight="bold")
        a.text(0, 1.055, sub, transform=a.transAxes, color=SOFT, fontsize=8.8)
        a.set_axisbelow(True)
        a.grid(axis="y", color=GRID, lw=0.8)
        a.tick_params(length=0)
        a.set_ylim(0, 1.04)
        a.set_yticks(np.linspace(0, 1, 6), [f"{x:.0%}" for x in np.linspace(0, 1, 6)])

    def bars(a, xs, vals, color, width=0.36, label=None, size=8.5):
        v = np.array([x[0] for x in vals])
        a.bar(xs, v, width, color=color, label=label, edgecolor="white", linewidth=1)
        a.errorbar(xs, v, yerr=[np.maximum(v - [x[1] for x in vals], 0), np.maximum([x[2] for x in vals] - v, 0)], fmt="none", ecolor=INK, elinewidth=1, capsize=0)
        for x, y, hi in zip(xs, v, [x[2] for x in vals]):
            a.text(x, max(y, hi) + 0.015, f"{y:.0%}", ha="center", va="bottom", fontsize=size)

    # A: the detector on nets with a known answer
    a = ax[0, 0]
    title(a, "A", "The detector works on nets with a known answer", "Small nets trained on yes/no answers only. Dots are seeds.")
    rows = [("answers 3-step\nquestions", lambda r: r["behaviour"]["deep6"]), ("hidden order\nread from inside", lambda r: r["representation"]["trained"]),
            ("answers follow\nan edited order", lambda r: r["causation"]["rank"]["follows_edit"])]
    for k, (_, f) in enumerate(rows):
        for dx, arm, c in ((-0.16, "full", PICTURE), (0.16, "isolated", CONTROL)):
            v = [f(s[arm]) for s in S]
            a.scatter(k + dx + np.linspace(-0.05, 0.05, len(v)), v, s=34, color=c, edgecolor="white", lw=1, zorder=3,
                      label=("must combine premises" if arm == "full" else "cannot combine premises") if k == 0 else None)
            a.text(k + dx, min(v) - 0.065 if np.mean(v) > 0.85 else max(v) + 0.03, f"{np.mean(v):.0%}", ha="center", fontsize=8.5)
    a.set_xticks(range(3), [r[0] for r in rows], color=INK)
    a.set_xlim(-0.5, 2.5)
    a.legend(frameon=False, loc="lower left", fontsize=8.5, handletextpad=0.2, bbox_to_anchor=(0, 0.02))

    # B: read
    a = ax[0, 1]
    title(a, "B", "The unstated place can be read from inside", "Share of scenes decoded correctly, before any question is asked")
    acc = R["accuracy"]
    ls = sorted(int(k.split()[1]) for k in acc if k.startswith("layer"))
    a.plot(ls, [acc[f"layer {l}"] for l in ls], color=PICTURE, lw=2, marker="o", ms=6, mec="white", mew=1)
    a.text(ls[-1], 1.0 - 0.10, "model's activations", ha="right", color=INK, fontsize=9)
    lines = [("word embeddings", acc["word embeddings"]), ("best bag of words / n-grams", max(acc[k] for k in ("bag of words", "tf-idf 1-2 grams", "character n-grams", "bag of words, whole text"))), ("chance", 1 / 6)]
    if "untrained network" in acc:
        lines.append(("same network, untrained", acc["untrained network"]))
    last = -1
    for n, v in sorted(lines, key=lambda z: z[1]):
        a.axhline(v, color=CONTROL, lw=1.5, ls=(0, (4, 3)) if n == "chance" else "-")
        y = max(v + 0.012, last + 0.055)
        a.text(ls[-1], y, f"{n} {v:.0%}", ha="right", va="bottom", color=SOFT, fontsize=8.5)
        last = y
    a.axvspan(8, 14, color=PICTURE, alpha=0.08, lw=0)
    a.text(11, 0.03, "edited\nlayers", ha="center", color=SOFT, fontsize=8)
    a.set_xlabel("layer")

    # C: edit
    a = ax[1, 0]
    title(a, "C", "Edit the picture and the answers change to match", "Share of answers that switch to a place the text never mentions")
    groups = [("questions about\nthis person", "untouched questions"), ("questions about the\nother person", "other person"), ("which word did\nyou read?", "word memory")]
    w = 0.25
    for j, (c, color, lab) in enumerate((("edit", PICTURE, "picture edited"), ("shuffled", CONTROL, "shuffled labels, same size"), ("random", "#d9d9d9", "random direction, same size"))):
        bars(a, np.arange(3) + (j - 1) * w, [E[g][c] for _, g in groups], color, w, lab)
    a.set_xticks(range(3), [g[0] for g in groups], color=INK)
    a.legend(frameon=False, fontsize=8.5, loc="upper right")

    # D: picture against words
    a = ax[1, 1]
    title(a, "D", "When the picture and its own words disagree", "What later answers describe. In brackets: still recalls the word it said")
    conds = [("nothing\nedited", "conflict"), ("clues only,\nwords untouched", "repaint_clues_only"), ("clues and words", "repaint"), ("same size,\nrandom direction", "repaint_random")]
    conds = [c for c in conds if f"{c[1]}/answers" in T]
    for j, (o, color, lab) in enumerate((("A", CLUES, "A: the clues it read"), ("C", PICTURE, "C: the edited picture"), ("D", WORDS, "D: what it said"))):
        bars(a, np.arange(len(conds)) + (j - 1) * w, [T[f"{c}/answers"][o] for _, c in conds], color, w, lab, 7.8)
    a.set_xticks(range(len(conds)), [f"{n}" + "\n" * (2 - n.count("\n")) + f"(recall {T[c + '/recall']['D'][0]:.0%})" for n, c in conds], color=INK, fontsize=8)
    a.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=3, columnspacing=1, handlelength=1.2, bbox_to_anchor=(-0.01, 1.035))
    a.set_ylim(0, 1.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white")
    print(f"\nfigure: {path}")


def rerun(py=sys.executable):
    go = lambda *a: subprocess.run([py, "-m", *a], check=True)
    go("hyperphantasia.detect.stage1", "--shuffles", "1")
    go("hyperphantasia.detect.stage1", "--seeds", "6", "7", "8", "9", "10", "--out", "results/stage1b")
    for s in range(1, 6):
        go("hyperphantasia.llm.stage2", "--name", "qwen3-4b", "--seed", str(s))
        go("hyperphantasia.llm.stage2", "--name", "qwen3-4b", "--seed", str(s), "--random-init")
    for s in range(6, 11):
        go("hyperphantasia.llm.stage2", "--name", "qwen3-4b", "--seed", str(s), "--parts", "3B", "--out", "results/stage3b")
    for s in range(1, 4):
        go("hyperphantasia.llm.stage2", "--model", "HuggingFaceTB/SmolLM3-3B", "--name", "smollm3-3b", "--seed", str(s))
        go("hyperphantasia.llm.stage2", "--model", "HuggingFaceTB/SmolLM3-3B", "--name", "smollm3-3b", "--seed", str(s), "--random-init")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m hyperphantasia.figure")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--out", default="results/main_figure.png")
    a = ap.parse_args(argv)
    if a.rerun:
        rerun()
    from .llm import analysis
    stage1_report(stage1(), "STAGE 1, H1 as first committed")
    S = stage1("results/stage1b")
    stage1_report(S, "STAGE 1, H1b: repaired control, fresh seeds")
    print("\nSTAGES 2 AND 3A")
    R, E, T = analysis.main([])
    B = analysis.report3b()
    if B:          # the panel shows 3B, over all its scenes: no scene is left out of the picture
        T = analysis.stage3_stats(analysis.load("results/stage3b", "qwen3-4b"))
    print("\nREPLICATION, nothing tuned")
    if analysis.load("results/stage2", "smollm3-3b"):
        analysis.main(["--model", "smollm3-3b"])
    draw(S or stage1(), R, E, T, Path(a.out))


if __name__ == "__main__":
    main()
