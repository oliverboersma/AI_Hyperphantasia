"""Where could the Stage 2 and 3 averages be hiding something? Exploratory cuts of the saved rows.

    python -m hyperphantasia.llm.breakdown
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .analysis import load


def share(rows, o="C"):
    return float(np.mean([r["choice"] == o for r in rows])) if rows else float("nan")


def line(name, rows):
    print(f"  {name:34s} A {share(rows, 'A'):.2f}  C {share(rows, 'C'):.2f}  D {share(rows, 'D'):.2f}   n={len(rows)}")


def stage2(D):
    rows = [dict(r, seed=d["seed"]) for d in D for r in d["edit"]]
    own = [r for r in rows if r["who"] == 0 and r["family"] != "memory" and r["clean"] > 0]
    print("\nEDIT, share of answers that flip to the edited place")
    for key in ("family", *(k for k in ("place", "to", "from") if k in own[0])):
        cut = defaultdict(list)
        for r in own:
            cut[str(r[key])].append(r["edit"] < 0)
        print(f"  by {key}: ", "  ".join(f"{k} {np.mean(v):.2f} (n={len(v)})" for k, v in sorted(cut.items())))


def stage3(D):
    rows, recall = [], {}
    for d in D:
        for r in d["stage3"]:
            r = dict(r, seed=d["seed"])
            if r["family"] == "recall":
                recall[(d["seed"], r["scene"], r["condition"])] = r["choice"]
            else:
                rows.append(r)
    kept = lambda r, c="repaint": recall[(r["seed"], r["scene"], c)] == "D"
    R = [r for r in rows if r["condition"] == "repaint"]
    U = [r for r in rows if r["condition"] == "repaint_clues_only"]
    print("\nSTAGE 3, clues and words edited to C")
    line("every scene, no selection", R)
    line("still recalls its word D", [r for r in R if kept(r)])
    line("no longer recalls D", [r for r in R if not kept(r)])
    for name, S in (("clues and words edited, recalls D", [r for r in R if kept(r)]), ("clues only, recalls D", [r for r in U if kept(r, "repaint_clues_only")])):
        print(f"\n{name}")
        for f in sorted({r["family"] for r in S}):
            line(f"family {f}", [r for r in S if r["family"] == f])
        for k, what in (("C", "edited to"), ("D", "said"), ("A", "clues")):
            for p in sorted({r["place"][k] for r in S}):
                line(f"{what} {p}", [r for r in S if r["place"][k] == p])


def main():
    stage2(load("results/stage2", "qwen3-4b"))
    D = load("results/stage3b", "qwen3-4b")
    if D:
        stage3(D)


if __name__ == "__main__":
    main()
