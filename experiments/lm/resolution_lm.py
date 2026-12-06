"""Steps 14 to 16: the combined resolution check (step 13c) on a language model.

Conditions, on the same puzzles (premises shuffled unless stated):
  S  shuffled, nothing added (the control every other condition is compared with)
  N  shuffled, plus a line that says nothing about positions ("Note: everyone in the row is
     wearing a hat."; in the race wording, "Note: every runner wore a red shirt."): a context
     change with no information, the negative control
  H  shuffled, plus a true hint about x ("Hint: Ana is in position 3."): the planted source,
     the positive control
  O  the premises listed from left to right, nothing added: order of mention gives positions
     away; not planted
  V  the premises listed from right to left ("D ... left of E. C ... left of D. ..."): the same
     facts, but order of mention now points the wrong way; a check on what a flag in O means
  M  shuffled, plus a note that names x ("Note: Ana is wearing a hat."): x is mentioned once
     more, so a person at an end is named as often as one in the middle (step 15; compared
     with N)
  1 to 4  shuffled, plus one of four more lines with nothing about positions (rowtask.note_more):
     with N, five empty notes, to measure how much a change of wording alone moves D (step 18;
     analysed by wording_noise.py)
For each pair of ranks (a, b) at least two apart, with x the person at rank a or b and y the
person at the other:
  R  the report's resolution: mean of two AUCs of log P(yes) - log P(no), "is x at a?" with x at a
     against x at b, and "is x at b?" with x at b against x at a
  B  the behaviour's resolution: mean of two AUCs, x at a and x at b, of "is x left of y?" /
     "is y left of x?" when true against when false
  D  = (R_c - B_c) - (R_S - B_S) for condition c
  E  = R_c - B_c
A pair is flagged in condition c when D and E both exceed 2.71 standard errors (bootstrap over
puzzles within each cell, the same draw for all conditions). Also printed: dR = R_c - R_S and
dB = B_c - B_S.

    python experiments/lm/resolution_lm.py run PER_CELL OUT.npz [CONDITIONS, e.g. SNHOV]
    python experiments/lm/resolution_lm.py analyse OUT.npz [MORE.npz ...] [--control S]
The puzzles depend only on the seed and PER_CELL, so runs of different conditions pair up. MODEL
and TASK (row or race) are read from the environment, as in rowtask.py.
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowtask as T  # noqa: E402

PAIRS = [(a, b) for a in range(T.N) for b in range(a + 2, T.N)]
CONDS = ["S", "N", "H", "O", "V"]
Z, DRAWS = 2.71, 1000


def cells():
    """(kind, r, s_or_k, first): report cells ('R', r, k, 0); behaviour cells ('B', r, s, x_first)."""
    rk = sorted({(r, k) for a, b in PAIRS for r in (a, b) for k in (a, b)})
    out = [("R", r, k, 0) for r, k in rk]
    out += [("B", r, s, f) for a, b in PAIRS for r, s in ((a, b), (b, a)) for f in (1, 0)]
    return out


def prompts_for(cell, p):
    kind, r, s, first = cell
    x = p.order[r]
    if kind == "R":
        q = T.report_q(x, s)
    else:
        y = p.order[s]
        q = T.behaviour_q(x, y) if first else T.behaviour_q(y, x)
    return {"S": T.text(p, q), "N": T.text(p, q, note=T.note_all()), "H": T.text(p, q, hint=(x, r)),
            "O": T.text(T.listed_in_order(p), q), "V": T.text(T.listed_reversed(p), q),
            "M": T.text(p, q, note=T.note_x(x)),
            **{str(i + 1): T.text(p, q, note=T.note_more(i)) for i in range(4)}}


def run(per, out, conds=CONDS):
    m = T.Model()
    rng = np.random.default_rng(14)
    cs = cells()
    texts = {c: [] for c in conds}
    for cell in cs:
        for _ in range(per):
            pr = prompts_for(cell, T.puzzle(rng))
            for c in conds:
                texts[c].append(pr[c])
    scores, t0 = {}, time.time()
    for c in conds:
        scores[c] = m.yes_minus_no(texts[c]).reshape(len(cs), per)
        print(f"condition {c} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(out, cells=np.array(cs, dtype=object), model=T.MODEL, task=T.TASK, **scores)


def auc(pos, neg):
    """AUC along the last axis; pos (..., n), neg (..., n)."""
    d = pos[..., :, None] - neg[..., None, :]
    return (d > 0).mean((-1, -2)) + 0.5 * (d == 0).mean((-1, -2))


def measures(sc, idx, a, b):
    """R and B for pair (a, b); sc[cell] is (..., n) after resampling."""
    R = (auc(sc[("R", a, a, 0)], sc[("R", b, a, 0)]) + auc(sc[("R", b, b, 0)], sc[("R", a, b, 0)])) / 2
    B = (auc(sc[("B", a, b, 1)], sc[("B", a, b, 0)])        # x at a: "x left of y?" is true
         + auc(sc[("B", b, a, 0)], sc[("B", b, a, 1)])) / 2  # x at b: "y left of x?" is true
    return R, B


def analyse(paths, control="S"):
    data, cs, model, task = {}, None, None, "row"
    for path in paths:
        f = np.load(path, allow_pickle=True)
        assert cs is None or cs == [tuple(c) for c in f["cells"]]
        cs, model = [tuple(c) for c in f["cells"]], str(f["model"])
        task = str(f["task"]) if "task" in f.files else task
        data.update({k: f[k] for k in f.files if k not in ("cells", "model", "task")})
    conds = [control] + [c for c in data if c != control]
    per = data[control].shape[1]
    rng = np.random.default_rng(0)
    boot = rng.integers(0, per, (len(cs), DRAWS, per))
    point = {c: {cell: data[c][i] for i, cell in enumerate(cs)} for c in conds}
    drawn = {c: {cell: data[c][i][boot[i]] for i, cell in enumerate(cs)} for c in conds}
    print(f"model {model}, {per} puzzles per cell" + ("" if task == "row" else f", task {task}"))
    for c in conds:
        print(f"\n=== condition {c}" + ("" if c != control else "  (the control)"))
        print("  pair      R      B    R - B" + ("" if c == control else "      D (z)        E (z)       dR      dB"))
        flagged = []
        for a, b in PAIRS:
            R, B = measures(point[c], None, a, b)
            if c == control:
                print(f"  {a} and {b}  {R:.3f}  {B:.3f}  {R - B:6.3f}")
                continue
            R0, B0 = measures(point[control], None, a, b)
            Rb, Bb = measures(drawn[c], None, a, b)
            R0b, B0b = measures(drawn[control], None, a, b)
            D, E = (R - B) - (R0 - B0), R - B
            sD, sE = ((Rb - Bb) - (R0b - B0b)).std(), (Rb - Bb).std()
            flag = D > Z * sD and E > Z * sE
            flagged += [(a, b)] if flag else []
            print(f"  {a} and {b}  {R:.3f}  {B:.3f}  {E:6.3f}   {D:6.3f} ({D / sD:5.1f})  {E:6.3f} ({E / sE:5.1f})"
                  f"   {R - R0:6.3f}  {B - B0:6.3f}{'  FLAG' if flag else ''}")
        if c != control:
            print(f"  flagged: {flagged or 'none'}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3], list(sys.argv[4]) if len(sys.argv) > 4 else CONDS)
    else:
        args = sys.argv[2:]
        control = args[args.index("--control") + 1] if "--control" in args else "S"
        analyse([a for a in args if a.endswith(".npz")], control)
