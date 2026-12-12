"""Step 18 of docs/REVIEW_PLAN.md: a term for wording in the combined rule's threshold on D.

Step 16 found that a note with nothing about positions moved D = (R_c - B_c) - (R_S - B_S) by more
than 2.71 bootstrap standard errors on half the pairs in two of three runs. The bootstrap resamples
puzzles, so it leaves out how much the model's answers move with wording alone. Here five empty
notes (N and 1 to 4, resolution_lm.py) measure that.

  sigma_w  the root mean square of D over the empty notes and the six pairs (around zero; it
           includes each note's own puzzle noise, so it is on the large side)
  D flags  D > 2.71 * sqrt(SE_D^2 + sigma_w^2), SE_D the bootstrap standard error as in
           resolution_lm.py (same draws)
Each empty note is judged with sigma_w from the other four (leave one out); H, O and V with
sigma_w from all five. Also printed: the combined rule with this threshold on D (E as before), and
the step 16 rule for comparison.

Part 4 is step 18b (exploratory, added after seeing the Phi and race runs, where every empty note
moved D the same way on most pairs): the control is the mean of the empty notes, not S.
  D'  = (R_c - B_c) - mean over the control notes of (R_j - B_j)
  s'  = the spread of the control notes around their mean: sqrt(mean over pairs of the variance
        across notes, ddof 1), times sqrt(1 + 1/K) for a new note against the mean of K
  flag when D' > 2.71 * sqrt(SE_D'^2 + s'^2), SE_D' from the same bootstrap draws
Each empty note is judged against the other four; H, O and V against all five.

    python experiments/lm/wording_noise.py MAIN.npz NOTES.npz
MAIN.npz holds S, N, H, O and V; NOTES.npz holds 1 to 4, on the same puzzles and model.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolution_lm as RL  # noqa: E402

NOTES = ["N", "1", "2", "3", "4"]
TESTED = ["H", "O", "V"]
Z = RL.Z


def load(paths):
    data, cs, model, task = {}, None, None, "row"
    for path in paths:
        f = np.load(path, allow_pickle=True)
        c = [tuple(x) for x in f["cells"]]
        assert cs is None or cs == c
        assert model is None or model == str(f["model"]), (model, str(f["model"]))
        cs, model = c, str(f["model"])
        task = str(f["task"]) if "task" in f.files else task
        data.update({k: f[k] for k in f.files if k not in ("cells", "model", "task")})
    return data, cs, model, task


def stats(data, cs):
    """{(condition, pair): (D, SE_D, E, SE_E)}, with the bootstrap of resolution_lm.analyse."""
    per = data["S"].shape[1]
    boot = np.random.default_rng(0).integers(0, per, (len(cs), RL.DRAWS, per))
    conds = [c for c in NOTES + TESTED if c in data]
    point = {c: {cell: data[c][i] for i, cell in enumerate(cs)} for c in conds + ["S"]}
    drawn = {c: {cell: data[c][i][boot[i]] for i, cell in enumerate(cs)} for c in conds + ["S"]}
    out = {}
    for a, b in RL.PAIRS:
        R0, B0 = RL.measures(point["S"], None, a, b)
        R0b, B0b = RL.measures(drawn["S"], None, a, b)
        for c in conds:
            R, B = RL.measures(point[c], None, a, b)
            Rb, Bb = RL.measures(drawn[c], None, a, b)
            out[(c, (a, b))] = ((R - B) - (R0 - B0), ((Rb - Bb) - (R0b - B0b)).std(), R - B, (Rb - Bb).std())
    return out


def gaps(data, cs):
    """R - B per condition and pair: the point value and its bootstrap draws (same draws as above)."""
    per = data["S"].shape[1]
    boot = np.random.default_rng(0).integers(0, per, (len(cs), RL.DRAWS, per))
    conds = [c for c in NOTES + TESTED if c in data]
    g, gb = {}, {}
    for c in conds:
        point = {cell: data[c][i] for i, cell in enumerate(cs)}
        drawn = {cell: data[c][i][boot[i]] for i, cell in enumerate(cs)}
        for p in RL.PAIRS:
            R, B = RL.measures(point, None, *p)
            Rb, Bb = RL.measures(drawn, None, *p)
            g[(c, p)], gb[(c, p)] = R - B, Rb - Bb
    return g, gb


def against_notes(g, gb, c, ctrl):
    """Per pair: D' against the mean of the notes in ctrl, its bootstrap SE, and the threshold."""
    k = len(ctrl)
    s2 = np.mean([np.var([g[(j, p)] for j in ctrl], ddof=1) for p in RL.PAIRS]) * (1 + 1 / k)
    out = {}
    for p in RL.PAIRS:
        D = g[(c, p)] - np.mean([g[(j, p)] for j in ctrl])
        se = (gb[(c, p)] - np.mean([gb[(j, p)] for j in ctrl], axis=0)).std()
        out[p] = (D, se, Z * np.sqrt(se ** 2 + s2))
    return out, float(np.sqrt(s2))


def sigma_w(st, notes):
    return float(np.sqrt(np.mean([st[(j, p)][0] ** 2 for j in notes for p in RL.PAIRS])))


def main(paths):
    data, cs, model, task = load(paths)
    st = stats(data, cs)
    print(f"model {model}, {data['S'].shape[1]} puzzles per cell, task {task}")

    print("\n1. The empty notes: D (z from the bootstrap alone)")
    print("  note " + "".join(f"{f'{a} and {b}':>16}" for a, b in RL.PAIRS) + "   rms D  |z|>2.71")
    for j in NOTES:
        vals = [st[(j, p)] for p in RL.PAIRS]
        cells = "".join(f"{D:8.3f} ({D / s:5.1f})" for D, s, _, _ in vals)
        rms = np.sqrt(np.mean([v[0] ** 2 for v in vals]))
        print(f"  {j:<4} {cells}   {rms:.3f}  {sum(abs(D / s) > Z for D, s, _, _ in vals)}")
    sw = sigma_w(st, NOTES)
    loo = {j: sigma_w(st, [k for k in NOTES if k != j]) for j in NOTES}
    print(f"\n  sigma_w from all five notes: {sw:.3f}; leaving one out: "
          + ", ".join(f"{j} {v:.3f}" for j, v in loo.items()))

    print("\n2. Each empty note against the other four: D alone with the wording term")
    false = 0
    for j in NOTES:
        fl = [p for p in RL.PAIRS if st[(j, p)][0] > Z * np.hypot(st[(j, p)][1], loo[j])]
        false += len(fl)
        print(f"  {j:<4} flagged: {fl or 'none'}")
    print(f"  in all: {false} of {len(NOTES) * len(RL.PAIRS)}")

    print("\n3. H, O and V, sigma_w from all five notes")
    print("  cond pair      D   threshold (old)   E (z)     D alone  combined  step 16 rule")
    for c in TESTED:
        for p in RL.PAIRS:
            D, sD, E, sE = st[(c, p)]
            thr = Z * np.hypot(sD, sw)
            d_new, e_ok = D > thr, E > Z * sE
            old = D > Z * sD and e_ok
            with np.errstate(divide="ignore", invalid="ignore"):
                ez = E / sE
            print(f"  {c:<4} {p[0]} and {p[1]}  {D:6.3f}   {thr:.3f} ({Z * sD:.3f})   {E:6.3f} ({ez:5.1f})"
                  f"   {'FLAG' if d_new else '    '}      {'FLAG' if d_new and e_ok else '    '}"
                  f"      {'FLAG' if old else ''}")

    print("\n4. (Step 18b, exploratory) The control is the mean of the empty notes")
    g, gb = gaps(data, cs)
    false = 0
    for j in NOTES:
        res, sp = against_notes(g, gb, j, [k for k in NOTES if k != j])
        fl = [p for p, (D, se, thr) in res.items() if D > thr]
        false += len(fl)
        print(f"  {j:<4} spread of the other four {sp:.3f}; D' " +
              " ".join(f"{D:6.3f}" for D, _, _ in res.values()) + f"   flagged: {fl or 'none'}")
    print(f"  empty notes flagged in all: {false} of {len(NOTES) * len(RL.PAIRS)}")
    print("  cond pair      D'   threshold   E (z)     D' alone  combined")
    for c in TESTED:
        res, sp = against_notes(g, gb, c, NOTES)
        for p, (D, se, thr) in res.items():
            E, sE = st[(c, p)][2], st[(c, p)][3]
            e_ok = E > Z * sE
            print(f"  {c:<4} {p[0]} and {p[1]}  {D:6.3f}   {thr:.3f}     {E:6.3f}"
                  f"      {'FLAG' if D > thr else '    '}      {'FLAG' if D > thr and e_ok else ''}")
    print(f"  spread of the five notes around their mean: {sp:.3f}")


if __name__ == "__main__":
    main(sys.argv[1:])
