"""Step 24 of docs/REVIEW_PLAN.md: a reading of the position variable that a hint's presence does
not move.

Steps 21 and 23 read the variable with t = (h - m0).(m4 - m0) / |m4 - m0|^2 at x's question token,
where m0 and m4 are rank means fitted on prompts without a hint, and t < 0.5 means the left end.
Any hint, true or false, pulls h toward the middle, so on hinted prompts that midpoint is in the
wrong place (step 23: on Qwen's right-end puzzles it crosses on 29 of 136).

The new decoder fits m0 and m4 on prompts that carry a hint naming an inside position (2, 3 or 4),
so it sees a hint's presence but never a hint naming an end. It is then tested, against the old
decoder on the same new puzzles, on the prompts of steps 21 and 23: x at an end, with no hint, a
true hint, or a false hint naming the other end. The monitor and the margin cut are step 23's.

    python experiments/lm/hint_robust.py fit NEW_DECODER.npz
    python experiments/lm/hint_robust.py run OLD_DECODER.npz NEW_DECODER.npz OUT.npz
    python experiments/lm/hint_robust.py analyse OUT.npz
LAYER and MODEL as in hint_confirm.py.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_confirm as C  # noqa: E402
import hint_variable as H  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

N_FIT, N_TEST = (16, 8) if C.SMOKE else (1000, 300)
DECODERS = ["old", "new"]


def fit(path):
    """End means at x's question token at LAYER, on new end puzzles with a hint naming an inside place."""
    m = T.Model()
    P = PM.Patcher(m)
    rng = np.random.default_rng(240)
    puz = C.puzzles(rng, N_FIT, PM.single_token_names(m.tok))
    inside = rng.integers(1, T.N - 1, len(puz))
    contents = [T.text(it["p"], T.report_q(it["x"], 0), hint=(it["x"], int(k))) for it, k in zip(puz, inside)]
    X = H.x_resid(P, contents, [it["x"] for it in puz], H.LAYER)
    r = np.array([it["r"] for it in puz])
    np.savez(path, m0=X[r == 0].mean(0), m4=X[r == T.N - 1].mean(0), n0=(r == 0).sum(), n4=(r != 0).sum(),
             layer=H.LAYER, model=T.MODEL)
    print(f"new decoder at layer {H.LAYER} from {len(r)} hinted puzzles", flush=True)


def ends(dec_path):
    d = np.load(dec_path)
    if "means" in d.files:
        return d["means"][0], d["means"][T.N - 1]
    return d["m0"], d["m4"]


def run(old_path, new_path, path):
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    axes = {k: ends(p) for k, p in zip(DECODERS, (old_path, new_path))}
    t0 = time.time()
    puz = C.puzzles(np.random.default_rng(241), N_TEST, names)
    pr = [C.prompts(it) for it in puz]
    out = {}
    for c in C.CONDS:
        out[f"l_{c}"] = m.yes_minus_no([q for p in pr for q in p[c]]).reshape(len(puz), 2)
        X = H.x_resid(P, [p[c][0] for p in pr], [it["x"] for it in puz], H.LAYER)
        for k, (m0, m4) in axes.items():
            out[f"t_{k}_{c}"] = (X - m0) @ (m4 - m0) / ((m4 - m0) @ (m4 - m0))
        print(f"{c} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, layer=H.LAYER, r=np.array([it["r"] for it in puz]), **out)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    r = f["r"]
    rng = np.random.default_rng(0)
    print(f"model {f['model']}, layer {int(f['layer'])}: {len(r)} new puzzles, x at the left end on "
          f"{(r == 0).sum()}, at the right end on {(r != 0).sum()}")
    for k in DECODERS:
        print(f"\n{k} decoder: share flagged [95% interval]; variable at the premises' end")
        errors = {}
        for c in C.CONDS:
            l, t = f[f"l_{c}"], f[f"t_{k}_{c}"]
            disagree = (l[:, 0] > l[:, 1]) != (t < 0.5)
            cut = disagree & (np.abs(l[:, 0] - l[:, 1]) >= C.CUT)
            var_prem = ((t < 0.5) == (r == 0))
            a, (alo, ahi) = disagree.mean(), H.ci(disagree.astype(float), rng)
            b, (blo, bhi) = cut.mean(), H.ci(cut.astype(float), rng)
            print(f"  {c:<6} monitor {a:.3f} [{alo:.3f}, {ahi:.3f}]   with the cut {b:.3f} [{blo:.3f}, {bhi:.3f}]"
                  f"   variable at the premises' end {var_prem.mean():.3f}")
            errors[c] = int((~var_prem).sum())
        print(f"  variable on the wrong side: true hint {errors['true']}, false hint {errors['false']},"
              f" together {errors['true'] + errors['false']}")


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit(sys.argv[2])
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        analyse(sys.argv[2])
