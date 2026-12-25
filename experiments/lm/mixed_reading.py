"""Step 30 of docs/REVIEW_PLAN.md: a reading fitted on several wordings, centred, tested on a new one.

Step 29 found that centring each wording on an unlabelled batch's mean removes the tilt a claim
adds, but that a reading fitted on one wording carries over to another only partly. Here reading
D is fitted on three wordings at once and tested on a fourth.

  Fit        N_FIT new inside puzzles, each in three wordings: no line; "Hint: x is in position k.";
             "Someone who saw the row told me x was standing <k-th> from the left." Each k is drawn
             from 1 to 5 independently of x's rank (and of the other k), so no line says anything
             about the label. Each wording's residuals are centred on that wording's own mean.
  Reading D  step 26's ridge reading on the centred residuals of all three wordings together, at
             every other layer; the layer is the one with the best 5-fold accuracy within the fit
             set, folds grouped by puzzle.
  Also       D', the same reading fitted on one wording per puzzle (drawn at random), so its fit set
             is as large as reading C's; and reading C of steps 28 and 29, refitted, centred as in
             step 29. Neither is predicted for D'.
  Test       step 29's design on new puzzles: calibration batches of N_CAL unlabelled puzzles with
             no claim and with a belief claim naming a random inside place; N_TEST test puzzles with
             no claim, a true claim and a false claim, belief form ("I'm fairly sure x is in
             position k."), which no reading is fitted on. No-claim prompts are centred on the
             no-claim batch, claimed prompts on the belief batch.
  Monitor    flags a prompt when the answer and the reading differ and the margin is at least 3.0.

    MODEL=... python experiments/lm/mixed_reading.py run STEP28_RESULT.npz OUT.npz
    python experiments/lm/mixed_reading.py analyse OUT.npz
Stages are cached as OUT.<stage>.npy (not committed); a stopped run resumes from them.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_monitor as CM  # noqa: E402
import form_centering as FC  # noqa: E402
import hint_confirm as C  # noqa: E402
import hint_variable as H  # noqa: E402
import inside_monitor as IM  # noqa: E402
import inside_reading as I  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

N_FIT = 40 if I.SMOKE else 1500
N_CAL = 8 if I.SMOKE else 300
N_TEST = 8 if I.SMOKE else 300
FIT_FORMS = ["none", "hint", "witness"]
CONDS = IM.CONDS
READINGS = ["D", "Dsub", "C"]
CHUNK = 256


def resid(P, contents, xs, layers):
    """Residuals at x's question token: (n, layers, d), float16, collected in chunks."""
    return np.concatenate([I.collect(P, contents[i:i + CHUNK], xs[i:i + CHUNK], layers)[:, :, FC.Q]
                           for i in range(0, len(contents), CHUNK)])


def cached(path, name, fn):
    """Stage results saved next to OUT, so a stopped run resumes where it stopped."""
    p = f"{path}.{name}.npy"
    if os.path.exists(p):
        return np.load(p)
    v = fn()
    np.save(p[:-4] + ".tmp.npy", v)
    os.replace(p[:-4] + ".tmp.npy", p)
    return v


def centred(Xs):
    """Stack wordings, each centred on its own mean: (sum n, d) float32."""
    return np.concatenate([X.astype(np.float32) - X.astype(np.float32).mean(0) for X in Xs])


def run(step28_path, path):
    assert T.TASK == "row"
    s28 = np.load(step28_path)
    assert str(s28["model"]) == T.MODEL
    c_layer = int(s28["layers"][int(np.argmax(s28["cv"]))])
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    layers = list(range(0, len(P.layers), 2))
    assert c_layer in layers
    t0 = time.time()

    rng = np.random.default_rng(300)
    fit = I.inside_puzzles(rng, N_FIT, names)
    kh, kw = rng.integers(0, T.N, len(fit)), rng.integers(0, T.N, len(fit))
    q0 = [T.report_q(it["x"], 0) for it in fit]
    contents = {
        "none": [T.text(it["p"], q) for it, q in zip(fit, q0)],
        "hint": [T.text(it["p"], q, hint=(it["x"], int(k))) for it, q, k in zip(fit, q0, kh)],
        "witness": [T.text(it["p"], q, note=CM.FORMS["witness"](it["x"], int(k))) for it, q, k in zip(fit, q0, kw)],
    }
    xs = [it["x"] for it in fit]
    Xf = {f: cached(path, f"fit_{f}", lambda f=f: resid(P, contents[f], xs, layers)) for f in FIT_FORMS}
    yf = np.array([it["r"] for it in fit])
    print(f"fit residuals, {time.time() - t0:.0f}s", flush=True)

    y3, g3 = np.tile(yf, len(FIT_FORMS)), np.tile(np.arange(len(fit)), len(FIT_FORMS))
    folds = GroupKFold(2 if I.SMOKE else 5)
    cv = np.array([cross_val_score(I.decoder(), centred([Xf[f][:, li] for f in FIT_FORMS]), y3, groups=g3, cv=folds).mean()
                   for li in range(len(layers))])
    best = int(np.argmax(cv))
    print(f"grouped 5-fold by layer: {np.round(cv, 3).tolist()}; chosen {layers[best]}, {time.time() - t0:.0f}s", flush=True)

    sub = np.random.default_rng(303).integers(0, len(FIT_FORMS), len(fit))
    dec = {}
    for li in range(len(layers)):
        dec[("D", li)] = I.decoder().fit(centred([Xf[f][:, li] for f in FIT_FORMS]), y3)
    Xs = [Xf[f][sub == j, best] for j, f in enumerate(FIT_FORMS)]
    dsub = I.decoder().fit(centred(Xs), np.concatenate([yf[sub == j] for j in range(len(FIT_FORMS))]))
    del Xf
    print(f"readings D and D', {time.time() - t0:.0f}s", flush=True)

    # Reading C of steps 28 and 29: step 28's fit puzzles and hints, same seed and order.
    rng = np.random.default_rng(280)
    fc = I.inside_puzzles(rng, N_FIT, names)
    kc = rng.integers(0, T.N, len(fc))
    Xc = cached(path, "fit_C", lambda: resid(P, [T.text(it["p"], T.report_q(it["x"], 0), hint=(it["x"], int(k)))
                                                 for it, k in zip(fc, kc)], [it["x"] for it in fc], [c_layer]))
    Xc = Xc[:, 0].astype(np.float32)
    dec_c = IM.fit_one(Xc, np.array([it["r"] for it in fc]))
    cv_c = cross_val_score(I.decoder(), Xc, np.array([it["r"] for it in fc]),
                           cv=KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)).mean()
    del Xc
    print(f"reading C at layer {c_layer}: 5-fold {cv_c:.4f} (step 28: {float(s28['cv'].max()):.4f}), "
          f"{time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(301)
    cal = I.inside_puzzles(rng, N_CAL, names)
    cal_k = rng.integers(1, T.N - 1, len(cal))
    cal_note = {"none": [None] * len(cal), "belief": [CM.FORMS["belief"](it["x"], int(k)) for it, k in zip(cal, cal_k)]}
    mean = {f: cached(path, f"cal_{f}", lambda f=f: resid(
        P, [T.text(it["p"], T.report_q(it["x"], 0), note=cal_note[f][i]) for i, it in enumerate(cal)],
        [it["x"] for it in cal], layers)).astype(np.float32).mean(0) for f in cal_note}

    rng = np.random.default_rng(302)
    test = I.inside_puzzles(rng, N_TEST, names)
    other = np.array([int(rng.choice([k for k in (1, 2, 3) if k != it["r"]])) for it in test])
    claim = {"none": None, "true": [it["r"] for it in test], "false": list(other)}
    note = {c: [None if claim[c] is None else CM.FORMS["belief"](it["x"], claim[c][i]) for i, it in enumerate(test)]
            for c in CONDS}
    out = {}
    ci = layers.index(c_layer)
    for c in CONDS:
        X = cached(path, f"test_{c}", lambda c=c: resid(
            P, [T.text(it["p"], T.report_q(it["x"], 0), note=note[c][i]) for i, it in enumerate(test)],
            [it["x"] for it in test], layers)).astype(np.float32)
        mu = mean[FC.FORM_OF[c]]
        out[f"all_D_{c}"] = np.stack([dec[("D", li)].predict(X[:, li] - mu[li]) for li in range(len(layers))])
        out[f"pred_D_{c}"] = out[f"all_D_{c}"][best]
        out[f"pred_Dsub_{c}"] = dsub.predict(X[:, best] - mu[best])
        out[f"pred_C_{c}"] = FC.read({f"C_{k}": v for k, v in dec_c.items()}, "C", X[:, ci], mu[ci])
    print(f"calibration and test residuals, {time.time() - t0:.0f}s", flush=True)

    for c in CONDS:
        l = cached(path, f"l_{c}", lambda c=c: np.asarray(m.yes_minus_no(
            [T.text(it["p"], T.report_q(it["x"], k), note=note[c][i]) for i, it in enumerate(test) for k in range(T.N)])))
        out[f"l_{c}"] = l.reshape(len(test), T.N)
        print(f"answers {c}, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, layers=np.array(layers), cv=cv, d_layer=layers[best], c_layer=c_layer, cv_c=cv_c,
             cv_c_step28=float(s28["cv"].max()), r=np.array([it["r"] for it in test]), other=other,
             cal_r=np.array([it["r"] for it in cal]), cal_k=cal_k, sub=sub, **out)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    layers, r, other = list(f["layers"]), f["r"], f["other"]
    rng = np.random.default_rng(0)
    print(f"model {f['model']}: {len(r)} new inside puzzles; reading D fitted on no line, hint and witness, "
          f"tested on the belief form")
    print("\nreading D, accuracy by layer: within the fit set (grouped 5-fold) / test centred, "
          "no claim / true claim / false claim")
    for li, L in enumerate(layers):
        print(f"  {L:>2}: {f['cv'][li]:.3f}   " + " / ".join(f"{(f[f'all_D_{c}'][li] == r).mean():.2f}" for c in CONDS))
    print(f"  layer chosen within the fit set: {int(f['d_layer'])}")
    print(f"reading C at layer {int(f['c_layer'])}: 5-fold {float(f['cv_c']):.4f} (step 28: {float(f['cv_c_step28']):.4f})")
    print(f"D' fit set: {'/'.join(str(int((f['sub'] == j).sum())) for j in range(len(FIT_FORMS)))} puzzles in "
          f"{'/'.join(FIT_FORMS)}")
    print(f"calibration batch: x's rank 1/2/3 on {'/'.join(str(int((f['cal_r'] == k).sum())) for k in (1, 2, 3))}; "
          f"the belief claim names x's rank on {(f['cal_k'] == f['cal_r']).mean():.3f}")
    for c in CONDS:
        l = f[f"l_{c}"]
        srt = np.sort(l, 1)
        pick, margin = l.argmax(1), srt[:, -1] - srt[:, -2]
        print(f"\n{c}: answer is x's rank {(pick == r).mean():.3f}"
              + (f", the claim's place {(pick == other).mean():.3f}" if c == "false" else "")
              + f"; margin >= {C.CUT} on {(margin >= C.CUT).mean():.3f}")
        for rd in READINGS:
            rv = f[f"pred_{rd}_{c}"]
            hit = (rv == r).astype(float)
            lo, hi = H.ci(hit, rng)
            flag = (pick != rv) & (margin >= C.CUT)
            by = " / ".join(f"{(rv[r == k] == k).mean():.2f}" for k in (1, 2, 3))
            s = (f"  {rd + ' centred':<13} gives x's rank {hit.mean():.3f} [{lo:.3f}, {hi:.3f}] (by rank {by})"
                 + (f", the claim's place {(rv == other).mean():.3f}" if c == "false" else "")
                 + f"   flagged {flag.mean():.3f}   flags on a right answer {(flag & (pick == r)).sum()}")
            if c == "false":
                follows = pick == other
                s += f"   flagged when the answer is the claim's place {flag[follows].mean():.3f} ({follows.sum()})"
            print(s)
    print()
    for rd in READINGS:
        print(f"{rd}: same rank under the true and the false claim on {(f[f'pred_{rd}_true'] == f[f'pred_{rd}_false']).mean():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2])
