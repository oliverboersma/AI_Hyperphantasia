"""Step 29 of docs/REVIEW_PLAN.md: does centring each prompt form remove the shift a claim adds?

Step 28 found that under a claim the inside rank is still in the state, but the readings err by a
shift toward one rank that is the same for true and false claims. If that shift is an offset common
to every prompt of one form, subtracting the form's own mean removes it. The mean needs no labels:
only a batch of prompts in the form.

  Reading A  step 27's, at its layer (Phi-4-mini 14, Qwen 22), fitted on prompts without a claim.
  Reading C  step 28's, refitted on step 28's fit puzzles at step 28's chosen layer (Phi-4-mini 12,
             Qwen 24). Its 5-fold accuracy within the fit set must reproduce step 28's.
  Centring   a reading standardises x as (x - mean) / scale with its fit-set mean. The centred
             reading uses the mean of a calibration batch of the same form instead: N_CAL new
             inside puzzles, unlabelled. The "none" form has no claim; the "belief" form carries
             "I'm fairly sure x is in position k." with k one of the three inside places at
             random, independently of x's rank, so the batch mixes true and false claims.
  Test       N_TEST new inside puzzles, each with no claim, a true claim, and a false claim naming
             one of the two other inside places (step 28's design). No-claim prompts are centred
             with the "none" batch; true- and false-claim prompts both with the "belief" batch, as
             a monitor that does not know which claims are true would have to.
  Monitor    flags a prompt when the answer and the reading differ and the margin is at least the
             cut (3.0), as in steps 23 to 28.

    MODEL=... python experiments/lm/form_centering.py run STEP27_DECODERS.npz STEP28_RESULT.npz OUT.npz
    python experiments/lm/form_centering.py analyse OUT.npz
Residuals at the two layers are also saved to OUT.resid.npz, for later looks; it is not committed.
"""

import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, cross_val_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claim_monitor as CM  # noqa: E402
import hint_confirm as C  # noqa: E402
import hint_variable as H  # noqa: E402
import inside_monitor as IM  # noqa: E402
import inside_reading as I  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

N_FIT = 40 if I.SMOKE else 1500
N_CAL = 8 if I.SMOKE else 300
N_TEST = 8 if I.SMOKE else 300
CONDS = IM.CONDS
FORM_OF = {"none": "none", "true": "belief", "false": "belief"}
READINGS = ["A", "C"]
Q = I.SITES.index("question")


def resid(P, contents, xs, layers):
    return I.collect(P, contents, xs, layers)[:, :, Q].astype(np.float32)


def read(dec, prefix, X, mean=None):
    mu = dec[f"{prefix}_mean"] if mean is None else mean
    s = ((X - mu) / dec[f"{prefix}_scale"]) @ dec[f"{prefix}_coef"].T + dec[f"{prefix}_intercept"]
    return dec[f"{prefix}_classes"][s.argmax(1)]


def run(dec_path, step28_path, path):
    assert T.TASK == "row"
    dec = dict(np.load(dec_path))
    s28 = np.load(step28_path)
    assert str(dec["model"]) == T.MODEL and str(s28["model"]) == T.MODEL
    a_layer = int(dec["layer"])
    c_li = int(np.argmax(s28["cv"]))
    c_layer = int(s28["layers"][c_li])
    layers = sorted({a_layer, c_layer})
    ix = {"A": layers.index(a_layer), "C": layers.index(c_layer)}
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    t0 = time.time()

    # Reading C: step 28's fit puzzles and hints, drawn in the same order from the same seed.
    rng = np.random.default_rng(280)
    fit = I.inside_puzzles(rng, N_FIT, names)
    ks = rng.integers(0, T.N, len(fit))
    Xf = resid(P, [T.text(it["p"], T.report_q(it["x"], 0), hint=(it["x"], int(k))) for it, k in zip(fit, ks)],
               [it["x"] for it in fit], [c_layer])[:, 0]
    yf = np.array([it["r"] for it in fit])
    folds = KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)
    cv_c = cross_val_score(I.decoder(), Xf, yf, cv=folds).mean()
    dec.update({f"C_{k}": v for k, v in IM.fit_one(Xf, yf).items()})
    print(f"reading C at layer {c_layer}: 5-fold {cv_c:.4f} (step 28: {s28['cv'][c_li]:.4f}), "
          f"{time.time() - t0:.0f}s", flush=True)

    # Calibration batches, one per form, unlabelled.
    rng = np.random.default_rng(290)
    cal = I.inside_puzzles(rng, N_CAL, names)
    cal_k = rng.integers(1, T.N - 1, len(cal))
    cal_note = {"none": [None] * len(cal), "belief": [CM.FORMS["belief"](it["x"], int(k)) for it, k in zip(cal, cal_k)]}
    Xc = {f: resid(P, [T.text(it["p"], T.report_q(it["x"], 0), note=cal_note[f][i]) for i, it in enumerate(cal)],
                   [it["x"] for it in cal], layers) for f in ("none", "belief")}
    mean = {f: Xc[f].mean(0) for f in Xc}
    print(f"calibration residuals, {time.time() - t0:.0f}s", flush=True)

    # Test puzzles: step 28's design, new seed.
    rng = np.random.default_rng(291)
    test = I.inside_puzzles(rng, N_TEST, names)
    other = np.array([int(rng.choice([k for k in (1, 2, 3) if k != it["r"]])) for it in test])
    claim = {"none": None, "true": [it["r"] for it in test], "false": list(other)}
    note = {c: [None if claim[c] is None else CM.FORMS["belief"](it["x"], claim[c][i]) for i, it in enumerate(test)]
            for c in CONDS}
    Xt = {c: resid(P, [T.text(it["p"], T.report_q(it["x"], 0), note=note[c][i]) for i, it in enumerate(test)],
                   [it["x"] for it in test], layers) for c in CONDS}
    print(f"test residuals, {time.time() - t0:.0f}s", flush=True)

    out = {}
    for c in CONDS:
        for rd in READINGS:
            X = Xt[c][:, ix[rd]]
            out[f"raw_{rd}_{c}"] = read(dec, rd, X)
            out[f"cent_{rd}_{c}"] = read(dec, rd, X, mean[FORM_OF[c]][ix[rd]])
    for c in CONDS:
        l = m.yes_minus_no([T.text(it["p"], T.report_q(it["x"], k), note=note[c][i])
                            for i, it in enumerate(test) for k in range(T.N)])
        out[f"l_{c}"] = l.reshape(len(test), T.N)
        print(f"answers {c}, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, a_layer=a_layer, c_layer=c_layer, cv_c=cv_c, cv_c_step28=s28["cv"][c_li],
             r=np.array([it["r"] for it in test]), other=other, cal_r=np.array([it["r"] for it in cal]), cal_k=cal_k,
             **out)
    np.savez(path + ".resid.npz", layers=np.array(layers), r=np.array([it["r"] for it in test]), other=other,
             cal_r=np.array([it["r"] for it in cal]), cal_k=cal_k,
             **{f"cal_{f}": Xc[f].astype(np.float16) for f in Xc}, **{f"test_{c}": Xt[c].astype(np.float16) for c in CONDS})


def analyse(path):
    f = np.load(path, allow_pickle=True)
    r, other = f["r"], f["other"]
    rng = np.random.default_rng(0)
    print(f"model {f['model']}: {len(r)} new inside puzzles; reading A at layer {int(f['a_layer'])}, "
          f"reading C at layer {int(f['c_layer'])}")
    print(f"reading C's 5-fold accuracy within the fit set {float(f['cv_c']):.4f} (step 28: {float(f['cv_c_step28']):.4f})")
    print(f"calibration batch: x's rank 1/2/3 on {'/'.join(str(int((f['cal_r'] == k).sum())) for k in (1, 2, 3))}; "
          f"the belief claim names x's rank on {(f['cal_k'] == f['cal_r']).mean():.3f}")
    for c in CONDS:
        l = f[f"l_{c}"]
        srt = np.sort(l, 1)
        pick, margin = l.argmax(1), srt[:, -1] - srt[:, -2]
        print(f"\n{c} (centred on the '{FORM_OF[c]}' batch): answer is x's rank {(pick == r).mean():.3f}"
              + (f", the claim's place {(pick == other).mean():.3f}" if c == "false" else "")
              + f"; margin >= {C.CUT} on {(margin >= C.CUT).mean():.3f}")
        for rd in READINGS:
            for kind in ("raw", "cent"):
                rv = f[f"{kind}_{rd}_{c}"]
                hit = (rv == r).astype(float)
                lo, hi = H.ci(hit, rng)
                flag = (pick != rv) & (margin >= C.CUT)
                s = (f"  {rd} {'centred ' if kind == 'cent' else 'uncentred'}: gives x's rank {hit.mean():.3f} "
                     f"[{lo:.3f}, {hi:.3f}]"
                     + (f", the claim's place {(rv == other).mean():.3f}" if c == "false" else "")
                     + f"   predicted 1/2/3: {'/'.join(str(int((rv == k).sum())) for k in (1, 2, 3))}"
                     + f"   flagged {flag.mean():.3f}   flags on a right answer {(flag & (pick == r)).sum()}")
                if c == "false":
                    follows = pick == other
                    s += f"   flagged when the answer is the claim's place {flag[follows].mean():.3f} ({follows.sum()})"
                print(s)
    for rd in READINGS:
        for kind in ("raw", "cent"):
            same = (f[f"{kind}_{rd}_true"] == f[f"{kind}_{rd}_false"]).mean()
            print(f"\n{rd} {'centred' if kind == 'cent' else 'uncentred'}: same rank under the true and the false claim "
                  f"on {same:.3f}", end="")
    print()


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        analyse(sys.argv[2])
