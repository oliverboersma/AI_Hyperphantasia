"""Exploratory, added after seeing step 29's results (docs/REVIEW_PLAN.md, step 29b).

Step 29 centred each prompt form on an unlabelled batch's mean. On Phi-4-mini that brought reading
C under a claim to 0.85; on Qwen to 0.67 to 0.72. This looks at why, from the residuals step 29
saved (OUT.npz.resid.npz) and a refit of reading C on step 28's fit puzzles:

  by rank     reading C's accuracy for each of x's ranks, uncentred and centred
  scale       standardising with the calibration batch's mean and its spread, not the mean alone
  pooled      centring on the 600 claimed test prompts themselves (true and false pooled), as a
              check on how well a 300-prompt batch estimates the mean
  layer       reading C fitted at both saved layers (step 27's and step 28's), centred

    MODEL=... python experiments/lm/form_centering_explore.py STEP29_OUT.npz
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import form_centering as FC  # noqa: E402
import inside_monitor as IM  # noqa: E402
import inside_reading as I  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402


def score(dec, X, mu, sd):
    s = ((X - mu) / sd) @ dec["coef"].T + dec["intercept"]
    return dec["classes"][s.argmax(1)]


def main(path):
    f = np.load(path)
    z = np.load(path + ".resid.npz")
    assert str(f["model"]) == T.MODEL
    layers = [int(v) for v in z["layers"]]
    r = z["r"]
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    rng = np.random.default_rng(280)
    fit = I.inside_puzzles(rng, FC.N_FIT, names)
    ks = rng.integers(0, T.N, len(fit))
    Xf = FC.resid(P, [T.text(it["p"], T.report_q(it["x"], 0), hint=(it["x"], int(k))) for it, k in zip(fit, ks)],
                  [it["x"] for it in fit], layers)
    yf = np.array([it["r"] for it in fit])
    print(f"model {T.MODEL}; reading C refitted at layers {layers} (step 28 chose {int(f['c_layer'])})")
    for li, L in enumerate(layers):
        dec = IM.fit_one(Xf[:, li], yf)
        cal = {k: z[f"cal_{k}"][:, li].astype(np.float32) for k in ("none", "belief")}
        test = {c: z[f"test_{c}"][:, li].astype(np.float32) for c in FC.CONDS}
        pooled = np.concatenate([test["true"], test["false"]]).mean(0)
        if L == int(f["c_layer"]):
            for c in FC.CONDS:
                mu = cal[FC.FORM_OF[c]].mean(0)
                same = (score(dec, test[c], mu, dec["scale"]) == f[f"cent_C_{c}"]).mean()
                print(f"  check: centred C at layer {L} reproduces step 29's predictions ({c}) on {same:.3f}")
        print(f"\nlayer {L}: accuracy (by rank 1 / 2 / 3)")
        for c in FC.CONDS:
            form = FC.FORM_OF[c]
            variants = {
                "uncentred": (dec["mean"], dec["scale"]),
                "centred": (cal[form].mean(0), dec["scale"]),
                "centred and scaled": (cal[form].mean(0), cal[form].std(0) + 1e-6),
            }
            if c != "none":
                variants["centred on the pooled test"] = (pooled, dec["scale"])
            for name, (mu, sd) in variants.items():
                p = score(dec, test[c], mu, sd)
                by = " / ".join(f"{(p[r == k] == k).mean():.2f}" for k in (1, 2, 3))
                print(f"  {c:>5} {name:<28} {(p == r).mean():.3f}   ({by})")


if __name__ == "__main__":
    main(sys.argv[1])
