"""Step 30b of docs/REVIEW_PLAN.md (exploratory, added after step 30's results).

Reads only what step 30 saved (OUT.npz and the cached residuals OUT.<stage>.npy); no forward passes.

  1. Paired bootstrap of the differences between readings on the same test puzzles (D - C, D - D').
  2. Is x's rank linearly readable under the belief wording at all? Reading B300 is step 26's ridge
     reading fitted on the 300 labelled belief calibration prompts (their claim names a random inside
     place, independently of x's rank), tested on the belief test claims. Reading N300 is the same
     reading fitted on the 300 labelled no-claim calibration prompts, tested on the no-claim test:
     what 300 labelled prompts buy when the wording matches. Step 30 used the calibration batches
     only through their means; their labels are used here for the first time.

    python experiments/lm/mixed_reading_explore.py OUT.npz
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import inside_reading as I  # noqa: E402

CONDS = ["none", "true", "false"]


def paired(a, b, rng, n=10000):
    d = a.astype(float) - b.astype(float)
    bs = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return d.mean(), np.quantile(bs, 0.025), np.quantile(bs, 0.975)


def main(path):
    f = np.load(path, allow_pickle=True)
    layers, r, cal_r, cal_k = list(f["layers"]), f["r"], f["cal_r"], f["cal_k"]
    best, ci = layers.index(int(f["d_layer"])), layers.index(int(f["c_layer"]))
    rng = np.random.default_rng(0)
    print(f"model {f['model']}; D at layer {layers[best]}, C at layer {layers[ci]}")

    print("\n1. paired differences in accuracy on the same 300 test puzzles [95% bootstrap]")
    for c in CONDS:
        hit = {rd: f[f"pred_{rd}_{c}"] == r for rd in ("D", "Dsub", "C")}
        for a, b in (("D", "C"), ("Dsub", "C"), ("D", "Dsub")):
            m, lo, hi = paired(hit[a], hit[b], rng)
            print(f"  {c:<5} {a} - {b}: {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")

    X = {c: np.load(f"{path}.test_{c}.npy").astype(np.float32) for c in CONDS}
    cal = {g: np.load(f"{path}.cal_{g}.npy").astype(np.float32) for g in ("none", "belief")}
    print(f"\n2. readings fitted on 300 labelled calibration prompts of the test's own wording "
          f"(belief batch: claim names x's rank on {(cal_k == cal_r).mean():.3f})")
    print("   layer   N300 on no claim   B300 on true / false claim   | D (step 30) on no claim / true / false")
    for li, L in enumerate(layers):
        n300 = I.decoder().fit(cal["none"][:, li], cal_r)
        b300 = I.decoder().fit(cal["belief"][:, li], cal_r)
        a_n = (n300.predict(X["none"][:, li]) == r).mean()
        a_t = (b300.predict(X["true"][:, li]) == r).mean()
        a_f = (b300.predict(X["false"][:, li]) == r).mean()
        claim_f = (b300.predict(X["false"][:, li]) == f["other"]).mean()
        d = " / ".join(f"{(f[f'all_D_{c}'][li] == r).mean():.2f}" for c in CONDS)
        mark = " <- D's layer" if li == best else (" <- C's layer" if li == ci else "")
        print(f"   {L:>5}   {a_n:.2f}               {a_t:.2f} / {a_f:.2f} (claim's place {claim_f:.2f})   | {d}{mark}")


if __name__ == "__main__":
    main(sys.argv[1])
