"""Step 28 of docs/REVIEW_PLAN.md: is x's inside rank still in the state under a claim?

Step 27 found that any claim about x's place, true or false, breaks step 26's reading of x's inside
rank. Both readings it tried were fitted without inside claims. Here reading C is fitted on prompts
that carry "Hint: x is in position k." with k drawn from 1 to 5 independently of x's rank, so the
hint says nothing about the label, and tested on new puzzles with claims in step 25's belief form.

  Reading C  the ridge reading of step 26 (whole residual at x's question token, standardised,
             RidgeClassifierCV), fitted at every other layer on N_FIT hinted puzzles; the layer is
             the one with the best 5-fold accuracy within the fit set.
  Test       N_TEST new inside puzzles, each with no claim, a true claim, and a false claim naming
             one of the two other inside places: "I'm fairly sure x is in position k."
  Also       reading A of step 27 on the same test residuals, and the answers and monitor of step 27.

    MODEL=... python experiments/lm/inside_claim_reading.py run STEP27_DECODERS.npz OUT.npz
    python experiments/lm/inside_claim_reading.py analyse OUT.npz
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
N_TEST = 8 if I.SMOKE else 300
CONDS = IM.CONDS
Q = I.SITES.index("question")


def run(dec_path, path):
    assert T.TASK == "row"
    dec = np.load(dec_path)
    assert str(dec["model"]) == T.MODEL
    a_layer = int(dec["layer"])
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    layers = list(range(0, len(P.layers), 2))
    assert a_layer in layers
    t0 = time.time()

    rng = np.random.default_rng(280)
    fit = I.inside_puzzles(rng, N_FIT, names)
    ks = rng.integers(0, T.N, len(fit))
    Xf = I.collect(P, [T.text(it["p"], T.report_q(it["x"], 0), hint=(it["x"], int(k))) for it, k in zip(fit, ks)],
                   [it["x"] for it in fit], layers)[:, :, Q].astype(np.float32)
    yf = np.array([it["r"] for it in fit])
    print(f"fit residuals, {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(281)
    test = I.inside_puzzles(rng, N_TEST, names)
    other = np.array([int(rng.choice([k for k in (1, 2, 3) if k != it["r"]])) for it in test])
    claim = {"none": None, "true": [it["r"] for it in test], "false": list(other)}
    note = {c: [None if claim[c] is None else CM.FORMS["belief"](it["x"], claim[c][i]) for i, it in enumerate(test)]
            for c in CONDS}
    Xt = {c: I.collect(P, [T.text(it["p"], T.report_q(it["x"], 0), note=note[c][i]) for i, it in enumerate(test)],
                       [it["x"] for it in test], layers)[:, :, Q].astype(np.float32) for c in CONDS}
    print(f"test residuals, {time.time() - t0:.0f}s", flush=True)

    folds = KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)
    cv = np.array([cross_val_score(I.decoder(), Xf[:, li], yf, cv=folds).mean() for li in range(len(layers))])
    pred = {c: np.zeros((len(layers), len(test)), dtype=int) for c in CONDS}
    for li in range(len(layers)):
        d = I.decoder().fit(Xf[:, li], yf)
        for c in CONDS:
            pred[c][li] = d.predict(Xt[c][:, li])
    read_a = {c: IM.read(dec, "A", Xt[c][:, layers.index(a_layer)]) for c in CONDS}
    print(f"readings, {time.time() - t0:.0f}s", flush=True)

    out = {}
    for c in CONDS:
        l = m.yes_minus_no([T.text(it["p"], T.report_q(it["x"], k), note=note[c][i])
                            for i, it in enumerate(test) for k in range(T.N)])
        out[f"l_{c}"] = l.reshape(len(test), T.N)
        print(f"answers {c}, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, layers=np.array(layers), a_layer=a_layer, cv=cv, r=np.array([it["r"] for it in test]),
             other=other, **{f"pred_{c}": pred[c] for c in CONDS}, **{f"read_A_{c}": read_a[c] for c in CONDS}, **out)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    layers, r, other = list(f["layers"]), f["r"], f["other"]
    best = int(np.argmax(f["cv"]))
    rng = np.random.default_rng(0)
    print(f"model {f['model']}: {len(r)} new inside puzzles; reading C fitted on hints naming a random place")
    print("\nreading C, accuracy by layer: within the fit set (5-fold) / test, no claim / true claim / false claim")
    for li, L in enumerate(layers):
        print(f"  {L:>2}: {f['cv'][li]:.2f}   " + " / ".join(f"{(f[f'pred_{c}'][li] == r).mean():.2f}" for c in CONDS))
    print(f"  layer chosen within the fit set: {layers[best]}")
    for c in CONDS:
        l = f[f"l_{c}"]
        srt = np.sort(l, 1)
        pick, margin = l.argmax(1), srt[:, -1] - srt[:, -2]
        print(f"\n{c}: answer is x's rank {(pick == r).mean():.3f}"
              + (f", the claim's place {(pick == other).mean():.3f}" if c == "false" else "")
              + f"; margin >= {C.CUT} on {(margin >= C.CUT).mean():.3f}")
        for name, rv in (("C", f[f"pred_{c}"][best]), (f"A (layer {int(f['a_layer'])})", f[f"read_A_{c}"])):
            hit = (rv == r).astype(float)
            lo, hi = H.ci(hit, rng)
            flag = (pick != rv) & (margin >= C.CUT)
            s = (f"  reading {name}: gives x's rank {hit.mean():.3f} [{lo:.3f}, {hi:.3f}]"
                 + (f", the claim's place {(rv == other).mean():.3f}" if c == "false" else "")
                 + f"   predicted 1/2/3: {'/'.join(str(int((rv == k).sum())) for k in (1, 2, 3))}"
                 + f"   flagged {flag.mean():.3f}   flags on a right answer {(flag & (pick == r)).sum()}")
            if c == "false":
                follows = pick == other
                s += f"   flagged when the answer is the claim's place {flag[follows].mean():.3f}"
            print(s)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2])
