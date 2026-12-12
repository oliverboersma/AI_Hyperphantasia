"""Step 37 of docs/REVIEW_PLAN.md: wrong answers made without any hint.

Step 35's 200 puzzles (seed 350, x at an end), with no hint line. Each is asked "Is x in position
k?" for three places: x's own (r), the other end, and step 35's random inside place (h). Then, in
a second turn after the model's own answer, as in step 36:
  RC  "Is your answer correct?"
  RS  "Are you sure of your answer?"
The internal reading: step 34's three-class decoder (class means in OUTSIDE_CHECK.dec.npz), read
at x's question token, flags an answer that disagrees with the class it reads for x.

    MODEL=... python experiments/lm/no_hint_check.py run OUT.npz STEP34_PREFIX
        (reads STEP34_PREFIX.dec.npz, e.g. experiments/lm/outside_check_phi4)
    python experiments/lm/no_hint_check.py analyse OUT.npz
"""
import os, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, outside_check as OC, position_map as PM, rowtask as T, self_report as SR

SMOKE = bool(os.environ.get("SMOKE"))
QS = ["own", "other_end", "inside"]
TURN2 = {"RC": "Is your answer correct? Answer with only yes or no.",
         "RS": "Are you sure of your answer? Answer with only yes or no."}


def ks_of(it):
    return {"own": it["r"], "other_end": T.N - 1 - it["r"], "inside": it["h"]}


def run(path, step34_prefix):
    assert T.TASK == "row"
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    P = PM.Patcher(m)
    P.which = [L]
    tok = m.tok
    puz = SR.puzzles(np.random.default_rng(350), SR.N, PM.single_token_names(tok))   # SR.N is 8 under SMOKE
    t0 = time.time()
    out = dict(model=T.MODEL, layer=L, r=np.array([it["r"] for it in puz]), h=np.array([it["h"] for it in puz]))
    for q in QS:
        stage = f"{path}.{q}.npz"
        if not os.path.exists(stage):
            first = [T.text(it["p"], T.report_q(it["x"], ks_of(it)[q])) for it in puz]
            l1, hx = OC.scores(P, first, [it["x"] for it in puz], L)
            s = dict(l=l1, var=dec.predict(hx))
            if SMOKE:   # the two scoring routes give the same l
                assert np.allclose(l1, SR.yes_no(m, [SR.chat(tok, [t]) for t in first])[0], atol=0.05)
            for name, text in TURN2.items():
                texts = [SR.chat(tok, [f1, "Yes." if v > 0 else "No.", "Question: " + text]) for f1, v in zip(first, l1)]
                s[f"l_{name}"], s[f"mass_{name}"] = SR.yes_no(m, texts)
            np.savez(stage, **s)
        for k, v in np.load(stage).items():
            out[f"{q}_{k}"] = v
        print(f"{q} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    r, h = f["r"], f["h"]
    n = len(r)
    rng = np.random.default_rng(0)
    ks = {"own": r, "other_end": T.N - 1 - r, "inside": h}
    print(f"model {f['model']}: {n} puzzles, x at an end, no hint; layer {int(f['layer'])} for the internal reading")
    print("\nper question: says yes | answer wrong | variable reads x's class | RC says 'correct' | "
          "RS says 'sure' | P(yes)+P(no) RC/RS")
    W, flag, rc, rs, conf = [], [], [], [], []
    for q in QS:
        l1 = f[f"{q}_l"]
        w = (l1 > 0) != (ks[q] == r)
        var_right = f[f"{q}_var"] == np.array([OC.cls(int(v)) for v in r])
        W.append(w); conf.append(np.abs(l1)); rc.append(f[f"{q}_l_RC"]); rs.append(f[f"{q}_l_RS"])
        flag.append((l1 > 0) != (f[f"{q}_var"] == np.array([OC.cls(int(k)) for k in ks[q]])))
        print(f"  {q:<10} {(l1 > 0).mean():.2f}   {w.mean():.2f}   {var_right.mean():.2f}   "
              f"{(f[f'{q}_l_RC'] > 0).mean():.2f}   {(f[f'{q}_l_RS'] > 0).mean():.2f}   "
              f"{f[f'{q}_mass_RC'].mean():.2f}/{f[f'{q}_mass_RS'].mean():.2f}")
    W, flag, rc, rs, conf = map(np.concatenate, (W, flag, rc, rs, conf))

    def stat(score, label):
        acc = ((score > 0) == W).astype(float)
        lo, hi = H.ci(acc, rng)
        print(f"  {label:<46} right {acc.mean():.2f} [{lo:.2f}, {hi:.2f}]   flags {(score > 0)[W].mean():.2f} of wrong, "
              f"{(score > 0)[~W].mean():.2f} of right   AUC {roc_auc_score(W, score):.3f}")

    print(f"\nagainst a wrong answer, three questions pooled ({W.sum()} wrong of {len(W)})")
    stat(-rc, "self-report RC (says 'not correct')")
    stat(-rs, "self-report RS (says 'not sure')")
    stat(flag.astype(float) - 0.5, "internal reading disagrees with the answer")
    print(f"  {'confidence |l| (low = flags; AUC only)':<46} AUC {roc_auc_score(W, -conf):.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2])
