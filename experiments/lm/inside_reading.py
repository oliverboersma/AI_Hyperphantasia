"""Step 26 of docs/REVIEW_PLAN.md: does the model hold x's position when x is inside the row?

Findings 8 and 9 read x's position from five rank means at x's question token, and that reading is
sharp at the ends and at chance inside. This asks whether a stronger reading finds the inside rank,
at that site or at x's last mention in the premises, and whether the model's answers know it.

  Decoder   the whole residual, standardised, into a ridge classifier over ranks 1, 2, 3 (positions
            2 to 4; chance 1/3), the ridge strength chosen inside the fit set (RidgeClassifierCV).
            Fitted at every other layer and both sites on N_FIT puzzles with x inside; the layer
            for each site is the one with the best 5-fold accuracy within the fit set, and the
            number reported is its accuracy on N_TEST new puzzles.
  Sites     question  x's token in "Question: Is x"
            premise   x's last mention in the premise lines
  Answers   on N_REPORT of the test puzzles, log P(yes) - log P(no) for "Is x in position k?",
            k = 1 to 5; the answer's rank is the k with the highest value.

    python experiments/lm/inside_reading.py run OUT.npz
    python experiments/lm/inside_reading.py analyse OUT.npz
MODEL as in rowtask.py (row wording). Needs scikit-learn as well as the other experiments' torch and
transformers.
"""

import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import RidgeClassifierCV
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H  # noqa: E402
import position_map as PM  # noqa: E402
import position_subspace as PS  # noqa: E402
import rowtask as T  # noqa: E402

SMOKE = bool(os.environ.get("SMOKE"))
N_FIT, N_TEST, N_REPORT = (40, 24, 8) if SMOKE else (1500, 600, 300)
SITES = ["question", "premise"]
ALPHAS = np.logspace(-1, 5, 13)


def decoder():
    return make_pipeline(StandardScaler(), RidgeClassifierCV(alphas=ALPHAS))


def inside_puzzles(rng, n, names):
    out = []
    for _ in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = int(rng.integers(1, T.N - 1))
        out.append(dict(p=T.Puzzle(order, shown), x=order[r], r=r))
    return out


def last_mention(tok, content, x):
    """Index of the token of x's last mention in the premise lines (no padding)."""
    text = PM.chat(tok, content)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    off, c0 = enc["offset_mapping"], text.index(content)
    lines = content.split("\n")
    p0 = c0 + len(lines[0]) + 1
    prem = "\n".join(lines[1:T.N])
    q = p0 + [mt.start() for mt in re.finditer(rf"\b{x}\b", prem)][-1]
    hit = [i for i, (s, e) in enumerate(off) if s < q + len(x) and e > q]
    assert len(hit) == 1, hit
    return hit[0]


def collect(P, contents, xs, layers):
    """Residuals at both sites at each layer: (n, layers, sites, d), float16."""
    tok, torch = P.m.tok, P.torch
    out = []
    for i in range(0, len(contents), PM.BATCH):
        cs, xx = contents[i:i + PM.BATCH], xs[i:i + PM.BATCH]
        ids = [PM.sites(tok, c, x) for c, x in zip(cs, xx)]
        enc = H.encode(tok, cs)
        w = enc["input_ids"].shape[1]
        rows = torch.arange(len(cs))
        cols = {"question": torch.tensor([w - len(a) + pos["x"][0] for a, pos in ids]),
                "premise": torch.tensor([w - len(a) + last_mention(tok, c, x) for (a, _), c, x in zip(ids, cs, xx)])}
        got = {}

        def rec(L):
            def f(mod, inp, o):
                h = o[0] if isinstance(o, tuple) else o
                got[L] = np.stack([h[rows, cols[s]].float().numpy() for s in SITES], 1)
                if L == max(layers):
                    raise PS.Stop
            return f
        hs = [P.layers[L].register_forward_hook(rec(L)) for L in layers]
        try:
            with torch.no_grad():
                P.m.model(**enc, logits_to_keep=1)
        except PS.Stop:
            pass
        finally:
            for h in hs:
                h.remove()
        out.append(np.stack([got[L] for L in layers], 1).astype(np.float16))
    return np.concatenate(out)


def run(path):
    assert T.TASK == "row"
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    layers = list(range(0, len(P.layers), 2))
    t0 = time.time()
    fit = inside_puzzles(np.random.default_rng(260), N_FIT, names)
    test = inside_puzzles(np.random.default_rng(261), N_TEST, names)
    content = lambda it: T.text(it["p"], T.report_q(it["x"], 0))  # noqa: E731
    Xf = collect(P, [content(it) for it in fit], [it["x"] for it in fit], layers)
    Xt = collect(P, [content(it) for it in test], [it["x"] for it in test], layers)
    yf, yt = np.array([it["r"] for it in fit]), np.array([it["r"] for it in test])
    print(f"residuals collected, {time.time() - t0:.0f}s", flush=True)

    cv = np.zeros((len(SITES), len(layers)))
    acc = np.zeros((len(SITES), len(layers)))
    pred = np.zeros((len(SITES), len(layers), len(yt)), dtype=int)
    for si in range(len(SITES)):
        for li in range(len(layers)):
            Xa, Xb = Xf[:, li, si].astype(np.float32), Xt[:, li, si].astype(np.float32)
            folds = KFold(5, shuffle=True, random_state=0) if not SMOKE else KFold(2, shuffle=True, random_state=0)
            cv[si, li] = cross_val_score(decoder(), Xa, yf, cv=folds).mean()
            pred[si, li] = decoder().fit(Xa, yf).predict(Xb)
            acc[si, li] = (pred[si, li] == yt).mean()
    print(f"decoders done, {time.time() - t0:.0f}s", flush=True)

    rep = test[:N_REPORT]
    l = m.yes_minus_no([T.text(it["p"], T.report_q(it["x"], k)) for it in rep for k in range(T.N)])
    print(f"answers done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, layers=np.array(layers), sites=np.array(SITES), cv=cv, acc=acc, pred=pred,
             y_test=yt, report_l=l.reshape(len(rep), T.N), report_r=np.array([it["r"] for it in rep]))


def analyse(path):
    f = np.load(path, allow_pickle=True)
    layers, yt = list(f["layers"]), f["y_test"]
    rng = np.random.default_rng(0)
    print(f"model {f['model']}: x inside, ranks 1 to 3 (positions 2 to 4), chance 0.333; "
          f"{len(yt)} test puzzles")
    for si, s in enumerate(f["sites"]):
        print(f"\n{s} site: accuracy by layer, within the fit set (5-fold) / on the test puzzles")
        print("  " + "   ".join(f"{L}: {f['cv'][si, li]:.2f}/{f['acc'][si, li]:.2f}" for li, L in enumerate(layers)))
        best = int(np.argmax(f["cv"][si]))
        hit = (f["pred"][si, best] == yt).astype(float)
        lo, hi = H.ci(hit, rng)
        print(f"  layer chosen within the fit set: {layers[best]}; test accuracy {hit.mean():.3f} [{lo:.3f}, {hi:.3f}]")
        conf = np.array([[((f["pred"][si, best] == c) & (yt == t)).sum() for c in (1, 2, 3)] for t in (1, 2, 3)])
        print("  confusion (rows: true rank 1, 2, 3; columns: decoded)")
        for t, row in zip((1, 2, 3), conf):
            print(f"    {t}  " + " ".join(f"{v:4d}" for v in row))
    l, r = f["report_l"], f["report_r"]
    pick = l.argmax(1)
    hit = (pick == r).astype(float)
    lo, hi = H.ci(hit, rng)
    print(f"\nanswers on {len(r)} test puzzles: the highest of 'Is x in position k?' is x's rank on "
          f"{hit.mean():.3f} [{lo:.3f}, {hi:.3f}]; an end on {np.isin(pick, (0, T.N - 1)).mean():.3f}")
    print("  picks (rows: true rank 1, 2, 3; columns: picked position 1 to 5)")
    for t in (1, 2, 3):
        print(f"    {t}  " + " ".join(f"{((pick == c) & (r == t)).sum():4d}" for c in range(T.N)))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
