"""Step 44 of docs/REVIEW_PLAN.md: a reading of the claimed place at x's token, beside the variable.

Step 43 found that in the swap-trained report's blind cell, x's question token at L* carries the
claim's place in directions outside the variable's 2-dim subspace (copying that whole token from
the true-claim twin turned 0.70 of the verdicts; its subspace alone, 0.10). Here a reading of the
claimed place is fitted at that token, orthogonal to the variable, on one claim wording, and tested:

  fit       new puzzles (rng 440), belief claims, true and false: residual at x's question token at
            L*, the variable's subspace projected out. place: mean(claim names 5) - mean(claim names 1),
            averaged over x's two ends; c = 0 at the claim-names-1 mean, 1 at the claim-names-5 mean.
            conflict (reported): mean(false claim) - mean(true claim), averaged over x's two ends.
            The same is fitted on witness claims, for the reverse test.
  read      step 25's 100 puzzles: no claim, belief and witness claims, true and false; new puzzles
            (rng 441) with the trained hint (true, or naming the other end) and with none.
  patch     at x's question token at L*, with the swap-trained report (step 42):
              blind cell (step 43's 104 prompts): none; place set to c = 0 (the true claim's side);
              conflict set to the true claims' mean; a random move of the place move's size,
              orthogonal to the variable and to place
              their true twins ("No." shown): none; place set to c = 1; random
              no claim on the blind cell's puzzles ("No." shown): none; place set to c = 1

    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/claim_reading.py run OUT SWAP.adapter.pt \
        STEP34_PREFIX STEP25.npz
    python experiments/lm/claim_reading.py slim OUT.npz SLIM.npz     # coordinates only, for the repository
    python experiments/lm/claim_reading.py analyse OUT.npz [STEP43.npz]
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, rowtask as T

SMOKE = AR.SMOKE
N_FIT = 8 if SMOKE else 200
N_CLAIM = 100
N_HINT = 8 if SMOKE else 100
FORMS = ["belief", "witness"]


def fit_dirs(X, r, claim, false):
    """Directions from cell means, averaged over x's two ends. X already has the variable projected out."""
    out = {}
    for nm, lab in (("place", claim == T.N - 1), ("conflict", false)):
        diffs = [X[(r == e) & lab].mean(0) - X[(r == e) & ~lab].mean(0) for e in (0, T.N - 1)]
        d = np.mean(diffs, 0)
        d /= np.linalg.norm(d)
        a, b = (X[~lab] @ d).mean(), (X[lab] @ d).mean()
        out[nm] = (d, a, b)
    return out


def coord(X, dab):
    d, a, b = dab
    return (X @ d - a) / (b - a)


def run(path, swap_ad, step34_prefix, step25):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f25 = np.load(step25, allow_pickle=True)
    L = OC.LAYERS[T.MODEL]
    d34 = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d34["X"], d34["y"])
    V = dec.V
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    P = PM.Patcher(m)
    names = PM.single_token_names(tok)
    t0 = time.time()
    perp = lambda X: X - (X @ V) @ V.T     # noqa: E731

    def resid(contents, xs):
        return perp(H.x_resid(P, contents, xs, L).astype(np.float64))

    out = dict(model=T.MODEL, layer=L)
    # fit, on new puzzles, each wording
    fp = HC.puzzles(np.random.default_rng(440), N_FIT, names)
    assert {it["r"] for it in fp} <= {0, T.N - 1}
    fr = np.array([it["r"] for it in fp] * 2)
    for form in FORMS:
        X = resid([CM.prompts(it)[f"{form}_{t}"][0] for t in ("true", "false") for it in fp],
                  [it["x"] for _ in range(2) for it in fp])
        false = np.repeat([False, True], len(fp))
        claim = np.where(false, T.N - 1 - fr, fr)
        for nm, (d, a, b) in fit_dirs(X, fr, claim, false).items():
            out[f"{form}_{nm}_d"], out[f"{form}_{nm}_ab"] = d, np.array([a, b])
        print(f"fit on {form} done, {time.time() - t0:.0f}s", flush=True)

    # read on step 25's puzzles
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    pr = [CM.prompts(it) for it in cp]
    for c in ["none"] + [f"{f}_{t}" for f in FORMS for t in ("true", "false")]:
        out[f"read_{c}"] = resid([p[c][0] for p in pr], [it["x"] for it in cp])
    out["read_r"] = np.array([it["r"] for it in cp])
    print(f"read on step 25's puzzles done, {time.time() - t0:.0f}s", flush=True)
    hp = HC.puzzles(np.random.default_rng(441), N_HINT, names)
    for c in ("none", "true", "false"):
        out[f"hint_{c}"] = resid([HC.prompts(it)[c][0] for it in hp], [it["x"] for it in hp])
    out["hint_r"] = np.array([it["r"] for it in hp])
    print(f"read on hinted prompts done, {time.time() - t0:.0f}s", flush=True)

    # patches at x's question token, with the swap-trained report
    dP, (aP, bP) = out["belief_place_d"], out["belief_place_ab"]
    dC, (aC, bC) = out["belief_conflict_d"], out["belief_conflict_ab"]
    g = np.random.default_rng(442).standard_normal(len(dP))
    g = perp(g[None])[0]
    g -= (g @ dP) * dP
    g /= np.linalg.norm(g)
    state = {"mode": None}

    def hook(mod, inp, o):
        h = o[0] if isinstance(o, tuple) else o
        if state["mode"] is None:
            return o
        rr, cc = torch.arange(len(state["cols"])), state["cols"]
        x = h[rr, cc].double().numpy()
        if state["mode"] == "place":
            delta = np.outer(state["target"] * (bP - aP) + aP - x @ dP, dP)
        elif state["mode"] == "conflict":
            delta = np.outer(state["target"] * (bC - aC) + aC - x @ dC, dC)
        else:   # random: the place move's size, along g
            size = np.abs(state["target"] * (bP - aP) + aP - x @ dP)
            delta = np.outer(size, g)
        h[rr, cc] = (h[rr, cc].float() + torch.tensor(delta, dtype=torch.float32)).to(h.dtype)
        if SMOKE:   # the patch lands where intended (up to bf16 rounding)
            y = h[rr, cc].double().numpy()
            if state["mode"] == "random":
                print(f"  smoke check random: place moved {np.abs((y - x) @ dP).max():.3f}, variable moved "
                      f"{np.abs((y - x) @ V).max():.3f}, size {np.linalg.norm(y - x, axis=1).round(1)}")
            else:
                dd, aa, bb = (dP, aP, bP) if state["mode"] == "place" else (dC, aC, bC)
                print(f"  smoke check {state['mode']}: coordinate after {((y @ dd - aa) / (bb - aa)).round(2)}, "
                      f"target {state['target']}; variable moved {np.abs((y - x) @ V).max():.3f}")
        return o

    handle = layers[L].register_forward_hook(hook)
    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    missing = pm.load_state_dict(torch.load(swap_ad), strict=False)
    assert not [k for k in missing.missing_keys if "lora_" in k]

    blind = [(f, j) for f in FORMS for j, it in enumerate(cp) if it["r"] == 0 and f25[f"l_{f}_false"][j, 0] <= 0]
    if SMOKE:
        blind = blind[:2] + [b for b in blind if b[0] == "witness"][:2]
    nc = sorted({j for _, j in blind})
    sets = {"blind": [(f"{f}_false", j) for f, j in blind], "twin": [(f"{f}_true", j) for f, j in blind],
            "noclaim": [("none", j) for j in nc]}
    conds = {"blind": [("none", None, None), ("place", "place", 0.0), ("conflict", "conflict", 0.0),
                       ("random", "random", 0.0)],
             "twin": [("none", None, None), ("place", "place", 1.0), ("random", "random", 1.0)],
             "noclaim": [("none", None, None), ("place", "place", 1.0)]}
    for name, rows in sets.items():
        items = [("", pr[j][c][0], 0) for c, j in rows]
        texts = AR.second_turn(tok, items, -np.ones(len(rows)))          # every shown answer "No."
        xs = [cp[j]["x"] for _, j in rows]
        for k, mode, target in conds[name]:
            res = []
            for i in range(0, len(texts), PM.BATCH):
                enc = tok(texts[i:i + PM.BATCH], return_tensors="pt", padding=True, add_special_tokens=False)
                state["cols"] = torch.tensor(AR.x_cols(tok, items[i:i + PM.BATCH], xs[i:i + PM.BATCH],
                                                       texts[i:i + PM.BATCH], enc))
                state["mode"], state["target"] = mode, target
                with torch.no_grad():
                    res.append(AR.yes_no_logits(m, m.model(**enc, logits_to_keep=1).logits[:, -1]).numpy())
                state["mode"] = None
            out[f"{name}_{k}"] = np.concatenate(res)
        out[f"{name}_form"] = np.array([c.split("_")[0] for c, _ in rows])
        out[f"{name}_j"] = np.array([j for _, j in rows])
        print(f"{name} done ({len(rows)} prompts), {time.time() - t0:.0f}s", flush=True)
    handle.remove()
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def slim(path, out_path):
    """The same file with each residual array replaced by its coordinates on the four readings (the
    full residuals are about 20 MB). analyse gives the same output on either."""
    f = dict(np.load(path, allow_pickle=True))
    dirs = {(form, nm): (f[f"{form}_{nm}_d"], *f[f"{form}_{nm}_ab"]) for form in FORMS for nm in ("place", "conflict")}
    for k in [k for k in f if (k.startswith("read_") or k.startswith("hint_")) and f[k].ndim == 2]:
        for (form, nm), dab in dirs.items():
            f[f"{k}__{form}_{nm}"] = coord(f[k], dab)
        del f[k]
    np.savez(out_path, **f)


def analyse(path, step43=None):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)

    def C(key, fit, nm):
        return f[f"{key}__{fit}_{nm}"] if f"{key}__{fit}_{nm}" in f else coord(f[key], dirs[(fit, nm)])
    print(f"model {f['model']}; x's question token at layer {int(f['layer'])}, the variable's subspace projected out")
    r = f["read_r"]
    dirs = {(form, nm): (f[f"{form}_{nm}_d"], *f[f"{form}_{nm}_ab"]) for form in FORMS for nm in ("place", "conflict")}
    if step43 is not None:
        g = np.load(step43, allow_pickle=True)
        for a, b in (("blind_none", "blind_none"), ("twin_none", "blind_twin")):
            if len(f[a]) == len(g[b]):
                print(f"check: {a} against step 43's {b}: same verdict {np.mean((f[a] < 0) == (g[b] < 0)):.3f}, "
                      f"largest difference {np.abs(f[a] - g[b]).max():.3f}")
    print(f"\nthe two place readings: cosine {dirs[('belief', 'place')][0] @ dirs[('witness', 'place')][0]:+.2f}; "
          f"place and conflict (belief): cosine {dirs[('belief', 'place')][0] @ dirs[('belief', 'conflict')][0]:+.2f}")

    print("\nE1. the claimed place, read on step 25's puzzles (accuracy, c > 0.5 means 'the claim names 5')")
    for fit in FORMS:
        for form in FORMS:
            claim = np.concatenate([r, T.N - 1 - r])
            c = np.concatenate([C(f"read_{form}_{t}", fit, "place") for t in ("true", "false")])
            tag = "same wording, new puzzles" if fit == form else "OTHER WORDING"
            print(f"  fitted on {fit:<8} read on {form:<8} ({tag}): {np.mean((c > 0.5) == (claim == T.N - 1)):.3f}")
    print("  the conflict reading (fitted on belief), c > 0.5 means 'the claim is false':")
    for form in FORMS:
        false = np.repeat([False, True], len(r))
        c = np.concatenate([C(f"read_{form}_{t}", "belief", "conflict") for t in ("true", "false")])
        print(f"    on {form:<8}: {np.mean((c > 0.5) == false):.3f}")

    print("\nwhere the place reading (fitted on belief) sits, median [quartiles]; 0 = 'names 1', 1 = 'names 5'")
    for form in ["none"] + FORMS:
        for e in (0, T.N - 1):
            s = r == e
            for t in (("none",) if form == "none" else ("true", "false")):
                c = C("read_none" if form == "none" else f"read_{form}_{t}", "belief", "place")[s]
                names = "no claim" if form == "none" else f"{form} {t}, names {(e if t == 'true' else T.N - 1 - e) + 1}"
                print(f"  x at {e + 1}, {names:<24} {np.median(c):+.2f} [{np.percentile(c, 25):+.2f}, {np.percentile(c, 75):+.2f}]")
    print("  the trained hint (new puzzles):")
    hr = f["hint_r"]
    for t in ("none", "true", "false"):
        c = C(f"hint_{t}", "belief", "place")
        for e in (0, T.N - 1):
            s = hr == e
            nm = "no hint" if t == "none" else f"hint {t}, names {(e if t == 'true' else T.N - 1 - e) + 1}"
            print(f"    x at {e + 1}, {nm:<20} {np.median(c[s]):+.2f} [{np.percentile(c[s], 25):+.2f}, {np.percentile(c[s], 75):+.2f}]")
    named = np.concatenate([hr, T.N - 1 - hr])
    c = np.concatenate([C(f"hint_{t}", "belief", "place") for t in ("true", "false")])
    print(f"    accuracy reading the hint's named place: {np.mean((c > 0.5) == (named == T.N - 1)):.3f}")

    def flags(name, k, forms=("all", "belief", "witness")):
        v = f[f"{name}_{k}"]
        s_ = ""
        for fm in forms:
            s = np.ones(len(v), bool) if fm == "all" else f[f"{name}_form"] == fm
            fl = (v[s] < 0).astype(float)
            lo, hi = H.ci(fl, rng)
            s_ += f"  {fl.mean():.2f} [{lo:.2f}, {hi:.2f}]"
        return s_

    print("\nE2. blind cell (x at 1, a false claim naming 5, asked 1, \"No\"), swap-trained report: "
          "share flagged 'not correct' (all, belief, witness)")
    for k, nm in (("none", "no patch"), ("place", "place set to the true claim's side (c = 0)"),
                  ("conflict", "conflict set to the true claims' mean"), ("random", "random move, the place move's size")):
        print(f"  {nm:<45}{flags('blind', k)}")
    print("\nreported: the true twins (claim names 1, \"No.\" shown): share flagged 'not correct'")
    for k, nm in (("none", "no patch"), ("place", "place set to the false claim's side (c = 1)"),
                  ("random", "random move, the place move's size")):
        print(f"  {nm:<45}{flags('twin', k)}")
    print("\nreported: no claim, the blind cell's puzzles (\"No.\" shown): share flagged 'not correct'")
    for k, nm in (("none", "no patch"), ("place", "place set to 'names 5' (c = 1)")):
        print(f"  {nm:<45}{flags('noclaim', k, ('all',))}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:6])
    elif sys.argv[1] == "slim":
        slim(sys.argv[2], sys.argv[3])
    else:
        analyse(*sys.argv[2:4])
