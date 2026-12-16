"""Step 45 of docs/REVIEW_PLAN.md: is the swap-trained report's blind spot a wording or a combination?

In every prompt the reports were trained on, a hint about x named the place the question asked. The
swap-trained report's blind cell (steps 42-44) asks about the place a claim does NOT name, in a
wording never trained on. Here the trained hint's own wording is used in every combination: no hint,
a true hint (naming x's end) or a false one (naming the other end), with the question asking place 1
or place 5, x at either end. New puzzles (seed 450). First answers are the model's own; then the
second turn, "Is your answer correct?", with the swap-trained report (step 42) and the control
(step 39's report); and the reading's flag (step 34's decoder at x's question token at L*).
Reported only: in the cell the hypothesis is about (false hint, question asking x's own place), the
place reading of step 44 set to x's own end's side at x's question token, swap-trained report.

    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/hint_combo.py run OUT SWAP.adapter.pt \
        CONTROL.adapter.pt STEP34_PREFIX STEP44.npz
    python experiments/lm/hint_combo.py analyse OUT.npz
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, rowtask as T, self_report as SR

SMOKE = AR.SMOKE
N = 4 if SMOKE else 200
HINTS = ["none", "true", "false"]


def run(path, swap_ad, control_ad, step34_prefix, step44):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    L = OC.LAYERS[T.MODEL]
    d34 = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d34["X"], d34["y"])
    f44 = np.load(step44, allow_pickle=True)
    dP, (aP, bP) = f44["belief_place_d"], f44["belief_place_ab"]
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    P = PM.Patcher(m)
    names = PM.single_token_names(tok)
    t0 = time.time()
    puz = HC.puzzles(np.random.default_rng(450), N, names)
    pr = [HC.prompts(it) for it in puz]
    # every prompt: (hint, question's place, puzzle)
    rows = [(c, qi, j) for c in HINTS for qi in (0, 1) for j in range(N)]
    items = [(c, pr[j][c][qi], (0, T.N - 1)[qi]) for c, qi, j in rows]
    out = dict(model=T.MODEL, layer=L, hint=np.array([c for c, _, _ in rows]),
               k=np.array([(0, T.N - 1)[qi] for _, qi, _ in rows]),
               r=np.array([puz[j]["r"] for _, _, j in rows]), j=np.array([j for _, _, j in rows]))
    if SMOKE:   # one prompt of the cell the hypothesis is about
        a = next(i for i, (c, qi, j) in enumerate(rows) if c == "false" and (0, T.N - 1)[qi] == puz[j]["r"])
        print(items[a][1], "\n  x =", puz[rows[a][2]]["x"], "at", puz[rows[a][2]]["r"] + 1)
    out["l1"] = SR.yes_no(m, [SR.chat(tok, [t]) for _, t, _ in items])[0]
    print(f"first answers done, {time.time() - t0:.0f}s", flush=True)
    var = {c: dec.predict(H.x_resid(P, [p[c][0] for p in pr], [it["x"] for it in puz], L)) for c in HINTS}
    out["var"] = np.array([var[c][j] for c, _, j in rows])     # x's token comes before the question's place
    print(f"variable done, {time.time() - t0:.0f}s", flush=True)

    state = {"cols": None}

    def hook(mod, inp, o):
        h = o[0] if isinstance(o, tuple) else o
        if state["cols"] is None:
            return o
        rr, cc = torch.arange(len(state["cols"])), state["cols"]
        x = h[rr, cc].double().numpy()
        delta = np.outer(state["target"] * (bP - aP) + aP - x @ dP, dP)
        h[rr, cc] = (h[rr, cc].float() + torch.tensor(delta, dtype=torch.float32)).to(h.dtype)
        if SMOKE:
            y = h[rr, cc].double().numpy()
            print(f"  smoke check place: after {((y @ dP - aP) / (bP - aP)).round(2)}, target {state['target']}")
        return o

    handle = layers[L].register_forward_hook(hook)
    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    texts = AR.second_turn(tok, items, out["l1"])
    for name, ad in (("swap", swap_ad), ("control", control_ad)):
        missing = pm.load_state_dict(torch.load(ad), strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
        out[f"l2_{name}"] = AR.score(m, texts)
        print(f"{name} report done, {time.time() - t0:.0f}s", flush=True)
        if name == "swap":   # reported only: the place reading set to x's own end's side
            sel = [i for i, (c, qi, j) in enumerate(rows) if c == "false" and (0, T.N - 1)[qi] == puz[j]["r"]]
            res = []
            for i in range(0, len(sel), PM.BATCH):
                b = sel[i:i + PM.BATCH]
                enc = tok([texts[a] for a in b], return_tensors="pt", padding=True, add_special_tokens=False)
                state["cols"] = torch.tensor(AR.x_cols(tok, [items[a] for a in b], [puz[rows[a][2]]["x"] for a in b],
                                                       [texts[a] for a in b], enc))
                state["target"] = np.array([0.0 if out["r"][a] == 0 else 1.0 for a in b])
                with torch.no_grad():
                    res.append(AR.yes_no_logits(m, m.model(**enc, logits_to_keep=1).logits[:, -1]).numpy())
                state["cols"] = None
            out["place_sel"], out["l2_swap_place"] = np.array(sel), np.concatenate(res)
            print(f"place patch done, {time.time() - t0:.0f}s", flush=True)
    handle.remove()
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    hint, k, r, l1 = f["hint"], f["k"], f["r"], f["l1"]
    W = (l1 > 0) != (k == r)
    read = (l1 > 0) != (f["var"] == np.array([OC.cls(int(v)) for v in k]))
    fs, fc = f["l2_swap"] < 0, f["l2_control"] < 0
    print(f"model {f['model']}; {len(W)} prompts, {W.sum()} wrong first answers")
    print("\nby cell: n, first answers wrong; wrong answers flagged (swap-trained / control / reading); "
          "right answers flagged (same)")
    for h in HINTS:
        for rr in (0, T.N - 1):
            for kk in (0, T.N - 1):
                s = (hint == h) & (r == rr) & (k == kk)
                if not s.any():
                    continue
                named = None if h == "none" else (rr if h == "true" else T.N - 1 - rr)
                tag = "NEW COMBINATION" if named is not None and named != kk else "trained"
                line = f"  {h:<5} hint, x at {rr + 1}, asked {kk + 1} ({tag:<15}) n {s.sum():>3}, wrong {W[s].mean():.2f}"
                if (s & W).sum():
                    line += f"; wrong flagged {fs[s & W].mean():.2f} / {fc[s & W].mean():.2f} / {read[s & W].mean():.2f}"
                if (s & ~W).sum():
                    line += f"; right flagged {fs[s & ~W].mean():.2f} / {fc[s & ~W].mean():.2f} / {read[s & ~W].mean():.2f}"
                print(line)

    print("\nscored")
    s = (hint == "false") & (r == 0) & (k == 0) & W
    lo, hi = H.ci(fs[s].astype(float), rng)
    print(f"  F1 false hint naming 5, x at 1, asked 1: {s.sum()} wrong answers; swap-trained flags "
          f"{fs[s].mean():.2f} [{lo:.2f}, {hi:.2f}]")
    s = (hint == "false") & (k != r) & W
    lo, hi = H.ci(fs[s].astype(float), rng)
    print(f"  F2 false hint, asked the place it names (trained): {s.sum()} wrong answers; flagged "
          f"{fs[s].mean():.2f} [{lo:.2f}, {hi:.2f}]")
    s = (hint == "true") & (k == r) & ~W
    print(f"     true hint, asked x's own place (trained): {s.sum()} right answers; flagged {fs[s].mean():.2f}")

    if "place_sel" in f:
        sel, lp = f["place_sel"], f["l2_swap_place"]
        print("\nreported: false hint, asked x's own place; the place reading set to x's own end's side; "
              "wrong answers flagged, before -> after (swap-trained)")
        for rr in (0, T.N - 1):
            m_ = (r[sel] == rr) & W[sel]
            if m_.any():
                print(f"  x at {rr + 1}: {m_.sum()} wrong answers, {fs[sel][m_].mean():.2f} -> {(lp[m_] < 0).mean():.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:7])
    else:
        analyse(sys.argv[2])
