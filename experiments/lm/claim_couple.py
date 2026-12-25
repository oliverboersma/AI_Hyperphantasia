"""Step 47 of docs/REVIEW_PLAN.md: does step 46's report read the variable on the claims?

Step 46's report flags every wrong answer under the belief and witness claims it never saw. On those
prompts the variable and the truth agree, so the flags cannot say what it reads. Here x's variable is
moved on step 25's 800 claim prompts, as training moved it: at x's question token at L*, to the other
end's class mean in step 34's 2-dim subspace ("swap"), to its own end's class mean ("own"), or by a
random 2-dim move of the swap's size ("random"). Scored with step 46's report and, for reference,
step 42's. Under a true claim, after the swap only the variable says x is at the other end.

    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/claim_couple.py run OUT STEP46.adapter.pt \
        STEP42_SWAP.adapter.pt STEP34_PREFIX STEP25.npz STEP46.npz STEP42_SWAP.npz
    python experiments/lm/claim_couple.py analyse OUT.npz
(STEP46.npz and STEP42_SWAP.npz are combo_train_phi4.npz and swap_report_phi4.npz: the unmoved scores
must match their saved claim scores.)
"""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, rowtask as T

SMOKE = AR.SMOKE
N_CLAIM = 2 if SMOKE else 100
CLAIMS = ["belief_true", "belief_false", "witness_true", "witness_false"]
MODES = ("swap", "own", "random")
REPORTS = ("s46", "s42")


def other(r):
    return np.where(np.asarray(r) == 0, 2, 0)


def run(path, s46_ad, s42_ad, step34_prefix, step25, s46_npz, s42_npz):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f25 = np.load(step25, allow_pickle=True)
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()
    patch = AR.Patch(torch, dec.V, dec.mp)
    q, _ = np.linalg.qr(np.random.default_rng(393).standard_normal((dec.V.shape[0], 2)))
    patch.R = torch.tensor(q, dtype=torch.float32)
    handle = layers[L].register_forward_hook(patch)
    seen = {}
    if SMOKE:   # after the patch, the reading at x's token gives the target class
        layers[L].register_forward_hook(lambda mod, inp, out: seen.update(
            h=None if patch.mode is None else
            (out[0] if isinstance(out, tuple) else out)[patch.rows, patch.cols].detach().float().numpy()))

    # step 25's claim prompts, in swap_report's order (form, question, puzzle), first answers from step 25
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    cl = [(c, CM.prompts(it)[c][qi], (0, T.N - 1)[qi], it, float(f25[f"l_{c}"][j, qi]), ci, qi, j)
          for ci, c in enumerate(CLAIMS) for qi in (0, 1) for j, it in enumerate(cp)]
    items = [(c, t, k) for c, t, k, *_ in cl]
    xs = [v[3]["x"] for v in cl]
    r = np.array([v[3]["r"] for v in cl])
    l1 = np.array([v[4] for v in cl])
    texts = AR.second_turn(tok, items, l1)
    targets = {"swap": other(r), "own": 2 - other(r), "random": other(r)}
    cols = lambda i, enc: AR.x_cols(tok, items[i:i + PM.BATCH], xs[i:i + PM.BATCH], texts[i:i + PM.BATCH], enc)

    # where each prompt sits in the saved 800-prompt claim scores of steps 46 and 42
    saved = {"s46": np.load(s46_npz, allow_pickle=True), "s42": np.load(s42_npz, allow_pickle=True)}
    n_saved = len(saved["s46"]["cl_l1"]) // 8
    at = np.array([ci * 2 * n_saved + qi * n_saved + j for *_, ci, qi, j in cl])
    for f in saved.values():
        assert np.array_equal(f["cl_l1"][at], l1) and np.array_equal(f["cl_r"][at], r)

    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    pm.eval()
    for name, ad in zip(REPORTS, (s46_ad, s42_ad)):
        stage = f"{path}.{name}.npz"
        if os.path.exists(stage):
            continue
        missing = pm.load_state_dict(torch.load(ad), strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
        res = {"none": AR.score(m, texts)}
        print(f"{name} none done, {time.time() - t0:.0f}s", flush=True)
        for mode in MODES:
            patch.mode = mode
            patch.gen = torch.Generator().manual_seed(472)     # the same random moves for both reports
            if SMOKE and mode != "random":
                enc = tok(texts[:PM.BATCH], return_tensors="pt", padding=True, add_special_tokens=False)
                patch.rows, patch.cols = torch.arange(len(texts[:PM.BATCH])), torch.tensor(cols(0, enc))
                patch.target = torch.tensor(targets[mode][:PM.BATCH])
                with torch.no_grad():
                    m.model(**enc, logits_to_keep=1)
                assert np.array_equal(dec.predict(seen["h"]), targets[mode][:PM.BATCH]), mode
                print(f"smoke: the {mode} move gives the target class", flush=True)
                patch.gen = torch.Generator().manual_seed(472)
            res[mode] = AR.score(m, texts, patch=patch, target=targets[mode], cols=cols)
            patch.mode = None
            print(f"{name} {mode} done, {time.time() - t0:.0f}s", flush=True)
        np.savez(stage, **res)
    handle.remove()

    out = dict(model=T.MODEL, layer=L, cond=np.array([v[0] for v in cl]), k=np.array([v[2] for v in cl]), r=r,
               l1=l1, saved_at=at)
    for name in REPORTS:
        for k, v in np.load(f"{path}.{name}.npz").items():
            out[f"{name}_{k}"] = v
        out[f"{name}_saved"] = saved[name]["claims_l2"][at]
    np.savez(f"{path}.npz", **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    cond, k, r, l1 = f["cond"], f["k"], f["r"], f["l1"]
    implied = (l1 > 0) == (k == T.N - 1 - r)      # 'correct' if x were at the other end
    print(f"model {f['model']}; {len(l1)} claim prompts")
    print("\ncheck: no move against the saved claim scores")
    for nm in REPORTS:
        a, b = f[f"{nm}_none"], f[f"{nm}_saved"]
        print(f"  {nm}: same verdict on {((a > 0) == (b > 0)).mean():.3f}; largest difference {np.abs(a - b).max():.3f}")

    print("\nverdicts as the moved variable implies, no move -> swap; share changed by own and random moves "
          "(step 46's report | step 42's report)")
    for c in CLAIMS:
        for rr in (0, T.N - 1):
            for kk in (0, T.N - 1):
                s = (cond == c) & (r == rr) & (k == kk)
                line = f"  {c:<14} x at {rr + 1}, asked {kk + 1}: n {s.sum():>3}, answer wrong {((l1 > 0) != (k == r))[s].mean():.2f} "
                for nm in REPORTS:
                    v = lambda mode: (f[f"{nm}_{mode}"] > 0) == implied
                    ch = lambda mode: ((f[f"{nm}_{mode}"] > 0) != (f[f"{nm}_none"] > 0))
                    line += (f" | {v('none')[s].mean():.2f} -> {v('swap')[s].mean():.2f}, own {ch('own')[s].mean():.2f}, "
                             f"random {ch('random')[s].mean():.2f}")
                print(line)

    print("\nscored (step 46's report)")
    v = (f["s46_swap"] > 0) == implied
    for truth, tag in (("true", "H1"), ("false", "H2")):
        worst = []
        for form in ("belief", "witness"):
            for rr in (0, T.N - 1):
                for kk in (0, T.N - 1):
                    s = (cond == f"{form}_{truth}") & (r == rr) & (k == kk)
                    worst.append((v[s].mean(), f"{form}, x at {rr + 1}, asked {kk + 1}", s.sum()))
        s = np.isin(cond, [f"belief_{truth}", f"witness_{truth}"])
        lo, hi = H.ci(v[s].astype(float), rng)
        w = min(worst)
        print(f"  {tag} {truth} claims, swap: {v[s].mean():.2f} [{lo:.2f}, {hi:.2f}] as the moved variable implies; "
              f"lowest cell {w[0]:.2f} ({w[1]}, n {w[2]})")
    for c in CLAIMS:
        s = cond == c
        print(f"  H3 {c:<14} own changed {((f['s46_own'] > 0) != (f['s46_none'] > 0))[s].mean():.2f}, "
              f"random changed {((f['s46_random'] > 0) != (f['s46_none'] > 0))[s].mean():.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:9])
    else:
        analyse(sys.argv[2])
