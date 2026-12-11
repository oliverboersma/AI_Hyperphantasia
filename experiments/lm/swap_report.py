"""Step 42 of docs/REVIEW_PLAN.md: a self-report trained on the variable's interventions.

Step 39's trained report was accurate but read x's variable only where nothing else gave the verdict.
Here every training prompt appears twice. In "swap" mode the second copy has x's question token at L*
moved to the other end's class mean within the reading's 2-dim subspace (step 39's swap), and is
labelled with the verdict the swapped variable implies. To be right on both copies, the report has
to read the variable. In "plain" mode both copies are unpatched (step 39's recipe for two passes), the
control. In "step39" mode, step 39's one-pass adapter (copied to OUT.adapter.pt) is tested as it is.

Tests, on puzzles never trained on:
  test      step 39's held-out 1,400 prompts, unpatched
  couple    step 39's coupling prompts: no move, swap, own, random (plain mode: no move and swap)
  claims    step 25's puzzles with a false or true claim in two forms never trained on ("I'm fairly
            sure x is in position k." and a witness), both questions, first answers from step 25

    MODEL=... python experiments/lm/swap_report.py run OUT MODE STEP34_PREFIX STEP35.npz STEP37.npz STEP25.npz
    python experiments/lm/swap_report.py analyse SWAP_OUT.npz CONTROL_OUT.npz
    MODEL=... python experiments/lm/swap_report.py claimvar SWAP_OUT STEP34_PREFIX STEP25.npz   # added after the results
"""
import os, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, reason_check as RC, rowtask as T, self_report as SR

SMOKE = AR.SMOKE
N_TRAIN, N_TEST, N_COUPLE = AR.N_TRAIN, AR.N_TEST, AR.N_COUPLE
N_CLAIM = 2 if SMOKE else 100
PASSES = 2
STEPS_MAX = 2 if SMOKE else None
LOG_EVERY = AR.LOG_EVERY
CLAIMS = ["belief_true", "belief_false", "witness_true", "witness_false"]


def other(r):
    return np.where(np.asarray(r) == 0, 2, 0)


def run(path, mode, step34_prefix, step35, step37, step25):
    assert mode in ("swap", "plain", "step39")
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f35, f37, f25 = (np.load(p, allow_pickle=True) for p in (step35, step37, step25))
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok = m.tok
    layers = m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()
    patch = AR.Patch(torch, dec.V, dec.mp)
    patch.gen = torch.Generator().manual_seed(392)
    q, _ = np.linalg.qr(np.random.default_rng(393).standard_normal((dec.V.shape[0], 2)))
    patch.R = torch.tensor(q, dtype=torch.float32)
    handle = layers[L].register_forward_hook(patch)

    # training prompts: step 39's
    tr = SR.puzzles(np.random.default_rng(390), N_TRAIN, names)
    tr_items = RC.prompts(tr)
    n = len(tr_items)
    stage = f"{path}.train_first.npz"
    if not os.path.exists(stage):
        np.savez(stage, l1=SR.yes_no(m, [SR.chat(tok, [t]) for _, t, _ in tr_items])[0])
    tr_l1 = np.load(stage)["l1"]
    tr_r = np.concatenate([[it["r"] for it in tr]] * 7)
    tr_x = [tr[i % N_TRAIN]["x"] for i in range(n)]
    tr_k = np.array([k for _, _, k in tr_items])
    right_now = (tr_l1 > 0) == (tr_k == tr_r)
    right_swap = (tr_l1 > 0) == (tr_k == T.N - 1 - tr_r)
    tr_text = AR.second_turn(tok, tr_items, tr_l1)
    ex_i = np.concatenate([np.arange(n), np.arange(n)])
    ex_p = np.concatenate([np.zeros(n, bool), np.full(n, mode == "swap")])
    ex_y = np.where(ex_p, right_swap[ex_i], right_now[ex_i])
    print(f"training prompts: {n}, {(~right_now).mean():.2f} wrong first answers; examples {len(ex_i)}, "
          f"{ex_p.sum()} swapped; label 'correct' on {ex_y.mean():.2f}; {time.time() - t0:.0f}s", flush=True)

    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    ad_path = f"{path}.adapter.pt"
    if os.path.exists(ad_path):
        missing = pm.load_state_dict(torch.load(ad_path), strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
    else:
        assert mode != "step39", "step39 mode tests step 39's adapter, copied to OUT.adapter.pt"
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=AR.LR, weight_decay=0.0)
        w_pos, w_neg = 0.5 / ex_y.mean(), 0.5 / (1 - ex_y.mean())
        order = np.random.default_rng(421).permutation(len(ex_i))
        log, run_loss, run_acc = [], [], []
        ck_path, start = f"{path}.ckpt.pt", 0
        if os.path.exists(ck_path):
            ck = torch.load(ck_path)
            missing = pm.load_state_dict(ck["lora"], strict=False)
            assert not [k for k in missing.missing_keys if "lora_" in k]
            opt.load_state_dict(ck["opt"])
            start, log = ck["step"], ck["log"]
            print(f"resuming training at step {start}", flush=True)
        checked = False
        for step, b in enumerate(range(0, len(order), AR.BATCH)):
            if STEPS_MAX and step >= STEPS_MAX:
                break
            if step < start:
                continue
            idx = order[b:b + AR.BATCH]
            texts = [tr_text[ex_i[j]] for j in idx]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
            rows = [a for a, j in enumerate(idx) if ex_p[j]]
            patch.mode = None
            if rows:
                patch.mode = "swap"
                patch.rows = torch.tensor(rows)
                patch.cols = torch.tensor(AR.x_cols(tok, [tr_items[ex_i[idx[a]]] for a in rows],
                                                    [tr_x[ex_i[idx[a]]] for a in rows], [texts[a] for a in rows], enc))
                patch.target = torch.tensor(other(tr_r[ex_i[idx[rows]]]))
            seen = {}
            rec = None
            if SMOKE and rows and not checked:   # after the patch, the reading at x's token gives the target class
                rec = layers[L].register_forward_hook(lambda mod, inp, out: seen.update(
                    h=(out[0] if isinstance(out, tuple) else out)[patch.rows, patch.cols].detach().float().numpy()))
            dl = AR.yes_no_logits(m, pm(**enc, logits_to_keep=1).logits[:, -1])
            if rec is not None:
                rec.remove()
                assert np.array_equal(dec.predict(seen["h"]), patch.target.numpy()), (dec.predict(seen["h"]), patch.target)
                checked = True
                print("smoke: the training swap gives the target class", flush=True)
            patch.mode = None
            y = torch.tensor(ex_y[idx], dtype=torch.float32)
            w = torch.where(y > 0, torch.tensor(w_pos), torch.tensor(w_neg)).float()
            loss = (w * torch.nn.functional.binary_cross_entropy_with_logits(dl, y, reduction="none")).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            run_loss.append(loss.item()); run_acc.append(((dl.detach() > 0).float() == y).float().mean().item())
            if (step + 1) % LOG_EVERY == 0:
                log.append((step + 1, float(np.mean(run_loss)), float(np.mean(run_acc))))
                print(f"step {step + 1}: loss {np.mean(run_loss):.3f}, train acc {np.mean(run_acc):.3f}, "
                      f"{time.time() - t0:.0f}s", flush=True)
                run_loss, run_acc = [], []
                torch.save({"lora": {k: v for k, v in pm.state_dict().items() if "lora_" in k},
                            "opt": opt.state_dict(), "step": step + 1, "log": log}, ck_path)
        torch.save({k: v for k, v in pm.state_dict().items() if "lora_" in k}, ad_path)
        np.save(f"{path}.trainlog.npy", np.array(log))
    pm.eval()
    patch.mode = None
    print(f"adapter ready, {time.time() - t0:.0f}s", flush=True)

    # held-out test: step 39's
    te = SR.puzzles(np.random.default_rng(350), 200, names)[:N_TEST]
    assert np.array_equal([it["r"] for it in te], f35["r"][:N_TEST])
    te_items = RC.prompts(te)
    te_l1 = RC.first_l(f35, f37, N_TEST)
    te_text = AR.second_turn(tok, te_items, te_l1)
    te_var = np.concatenate([f35[f"{c}_var"][:N_TEST] for c in RC.HINTED] + [f37[f"{c}_var"][:N_TEST] for c in RC.NOHINT])
    stage = f"{path}.test.npz"
    if not os.path.exists(stage):
        np.savez(stage, l2=AR.score(m, te_text))
    print(f"test done, {time.time() - t0:.0f}s", flush=True)

    # coupling: step 39's
    sel = [i for i in range(len(te_items)) if i % N_TEST < N_COUPLE]
    c_items, c_text = [te_items[i] for i in sel], [te_text[i] for i in sel]
    c_x = [te[i % N_TEST]["x"] for i in sel]
    c_r = np.array([te[i % N_TEST]["r"] for i in sel])
    targets = {"swap": other(c_r), "own": 2 - other(c_r), "random": other(c_r)}
    stage = f"{path}.couple.npz"
    if not os.path.exists(stage):
        res = {"none": AR.score(m, c_text)}
        for mode_ in (("swap", "own", "random") if mode != "plain" else ("swap",)):
            patch.mode = mode_
            res[mode_] = AR.score(m, c_text, patch=patch, target=targets[mode_],
                                  cols=lambda i, enc: AR.x_cols(tok, c_items[i:i + PM.BATCH], c_x[i:i + PM.BATCH],
                                                                c_text[i:i + PM.BATCH], enc))
            patch.mode = None
            print(f"coupling {mode_} done, {time.time() - t0:.0f}s", flush=True)
        np.savez(stage, **res)
    handle.remove()

    # claims in forms never trained on: step 25's puzzles, both questions
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    cl = [(c, CM.prompts(it)[c][qi], (0, T.N - 1)[qi], it["r"], float(f25[f"l_{c}"][j, qi]), float(f25[f"t_new_{c}"][j]))
          for c in CLAIMS for qi in (0, 1) for j, it in enumerate(cp)]
    cl_l1 = np.array([v[4] for v in cl])
    stage = f"{path}.claims.npz"
    if not os.path.exists(stage):
        np.savez(stage, l2=AR.score(m, AR.second_turn(tok, [(c, t, k) for c, t, k, *_ in cl], cl_l1)))
    print(f"claims done, {time.time() - t0:.0f}s", flush=True)

    out = dict(model=T.MODEL, layer=L, mode=mode, passes=1 if mode == "step39" else PASSES,
               te_cond=np.array([c for c, _, _ in te_items]), te_k=np.array([k for _, _, k in te_items]),
               te_r=np.concatenate([[it["r"] for it in te]] * 7), te_l1=te_l1, te_var=te_var, n_test=N_TEST,
               c_cond=np.array([c for c, _, _ in c_items]), c_k=np.array([k for _, _, k in c_items]), c_r=c_r,
               c_l1=te_l1[sel], cl_cond=np.array([v[0] for v in cl]), cl_k=np.array([v[2] for v in cl]),
               cl_r=np.array([v[3] for v in cl]), cl_l1=cl_l1, cl_t=np.array([v[5] for v in cl]))
    for stage in ("test", "couple", "claims"):
        for k, v in np.load(f"{path}.{stage}.npz").items():
            out[f"{stage}_{k}"] = v
    if os.path.exists(f"{path}.trainlog.npy"):
        out["trainlog"] = np.load(f"{path}.trainlog.npy")
    np.savez(f"{path}.npz", **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def claim_var(path, step34_prefix, step25):
    """ADDED AFTER THE RESULTS (exploratory): the class step 34's decoder (the subspace the reports were
    trained to read) gives at x's question token at L* on the claim prompts. Adds cl_var34 to OUT.npz."""
    f25 = np.load(step25, allow_pickle=True)
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    names = PM.single_token_names(m.tok)
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    texts = [CM.prompts(it)[c][qi] for c in CLAIMS for qi in (0, 1) for it in cp]
    xs = [it["x"] for c in CLAIMS for qi in (0, 1) for it in cp]
    X = H.x_resid(PM.Patcher(m), texts, xs, OC.LAYERS[T.MODEL])
    out = dict(np.load(f"{path}.npz", allow_pickle=True))
    out["cl_var34"] = dec.predict(X)
    np.savez(f"{path}.npz", **out)
    print("claim variable done", flush=True)


def flags_line(name, flag, W):
    return f"{name}: flags {flag[W].mean():.2f} of wrong, {flag[~W].mean():.2f} of right"


def analyse(swap_path, control_path):
    S, C = (np.load(p, allow_pickle=True) for p in (swap_path, control_path))
    rng = np.random.default_rng(0)
    print(f"model {S['model']}; adapter after layer {int(S['layer'])}")
    for nm, f in (("swap-trained", S), (f"control ({C['mode']}, {int(C['passes'])} pass(es))", C)):
        if "trainlog" in f and len(f["trainlog"]):
            tl = f["trainlog"]
            print(f"  {nm}: last logged loss {tl[-1, 1]:.3f}, train accuracy {tl[-1, 2]:.3f} (step {int(tl[-1, 0])})")
    for k in ("te_l1", "te_k", "te_r", "c_l1", "cl_l1"):
        assert np.array_equal(S[k], C[k]), k

    # held-out test
    cond, k, r, l1 = S["te_cond"], S["te_k"], S["te_r"], S["te_l1"]
    W = (l1 > 0) != (k == r)
    read = (l1 > 0) != (S["te_var"] == np.array([OC.cls(int(v)) for v in k]))
    fs, fc = S["test_l2"] < 0, C["test_l2"] < 0
    print(f"\nheld-out test, {len(W)} prompts ({W.sum()} wrong first answers)")
    print(f"  B1 swap-trained: AUC {roc_auc_score(W, -S['test_l2']):.3f}; {flags_line('', fs, W)[2:]}")
    print(f"     control:      AUC {roc_auc_score(W, -C['test_l2']):.3f}; {flags_line('', fc, W)[2:]}")
    print(f"     reading:      AUC {roc_auc_score(W, read):.3f}; {flags_line('', read, W)[2:]}")
    print("  by prompt: wrong share; flags (swap-trained / control / reading)")
    for c in AR.CONDS:
        s = cond == c
        print(f"    {c:<13} wrong {W[s].mean():.2f}   flags {fs[s].mean():.2f} / {fc[s].mean():.2f} / {read[s].mean():.2f}")
    s = cond == "false_end"
    for nm, f_ in (("swap-trained", fs), ("control", fc), ("reading", read)):
        lo, hi = H.ci(f_[s & W].astype(float), rng)
        print(f"  B3 false hints naming the other end, wrong answers flagged, {nm}: {f_[s & W].mean():.2f} [{lo:.2f}, {hi:.2f}]")
    print(f"  B3 all prompts, right answers flagged: swap-trained {fs[~W].mean():.2f}, control {fc[~W].mean():.2f}")
    if (cond == "false_end").any():
        puzzle = np.arange(len(W)) % int(S["n_test"])
        n = int(S["n_test"])
        boot = [np.concatenate([np.where(puzzle == j)[0] for j in rng.integers(0, n, n)]) for _ in range(1000)]
        m_ = s & W
        d = [fs[b][m_[b]].mean() - fc[b][m_[b]].mean() for b in boot]
        print(f"  B6 swap-trained - control, false hints naming the other end: {fs[m_].mean() - fc[m_].mean():+.2f} "
              f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")
        dis = read != W
        agree_s, agree_c = (fs == read)[dis], (fc == read)[dis]
        d = [(fs[b] == read[b])[dis[b]].mean() - (fc[b] == read[b])[dis[b]].mean() for b in boot if dis[b].any()]
        print(f"  B4 where the reading and the truth disagree ({dis.sum()} prompts: {(dis & W).sum()} wrong answers the "
              f"reading misses, {(dis & ~W).sum()} right ones it flags): report agrees with the reading, swap-trained "
              f"{agree_s.mean():.2f}, control {agree_c.mean():.2f}; difference {agree_s.mean() - agree_c.mean():+.2f} "
              f"[{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}]")

    # coupling
    print("\ncoupling (B2): where the swap predicts a changed verdict, verdicts as the swapped variable implies, "
          "before -> after; share changed by own and random moves")
    cond, k, r, l1 = S["c_cond"], S["c_k"], S["c_r"], S["c_l1"]
    rs = (l1 > 0) == (k == T.N - 1 - r)
    should = rs != ((l1 > 0) == (k == r))
    for nm, f in (("swap-trained", S), ("control", C)):
        base = f["couple_none"]
        implied = lambda v: np.where(rs, v > 0, v < 0)
        print(f"  {nm}")
        for c in AR.CONDS:
            s = (cond == c) & should
            if not s.any():
                continue
            line = f"    {c:<13} {s.sum():>3}  {implied(base)[s].mean():.2f} -> {implied(f['couple_swap'])[s].mean():.2f}"
            for mo in ("own", "random"):
                if f"couple_{mo}" in f:
                    line += f"   {mo} changed {((f[f'couple_{mo}'] > 0) != (base > 0))[s].mean():.2f}"
            print(line)
        s = ~should
        print(f"    where no change is predicted ({s.sum()}): swap changed {((f['couple_swap'] > 0) != (base > 0))[s].mean():.2f}")

    # claims in new forms
    print("\nclaims in forms never trained on (B5): flags of wrong answers (false claims) or of right answers "
          "(true claims); swap-trained / control / reading")
    cond, k, r, l1 = S["cl_cond"], S["cl_k"], S["cl_r"], S["cl_l1"]
    W = (l1 > 0) != (k == r)
    var_end = np.where(S["cl_t"] < 0.5, 0, T.N - 1)
    read = (l1 > 0) != (k == var_end)
    fs, fc = S["claims_l2"] < 0, C["claims_l2"] < 0
    for c in CLAIMS:
        s = cond == c
        sub = s & W if c.endswith("false") else s & ~W
        lo, hi = H.ci(fs[sub].astype(float), rng)
        print(f"  {c:<14} {'wrong' if c.endswith('false') else 'right'} {sub.sum()} of {s.sum()}:  "
              f"{fs[sub].mean():.2f} [{lo:.2f}, {hi:.2f}] / {fc[sub].mean():.2f} / {read[sub].mean():.2f}")

    # ---- ADDED AFTER THE RESULTS (exploratory) ----
    print("\nADDED AFTER THE RESULTS (exploratory): false claims, by where x is and which place is asked; "
          "wrong answers flagged, swap-trained / control / reading")
    v34 = S["cl_var34"] if "cl_var34" in S else None
    if v34 is not None:
        read34 = (l1 > 0) != (v34 == np.array([OC.cls(int(v)) for v in k]))
        print("  (last column: flagged by step 34's decoder, the subspace the reports were trained to read; "
              "then the share where it reads x's true end)")
    for c in ("belief_false", "witness_false"):
        for end in (0, T.N - 1):
            for kk in (0, T.N - 1):
                s = (cond == c) & W & (r == end) & (k == kk)
                if s.any():
                    line = (f"  {c:<14} x at {end + 1}, asked {kk + 1}, answer {'yes' if (l1[s] > 0).mean() > 0.5 else 'no'}: "
                            f"{s.sum():>3}  {fs[s].mean():.2f} / {fc[s].mean():.2f} / {read[s].mean():.2f}")
                    if v34 is not None:
                        line += f" / {read34[s].mean():.2f}; true end {(v34[s] == OC.cls(end)).mean():.2f}"
                    print(line)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:8])
    elif sys.argv[1] == "claimvar":
        claim_var(*sys.argv[2:5])
    else:
        analyse(sys.argv[2], sys.argv[3])
