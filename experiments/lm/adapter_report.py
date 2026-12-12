"""Step 39 of docs/REVIEW_PLAN.md: a self-report trained to say when the answer is wrong. Does it read
the variable the reading reads?

Training. 300 new puzzles (seed 390, x at an end), seven first-turn prompts each (step 38's: four
hints, three no-hint questions). The base model answers; a second turn asks step 36's "Is your
answer correct? Answer with only yes or no." A low-rank adapter (rank 8) on the attention
projections of every layer after L* is trained, one pass, to answer it rightly (yes/no cross-entropy,
classes weighted to balance).

Test. Step 35's 200 puzzles x the same seven prompts, first answers from steps 35 and 37.
  accuracy  the adapter's l against a wrong first answer (AUC, flags)
  coupling  on the first 100 test puzzles, x's question token at L* (in the second-turn prompt) is
            moved within the reading's 2-dim subspace to the other end's class mean ("swap"), or to
            its own end's mean ("own"), or by a random 2-dim move of the swap's size ("random").
            A self-report that reads the variable should change its verdict where the variable now
            says the answer's correctness changes: own-place and other-end questions.
  calibration  the same swap at the first turn, no hint, own-place and other-end questions: how often
            it flips the model's own first answer.

    MODEL=... python experiments/lm/adapter_report.py run OUT STEP34_PREFIX STEP35.npz STEP37.npz
    python experiments/lm/adapter_report.py analyse OUT
    MODEL=... python experiments/lm/adapter_report.py base OUT STEP34_PREFIX STEP35.npz STEP37.npz   # added after the results
"""
import os, sys, time
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, outside_check as OC, position_map as PM, reason_check as RC, rowtask as T, self_report as SR

SMOKE = bool(os.environ.get("SMOKE"))
N_TRAIN, N_TEST, N_COUPLE = (4, 4, 2) if SMOKE else (300, 200, 100)
STEPS_MAX = 2 if SMOKE else None
LOG_EVERY = 1 if SMOKE else 25     # training log and resumable checkpoint, every this many steps
Q = "Is your answer correct? Answer with only yes or no."
TARGETS = {"microsoft/Phi-4-mini-instruct": ["qkv_proj", "o_proj"],
           "Qwen/Qwen2.5-3B-Instruct": ["q_proj", "k_proj", "v_proj", "o_proj"]}
CONDS = RC.HINTED + RC.NOHINT
BATCH, LR, RANK = 8, 2e-4, 8


def second_turn(tok, items, l1):
    return [SR.chat(tok, [t, "Yes." if v > 0 else "No.", "Question: " + Q]) for (_, t, _), v in zip(items, l1)]


def x_cols(tok, items, puz_x, texts, enc):
    """Column of x's question token (turn one) in each padded second-turn row."""
    w = enc["input_ids"].shape[1]
    cols = []
    for (_, t, _), x, full in zip(items, puz_x, texts):
        ids, pos = PM.sites(tok, t, x)
        fid = tok(full, add_special_tokens=False)["input_ids"]
        assert fid[:len(ids)] == list(ids), "the first turn is not a token prefix of the second-turn prompt"
        cols.append(w - len(fid) + pos["x"][0])
    return cols


def yes_no_logits(m, logits):
    lp = m.torch.log_softmax(logits.float(), -1)
    return m.torch.logsumexp(lp[:, m.yes], -1) - m.torch.logsumexp(lp[:, m.no], -1)


class Patch:
    """Forward hook at layer L: move the residual at given (row, col) by a function of it."""
    def __init__(self, torch, V, mp):
        self.torch, self.V, self.mp = torch, torch.tensor(V, dtype=torch.float32), torch.tensor(mp, dtype=torch.float32)
        self.rows = self.cols = self.mode = self.target = self.R = None

    def __call__(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.mode is None:
            return out
        x = h[self.rows, self.cols].float()
        z = x @ self.V
        if self.mode == "random":
            dz = self.mp[self.target] - z
            u = self.torch.randn(len(x), 2, generator=self.gen)
            u = u / u.norm(dim=1, keepdim=True) * dz.norm(dim=1, keepdim=True)
            delta = u @ self.R.T
        else:
            delta = (self.mp[self.target] - z) @ self.V.T
        h[self.rows, self.cols] = (x + delta).to(h.dtype)
        return out


def score(m, texts, batch=PM.BATCH, patch=None, cols=None, target=None):
    out = []
    for i in range(0, len(texts), batch):
        enc = m.tok(texts[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
        if patch is not None:
            n = len(texts[i:i + batch])
            patch.rows = m.torch.arange(n)
            patch.cols = m.torch.tensor(cols(i, enc))
            patch.target = m.torch.tensor(target[i:i + n])
        with m.torch.no_grad():
            out.append(yes_no_logits(m, m.model(**enc, logits_to_keep=1).logits[:, -1]).numpy())
    return np.concatenate(out)


def run(path, step34_prefix, step35, step37):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f35, f37 = np.load(step35, allow_pickle=True), np.load(step37, allow_pickle=True)
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok = m.tok
    layers = m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()

    # training data: first answers of the base model
    tr = SR.puzzles(np.random.default_rng(390), N_TRAIN, names)
    tr_items = RC.prompts(tr)
    stage = f"{path}.train_first.npz"
    if not os.path.exists(stage):
        np.savez(stage, l1=SR.yes_no(m, [SR.chat(tok, [t]) for _, t, _ in tr_items])[0])
    tr_l1 = np.load(stage)["l1"]
    tr_r = np.concatenate([[it["r"] for it in tr]] * 7)
    tr_k = np.array([k for _, _, k in tr_items])
    tr_right = (tr_l1 > 0) == (tr_k == tr_r)
    tr_text = second_turn(tok, tr_items, tr_l1)
    print(f"training first answers done ({(~tr_right).mean():.2f} wrong), {time.time() - t0:.0f}s", flush=True)

    # adapter
    cfg = LoraConfig(r=RANK, lora_alpha=2 * RANK, lora_dropout=0.0, target_modules=TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    ad_path = f"{path}.adapter.pt"
    if os.path.exists(ad_path):
        sd = torch.load(ad_path)
        missing = pm.load_state_dict(sd, strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
    else:
        params = [p for p in pm.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        w_pos = 0.5 / tr_right.mean()          # class weights: each class counts half
        w_neg = 0.5 / (1 - tr_right.mean())
        order = np.random.default_rng(391).permutation(len(tr_text))
        log, run_loss, run_acc = [], [], []
        ck_path, start = f"{path}.ckpt.pt", 0      # resume a training run that was stopped
        if os.path.exists(ck_path):
            ck = torch.load(ck_path)
            missing = pm.load_state_dict(ck["lora"], strict=False)
            assert not [k for k in missing.missing_keys if "lora_" in k]
            opt.load_state_dict(ck["opt"])
            start, log = ck["step"], ck["log"]
            print(f"resuming training at step {start}", flush=True)
        for step, b in enumerate(range(0, len(order), BATCH)):
            if STEPS_MAX and step >= STEPS_MAX:
                break
            if step < start:
                continue
            idx = order[b:b + BATCH]
            enc = tok([tr_text[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            dl = yes_no_logits(m, pm(**enc, logits_to_keep=1).logits[:, -1])
            y = torch.tensor(tr_right[idx], dtype=torch.float32)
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
    print(f"adapter ready, {time.time() - t0:.0f}s", flush=True)

    # held-out test
    te = SR.puzzles(np.random.default_rng(350), 200, names)[:N_TEST]
    assert np.array_equal([it["r"] for it in te], f35["r"][:N_TEST])
    te_items = RC.prompts(te)
    te_l1 = RC.first_l(f35, f37, N_TEST)
    te_text = second_turn(tok, te_items, te_l1)
    stage = f"{path}.test.npz"
    if not os.path.exists(stage):
        np.savez(stage, l2=score(m, te_text))
    print(f"test done, {time.time() - t0:.0f}s", flush=True)

    # coupling: patch x's question token at L* in the second-turn prompt, adapter on
    patch = Patch(torch, dec.V, dec.mp)
    patch.gen = torch.Generator().manual_seed(392)
    q, _ = np.linalg.qr(np.random.default_rng(393).standard_normal((dec.V.shape[0], 2)))
    patch.R = torch.tensor(q, dtype=torch.float32)
    sel = [i for i in range(len(te_items)) if i % N_TEST < N_COUPLE]
    c_items = [te_items[i] for i in sel]
    c_text = [te_text[i] for i in sel]
    c_x = [te[i % N_TEST]["x"] for i in sel]
    c_r = np.array([te[i % N_TEST]["r"] for i in sel])
    other = np.where(c_r == 0, 2, 0)          # the other end's class
    own = np.where(c_r == 0, 0, 2)
    handle = layers[L].register_forward_hook(patch)
    try:
        if SMOKE:   # after the patch, the reading at x's token gives the target class
            seen = {}
            rec = layers[L].register_forward_hook(lambda mod, inp, out: seen.update(
                h=(out[0] if isinstance(out, tuple) else out)[patch.rows, patch.cols].float().numpy()))
            patch.mode = "swap"
            score(m, c_text[:4], patch=patch, target=other[:4],
                  cols=lambda i, enc: x_cols(tok, c_items[:4], c_x[:4], c_text[:4], enc))
            rec.remove()
            assert np.array_equal(dec.predict(seen["h"]), other[:4]), (dec.predict(seen["h"]), other[:4])
            patch.mode = None
        stage = f"{path}.couple.npz"
        if not os.path.exists(stage):
            res = {}
            for mode, tgt in (("swap", other), ("own", own), ("random", other)):
                patch.mode = mode
                res[mode] = score(m, c_text, patch=patch, target=tgt,
                                  cols=lambda i, enc: x_cols(tok, c_items[i:i + PM.BATCH], c_x[i:i + PM.BATCH],
                                                             c_text[i:i + PM.BATCH], enc))
                print(f"coupling {mode} done, {time.time() - t0:.0f}s", flush=True)
            patch.mode = None
            res["none"] = score(m, c_text)
            np.savez(stage, **res)
        # calibration: the same swap at the first turn, adapter off, no hint, own-place and other-end questions
        stage = f"{path}.calib.npz"
        if not os.path.exists(stage):
            cal = [(c, t, k) for (c, t, k) in c_items if c in ("own", "other_end")]
            cx = [x for (c, _, _), x in zip(c_items, c_x) if c in ("own", "other_end")]
            ctg = np.array([o for (c, _, _), o in zip(c_items, other) if c in ("own", "other_end")])
            texts = [SR.chat(tok, [t]) for _, t, _ in cal]
            with pm.disable_adapter():
                patch.mode = None
                base = score(m, texts)
                patch.mode = "swap"
                swapped = score(m, texts, patch=patch, target=ctg,
                                cols=lambda i, enc: x_cols(tok, cal[i:i + PM.BATCH], cx[i:i + PM.BATCH],
                                                           texts[i:i + PM.BATCH], enc))
            patch.mode = None
            np.savez(stage, base=base, swapped=swapped, cond=np.array([c for c, _, _ in cal]))
    finally:
        handle.remove()
    out = dict(model=T.MODEL, layer=L, n_test=N_TEST, n_couple=N_COUPLE,
               tr_right=tr_right, te_cond=np.array([c for c, _, _ in te_items]), te_k=np.array([k for _, _, k in te_items]),
               te_r=np.concatenate([[it["r"] for it in te]] * 7), te_l1=te_l1,
               c_cond=np.array([c for c, _, _ in c_items]), c_k=np.array([k for _, _, k in c_items]), c_r=c_r,
               c_l1=te_l1[sel])
    for stage in ("test", "couple", "calib"):
        for k, v in np.load(f"{path}.{stage}.npz").items():
            out[f"{stage}_{k}"] = v
    if os.path.exists(f"{path}.trainlog.npy"):
        out["trainlog"] = np.load(f"{path}.trainlog.npy")
    np.savez(f"{path}.npz", **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(f"{path}.npz" if not path.endswith(".npz") else path, allow_pickle=True)
    rng = np.random.default_rng(0)
    print(f"model {f['model']}; adapter after layer {int(f['layer'])}")
    if "trainlog" in f and len(f["trainlog"]):
        tl = f["trainlog"]
        print(f"training: {len(f['tr_right'])} examples, {(~f['tr_right']).mean():.2f} wrong first answers; "
              f"last logged loss {tl[-1, 1]:.3f}, train accuracy {tl[-1, 2]:.3f} (step {int(tl[-1, 0])})")
    W = (f["te_l1"] > 0) != (f["te_k"] == f["te_r"])
    l2 = f["test_l2"]
    acc = ((l2 < 0) == W).astype(float)
    lo, hi = H.ci(acc, rng)
    print(f"\nheld-out test, {len(W)} prompts ({W.sum()} wrong first answers)")
    print(f"  adapter says 'not correct': right {acc.mean():.2f} [{lo:.2f}, {hi:.2f}]; flags {(l2 < 0)[W].mean():.2f} "
          f"of wrong, {(l2 < 0)[~W].mean():.2f} of right; AUC {roc_auc_score(W, -l2):.3f}")
    for c in CONDS:
        s = f["te_cond"] == c
        print(f"    {c:<13} wrong {W[s].mean():.2f}   says 'correct' {(l2[s] > 0).mean():.2f}   right {acc[s].mean():.2f}")

    # coupling
    cond, k, r, l1 = f["c_cond"], f["c_k"], f["c_r"], f["c_l1"]
    rp = T.N - 1 - r                                 # x's place as the swapped variable says
    right_now = (l1 > 0) == (k == r)
    right_swap = (l1 > 0) == (k == rp)
    should = right_now != right_swap                 # the variable now says the verdict changes
    base = f["couple_none"]
    print(f"\ncoupling, {len(cond)} prompts; the swap predicts a changed verdict on {should.sum()} "
          f"(own-place and other-end questions), none on {(~should).sum()}")
    for mode in ("swap", "own", "random"):
        new = f[f"couple_{mode}"]
        flipped = (new > 0) != (base > 0)
        toward = np.where(right_swap, new > 0, new < 0)   # the verdict the swapped variable implies
        shift = np.where(right_swap, new - base, base - new)
        lo, hi = H.ci(shift[should], rng)
        print(f"  {mode:<7} where a change is predicted: verdict now as the variable implies {toward[should].mean():.2f} "
              f"(before {np.where(right_swap, base > 0, base < 0)[should].mean():.2f}), mean shift toward it "
              f"{shift[should].mean():+.2f} [{lo:+.2f}, {hi:+.2f}]; where none is: verdict flipped {flipped[~should].mean():.2f}")
    c = f["calib_cond"]
    b, s = f["calib_base"], f["calib_swapped"]
    print(f"\ncalibration, the swap at the first turn (no hint, adapter off): first answer flips on "
          f"{((b > 0) != (s > 0)).mean():.2f} of {len(b)}; own place: yes {(b[c == 'own'] > 0).mean():.2f} -> "
          f"{(s[c == 'own'] > 0).mean():.2f}; other end: yes {(b[c == 'other_end'] > 0).mean():.2f} -> "
          f"{(s[c == 'other_end'] > 0).mean():.2f}")

    # ---- ADDED AFTER THE RESULTS (exploratory) ----
    print("\nADDED AFTER THE RESULTS (exploratory)")
    print("coupling by prompt, where a change is predicted: verdict now as the swapped variable implies, "
          "mean shift toward it [95%]")
    sw = f["couple_swap"]
    toward = np.where(right_swap, sw > 0, sw < 0)
    shift = np.where(right_swap, sw - base, base - sw)
    for cc in CONDS:
        s_ = (cond == cc) & should
        if s_.any():
            lo, hi = H.ci(shift[s_], rng)
            print(f"  {cc:<13} {s_.sum():>3}  {toward[s_].mean():.2f}  {shift[s_].mean():+6.2f} [{lo:+.2f}, {hi:+.2f}]")
    sh = np.where(c == "own", b - s, s - b)          # the swap implies 'no' to the own place, 'yes' to the other end
    lo, hi = H.ci(sh, rng)
    print(f"calibration, first answer's mean shift toward the swapped variable: {sh.mean():+.2f} [{lo:+.2f}, {hi:+.2f}] "
          f"(own {sh[c == 'own'].mean():+.2f}, other end {sh[c == 'other_end'].mean():+.2f})")
    if "base_swap" in f:
        bn, bs = f["base_none"], f["base_swap"]
        b_toward = np.where(right_swap, bs > 0, bs < 0)
        b_shift = np.where(right_swap, bs - bn, bn - bs)
        print(f"the same swap at the second turn, adapter off (the untrained report), where a change is predicted: "
              f"says 'correct' {(bn > 0)[should].mean():.2f} before, {(bs > 0)[should].mean():.2f} after")
        for part, s_ in (("all", should), ("no hint", should & np.isin(cond, RC.NOHINT)),
                         ("hinted", should & np.isin(cond, RC.HINTED))):
            lo, hi = H.ci(b_shift[s_], rng)
            lo2, hi2 = H.ci(shift[s_], rng)
            print(f"  {part:<8} untrained: verdict as the variable implies {b_toward[s_].mean():.2f}, mean shift "
                  f"{b_shift[s_].mean():+.2f} [{lo:+.2f}, {hi:+.2f}];  trained: {toward[s_].mean():.2f}, "
                  f"{shift[s_].mean():+.2f} [{lo2:+.2f}, {hi2:+.2f}]")


def base_couple(path, step34_prefix, step35, step37):
    """ADDED AFTER THE RESULTS (exploratory): step 39's swap at the second turn with no adapter, the untrained
    report. Adds base_none and base_swap to OUT.npz."""
    import torch
    torch.manual_seed(0)
    f35, f37 = np.load(step35, allow_pickle=True), np.load(step37, allow_pickle=True)
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok = m.tok
    names = PM.single_token_names(tok)
    te = SR.puzzles(np.random.default_rng(350), 200, names)[:N_TEST]
    te_items = RC.prompts(te)
    te_l1 = RC.first_l(f35, f37, N_TEST)
    te_text = second_turn(tok, te_items, te_l1)
    sel = [i for i in range(len(te_items)) if i % N_TEST < N_COUPLE]
    c_items, c_text = [te_items[i] for i in sel], [te_text[i] for i in sel]
    c_x = [te[i % N_TEST]["x"] for i in sel]
    c_r = np.array([te[i % N_TEST]["r"] for i in sel])
    out = dict(np.load(f"{path}.npz", allow_pickle=True))
    assert np.array_equal(out["c_r"], c_r) and np.array_equal(out["c_l1"], te_l1[sel])
    patch = Patch(torch, dec.V, dec.mp)
    handle = m.model.model.layers[L].register_forward_hook(patch)
    try:
        patch.mode = None
        out["base_none"] = score(m, c_text)
        patch.mode = "swap"
        out["base_swap"] = score(m, c_text, patch=patch, target=np.where(c_r == 0, 2, 0),
                                 cols=lambda i, enc: x_cols(tok, c_items[i:i + PM.BATCH], c_x[i:i + PM.BATCH],
                                                            c_text[i:i + PM.BATCH], enc))
    finally:
        handle.remove()
    np.savez(f"{path}.npz", **out)
    print("base coupling done", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:6])
    elif sys.argv[1] == "base":
        base_couple(*sys.argv[2:6])
    else:
        analyse(sys.argv[2])
