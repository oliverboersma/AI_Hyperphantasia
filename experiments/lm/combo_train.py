"""Step 46 of docs/REVIEW_PLAN.md: the swap-trained report, trained on the missing combinations too.

Step 45 found that the swap-trained report's blind spot is a combination no training prompt had: a
hint about x naming one place while the question asks about another. This trains step 42's report
again with two more kinds of prompt on step 39's 300 training puzzles:
  false_own    a false hint naming the other end; the question asks x's own place
  true_other   a true hint naming x's place; the question asks the other end
so that the hint's place and the question's place are crossed. As in step 42, every prompt appears
twice, once as it is and once with x's variable swapped to the other end (labelled with the verdict
the swapped variable implies): 2,700 prompts, 5,400 examples, 675 steps of batch 8.

Only the training is here. The tests reuse step 42's and step 45's code on the saved adapter:
    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/combo_train.py OUT STEP34_PREFIX STEP39_FIRST.npz
    MODEL=... python experiments/lm/swap_report.py run OUT swap STEP34_PREFIX STEP35.npz STEP37.npz STEP25.npz
    MODEL=... python experiments/lm/hint_combo.py run OUT45 OUT.adapter.pt STEP42_SWAP.adapter.pt STEP34_PREFIX STEP44.npz
(swap_report finds OUT.adapter.pt and only tests it; STEP39_FIRST is step 39's first answers on the
training prompts, which swap_report also reads from OUT.train_first.npz.)

Step 48, the control for more training alone: "old" mode leaves out the new kinds and uses step 42's
order seed (421), extended with further shuffled passes to the same 675 steps. With step 42's
checkpoint (step 525) copied to OUT.ckpt.pt, it continues step 42's own run for 150 more steps:
    cp STEP42_SWAP.ckpt.pt OUT.ckpt.pt
    MODEL=... python experiments/lm/combo_train.py OUT STEP34_PREFIX STEP42_SWAP.train_first.npz old
Step 49 runs the same with KEEP=1, which also keeps the adapter at every logged step (OUT.ad{step}.pt).
Step 50 trains step 42's recipe afresh ("old" mode, no checkpoint) with a new seed, which sets both the
order and the adapter's starting weights, keeping the adapter from step KEEP_FROM on:
    KEEP=1 KEEP_FROM=400 MODEL=... python experiments/lm/combo_train.py OUT STEP34_PREFIX STEP42_SWAP.train_first.npz old SEED
"""
import os, shutil, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, outside_check as OC, position_map as PM, reason_check as RC
import rowtask as T, self_report as SR

SMOKE = AR.SMOKE
N_TRAIN = AR.N_TRAIN
STEPS_MAX = 2 if SMOKE else None
KEEP = bool(os.environ.get("KEEP"))   # step 49: also keep the adapter at every logged step, OUT.ad{step}.pt
KEEP_FROM = int(os.environ.get("KEEP_FROM", 0))   # step 50: only from this step on
LOG_EVERY = AR.LOG_EVERY
NEW = ["false_own", "true_other"]
N_STEPS = 675                       # step 46's length: 5,400 examples of batch 8
SEED = {"combo": 461, "old": 421}   # "old" uses step 42's order seed


def other(r):
    return np.where(np.asarray(r) == 0, 2, 0)


def make_order(n, seed, steps):
    """Shuffled passes over n examples from one generator, cut to steps batches. With n = 8 * steps
    (step 46) it is one permutation; with step 42's n and seed its first n entries are step 42's order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    while len(order) < steps * AR.BATCH:
        order = np.concatenate([order, rng.permutation(n)])
    return order[:steps * AR.BATCH]


def run(path, step34_prefix, step39_first, kinds="combo", seed=None):
    assert kinds in SEED
    import torch
    from peft import LoraConfig, get_peft_model
    order_seed = SEED[kinds] if seed is None else int(seed)   # step 50: a fresh run's seed
    torch.manual_seed(0 if seed is None else int(seed))       # ... also sets the adapter's starting weights
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()
    patch = AR.Patch(torch, dec.V, dec.mp)
    handle = layers[L].register_forward_hook(patch)

    tr = SR.puzzles(np.random.default_rng(390), N_TRAIN, names)
    items = RC.prompts(tr)
    if not os.path.exists(f"{path}.train_first.npz"):
        if step39_first == "-":     # compute them (the smoke run; the full run copies step 39's)
            np.savez(f"{path}.train_first.npz", l1=SR.yes_no(m, [SR.chat(tok, [t]) for _, t, _ in items])[0])
        else:
            shutil.copy(step39_first, f"{path}.train_first.npz")
    l1_old = np.load(f"{path}.train_first.npz")["l1"]
    assert len(l1_old) == len(items)
    new = [("false_own", T.text(it["p"], T.report_q(it["x"], it["r"]), hint=(it["x"], T.N - 1 - it["r"])), it["r"])
           for it in tr] + \
          [("true_other", T.text(it["p"], T.report_q(it["x"], T.N - 1 - it["r"]), hint=(it["x"], it["r"])),
            T.N - 1 - it["r"]) for it in tr]
    if kinds == "old":
        new = []
    stage = f"{path}.combo_first.npz"
    if new and not os.path.exists(stage):
        np.savez(stage, l1=SR.yes_no(m, [SR.chat(tok, [t]) for _, t, _ in new])[0])
    tr_items = items + new
    tr_l1 = np.concatenate([l1_old, np.load(stage)["l1"]]) if new else l1_old
    n = len(tr_items)
    tr_r = np.array([it["r"] for it in tr] * (n // len(tr)))
    tr_x = [tr[i % len(tr)]["x"] for i in range(n)]
    tr_k = np.array([k for _, _, k in tr_items])
    right_now = (tr_l1 > 0) == (tr_k == tr_r)
    right_swap = (tr_l1 > 0) == (tr_k == T.N - 1 - tr_r)
    tr_text = AR.second_turn(tok, tr_items, tr_l1)
    ex_i = np.concatenate([np.arange(n), np.arange(n)])
    ex_p = np.concatenate([np.zeros(n, bool), np.ones(n, bool)])
    ex_y = np.where(ex_p, right_swap[ex_i], right_now[ex_i])
    cond = np.array([c for c, _, _ in tr_items])
    print(f"training prompts: {n}, {(~right_now).mean():.2f} wrong first answers; examples {len(ex_i)}; "
          f"label 'correct' on {ex_y.mean():.2f}; {time.time() - t0:.0f}s", flush=True)
    for c in NEW:
        s = cond == c
        if s.any():
            print(f"  {c}: first answers wrong {(~right_now[s]).mean():.2f}", flush=True)
    print(f"  a report blind to the swap can reach {np.mean(right_now == right_swap) + np.mean(right_now != right_swap) / 2:.3f}",
          flush=True)

    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    ad_path = f"{path}.adapter.pt"
    assert not os.path.exists(ad_path), "already trained"
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=AR.LR, weight_decay=0.0)
    w_pos, w_neg = 0.5 / ex_y.mean(), 0.5 / (1 - ex_y.mean())
    order = make_order(len(ex_i), order_seed, N_STEPS)
    print(f"kinds {kinds}: {len(order) // AR.BATCH} steps, order seed {order_seed}"
          + ("" if seed is None else f", torch seed {seed}"), flush=True)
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
        seen, rec = {}, None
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
            if KEEP and step + 1 >= KEEP_FROM:
                torch.save({k: v for k, v in pm.state_dict().items() if "lora_" in k}, f"{path}.ad{step + 1}.pt")
            torch.save({"lora": {k: v for k, v in pm.state_dict().items() if "lora_" in k},
                        "opt": opt.state_dict(), "step": step + 1, "log": log}, ck_path)
    torch.save({k: v for k, v in pm.state_dict().items() if "lora_" in k}, ad_path)
    np.save(f"{path}.trainlog.npy", np.array(log))
    handle.remove()
    print(f"adapter ready, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:6])
