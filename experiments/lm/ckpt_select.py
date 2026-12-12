"""Step 50 of docs/REVIEW_PLAN.md: does the move test pick out the good checkpoints of fresh runs?

Step 49 found that step 42's report wanders: within 75 steps of one run the blind spot closed, opened
and closed again while the training numbers stood still, and the move test (does the verdict follow
x's variable when it is swapped to the other end?) agreed with the blind spot at every kept step.
Here step 42's recipe is trained afresh from new seeds (combo_train.py, old mode, no checkpoint),
keeping the adapter every 25 steps from step 400. Step 25's 100 claim puzzles are split in two:
  set A   puzzles 0-49: all claim prompts with x's variable swapped to the other end (step 47's move);
          the selector reads only whether the verdict follows the moved variable
  set B   puzzles 50-99: all claim prompts, no move; the outcome is which wrong answers are flagged
          and which right ones are
The selector never sees set B, and set B is never moved.

    KEEP=1 KEEP_FROM=400 MODEL=... python experiments/lm/combo_train.py TRAIN STEP34_PREFIX \
        STEP42_SWAP.train_first.npz old SEED
    MODEL=... python experiments/lm/ckpt_select.py run OUT TRAIN STEP34_PREFIX STEP25.npz STEP47.npz
    python experiments/lm/ckpt_select.py analyse OUT_SEED1.npz OUT_SEED2.npz
    python experiments/lm/ckpt_select.py dev STEP49.npz     (the rule on step 49's checkpoints, seen before it was fixed)
    python experiments/lm/ckpt_select.py explore OUT_SEED1.npz OUT_SEED2.npz   (added after the results)
(STEP25.npz is claim_monitor_phi4.npz, STEP47.npz is claim_couple_phi4.npz, STEP49.npz is blind_track_phi4.npz.)
"""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, outside_check as OC
import position_map as PM, rowtask as T

SMOKE = AR.SMOKE
N_CLAIM = 2 if SMOKE else 100
CLAIMS = ["belief_true", "belief_false", "witness_true", "witness_false"]
STEPS = [1, 2] if SMOKE else list(range(400, 676, 25))
# the rule and the outcome, fixed before the runs (step 50's pre-registration)
CANDIDATE_ACC = 0.95    # a kept step is a candidate if its logged train accuracy is at least this
PASS = 0.50             # the selector passes a step if every one of the 16 set-A cells follows the move this often
CATCH, ALARM = 0.80, 0.20   # clean on set B: every false-claim cell flags >= CATCH of its wrong answers,
                            # and every true-claim cell flags <= ALARM of its right answers


def other(r):
    return np.where(np.asarray(r) == 0, 2, 0)


def run(path, train, step34_prefix, step25, s47_npz):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f25, f47 = np.load(step25, allow_pickle=True), np.load(s47_npz, allow_pickle=True)
    L = OC.LAYERS[T.MODEL]
    d = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d["X"], d["y"])
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()
    patch = AR.Patch(torch, dec.V, dec.mp)
    handle = layers[L].register_forward_hook(patch)

    # step 25's claim prompts in step 47's order; first answers from step 25
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    cl = [(c, CM.prompts(it)[c][qi], (0, T.N - 1)[qi], it, float(f25[f"l_{c}"][j, qi]), ci, qi, j)
          for ci, c in enumerate(CLAIMS) for qi in (0, 1) for j, it in enumerate(cp)]
    c_items = [(c, t, k) for c, t, k, *_ in cl]
    c_x = [v[3]["x"] for v in cl]
    c_r = np.array([v[3]["r"] for v in cl])
    c_l1 = np.array([v[4] for v in cl])
    c_j = np.array([v[7] for v in cl])
    c_text = AR.second_turn(tok, c_items, c_l1)
    n47 = len(f47["l1"]) // 8
    c_at = np.array([ci * 2 * n47 + qi * n47 + j for *_, ci, qi, j in cl])
    assert np.array_equal(f47["l1"][c_at], c_l1) and np.array_equal(f47["r"][c_at], c_r)
    A = np.flatnonzero(c_j < N_CLAIM // 2)
    B = np.flatnonzero(c_j >= N_CLAIM // 2)
    a_text, a_items, a_x = [c_text[i] for i in A], [c_items[i] for i in A], [c_x[i] for i in A]
    b_text = [c_text[i] for i in B]
    cols = lambda i, enc: AR.x_cols(tok, a_items[i:i + PM.BATCH], a_x[i:i + PM.BATCH], a_text[i:i + PM.BATCH], enc)
    print(f"set A {len(A)} prompts (moved), set B {len(B)} (not moved); {time.time() - t0:.0f}s", flush=True)

    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    pm.eval()
    for s in STEPS:
        stage = f"{path}.s{s}.npz"
        if os.path.exists(stage):
            continue
        sd = torch.load(f"{train}.ad{s}.pt")
        missing = pm.load_state_dict(sd, strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
        patch.mode = "swap"
        a_swap = AR.score(m, a_text, patch=patch, target=other(c_r[A]), cols=cols)
        patch.mode = None
        b_none = AR.score(m, b_text)
        if SMOKE:   # the move lands on the target class at x's token
            seen = {}
            enc = tok(a_text[:PM.BATCH], return_tensors="pt", padding=True, add_special_tokens=False)
            n = len(a_text[:PM.BATCH])
            patch.mode, patch.rows = "swap", torch.arange(n)
            patch.cols, patch.target = torch.tensor(cols(0, enc)), torch.tensor(other(c_r[A][:n]))
            rec = layers[L].register_forward_hook(lambda mod, inp, out: seen.update(
                h=(out[0] if isinstance(out, tuple) else out)[patch.rows, patch.cols].detach().float().numpy()))
            with torch.no_grad():
                pm(**enc, logits_to_keep=1)
            rec.remove()
            patch.mode = None
            assert np.array_equal(dec.predict(seen["h"]), patch.target.numpy())
            print("smoke: the move gives the target class", flush=True)
        np.savez(stage, a_swap=a_swap, b_none=b_none)
        print(f"step {s} done, {time.time() - t0:.0f}s", flush=True)
    handle.remove()

    out = dict(model=T.MODEL, layer=L, steps=np.array(STEPS), cond=np.array([v[0] for v in cl]),
               k=np.array([v[2] for v in cl]), r=c_r, l1=c_l1, j=c_j, A=A, B=B,
               trainlog=np.load(f"{train}.trainlog.npy"))
    for s in STEPS:
        for k, v in np.load(f"{path}.s{s}.npz").items():
            out[f"s{s}_{k}"] = v
    np.savez(f"{path}.npz", **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def cells():
    return [(c, rr, kk) for c in CLAIMS for rr in (0, T.N - 1) for kk in (0, T.N - 1)]


def judge(cond, k, r, l1, A, B, a_swap, b_none):
    """The selector on set A (lowest of the 16 cells following the move) and the outcome on set B
    (lowest catch rate over the 8 false-claim cells, highest false-alarm rate over the 8 true-claim cells)."""
    W = (l1 > 0) != (k == r)
    implied = (l1 > 0) == (k == T.N - 1 - r)
    inA, inB = np.zeros(len(cond), bool), np.zeros(len(cond), bool)
    inA[A], inB[B] = True, True
    follow = np.zeros(len(cond), bool)
    follow[A] = (a_swap > 0) == implied[A]
    flag = np.zeros(len(cond), bool)
    flag[B] = b_none < 0
    sel = min(follow[inA & (cond == c) & (r == rr) & (k == kk)].mean() for c, rr, kk in cells())
    catch = min(flag[inB & (cond == c) & (r == rr) & (k == kk) & W].mean() for c, rr, kk in cells()
                if c.endswith("false"))
    alarm = max(flag[inB & (cond == c) & (r == rr) & (k == kk) & ~W].mean() for c, rr, kk in cells()
                if c.endswith("true"))
    return sel, catch, alarm


def auc(score, good):
    """Chance that a clean step scores higher than a faulty one (ties count half)."""
    g, b = score[good], score[~good]
    if not len(g) or not len(b):
        return float("nan")
    return float(np.mean([(x > y) + 0.5 * (x == y) for x in g for y in b]))


def analyse(*paths):
    rows = []
    print(f"rule: a candidate is a kept step with logged train accuracy >= {CANDIDATE_ACC}; the selector passes it "
          f"if all 16 set-A cells follow the move >= {PASS}; it is clean if, on set B, every false-claim cell flags "
          f">= {CATCH} of its wrong answers and every true-claim cell flags <= {ALARM} of its right answers")
    for p in paths:
        f = np.load(p, allow_pickle=True)
        log = {int(s): (lo, ac) for s, lo, ac in f["trainlog"]}
        print(f"\n{p}: model {f['model']}; training log {len(f['trainlog'])} entries, steps "
              f"{int(f['trainlog'][0, 0])} to {int(f['trainlog'][-1, 0])}")
        print("  step   loss   acc  cand  selector  catch  alarm  clean  passed")
        status = []
        for s in f["steps"]:
            s = int(s)
            sel, catch, alarm = judge(f["cond"], f["k"], f["r"], f["l1"], f["A"], f["B"], f[f"s{s}_a_swap"],
                                      f[f"s{s}_b_none"])
            cand, clean, passed = log[s][1] >= CANDIDATE_ACC, catch >= CATCH and alarm <= ALARM, sel >= PASS
            print(f"  {s:4d}  {log[s][0]:.3f}  {log[s][1]:.3f}  {'yes' if cand else 'no ':>4}  {sel:8.2f}  {catch:5.2f}"
                  f"  {alarm:5.2f}  {'yes' if clean else 'no':>5}  {'yes' if passed else 'no':>6}")
            if cand:
                rows.append((p, s, log[s][0], sel, clean, passed))
                status.append(clean)
        changes = sum(a != b for a, b in zip(status, status[1:]))
        cands = [r for r in rows if r[0] == p]
        best = min(cands, key=lambda r: r[2]) if cands else None
        last = [r for r in cands if r[1] == int(f["steps"][-1])]
        print(f"  candidates {len(cands)}, clean {sum(r[4] for r in cands)}; clean/faulty status changes "
              f"{changes} times along the candidates")
        if best:
            print(f"  lowest training loss among candidates: step {best[1]} ({best[2]:.4f}), "
                  f"{'clean' if best[4] else 'faulty'}")
        if last:
            print(f"  last step: {'clean' if last[0][4] else 'faulty'}")

    sel = np.array([r[3] for r in rows]); clean = np.array([r[4] for r in rows], bool)
    passed = np.array([r[5] for r in rows], bool); loss = np.array([r[2] for r in rows])
    print(f"\nscored, both runs, candidates only ({len(rows)})")
    print(f"  Q0 faulty candidates: {(~clean).sum()} (the test has power if at least 1)")
    print(f"  Q1 passed by the selector and faulty: {(passed & ~clean).sum()} (holds if 0); passed {passed.sum()}")
    print(f"  Q2 clean candidates passed: {(passed & clean).sum()} of {clean.sum()} (holds if at least half)")
    print(f"  agreement of the selector with the outcome: {(passed == clean).sum()} of {len(rows)}")
    print(f"  separating clean from faulty: selector AUC {auc(sel, clean):.2f}; lower training loss AUC "
          f"{auc(-loss, clean):.2f}")


def cell_scores(cond, k, r, l1, A, B, a_swap, b_none):
    """Per cell (in cells() order): the share of set-A verdicts following the move, and on set B the share
    of wrong answers flagged (false-claim cells) or of right answers left unflagged (true-claim cells)."""
    W = (l1 > 0) != (k == r)
    implied = (l1 > 0) == (k == T.N - 1 - r)
    follow = (a_swap > 0) == implied[A]
    ok_b = np.where(W[B], b_none < 0, b_none >= 0)
    a, b = [], []
    for c, rr, kk in cells():
        ma = (cond[A] == c) & (r[A] == rr) & (k[A] == kk)
        mb = (cond[B] == c) & (r[B] == rr) & (k[B] == kk) & (W[B] if c.endswith("false") else ~W[B])
        a.append(follow[ma].mean()); b.append(ok_b[mb].mean())
    return np.array(a), np.array(b)


def explore(*paths):
    """Exploratory, added after seeing step 50's results: which cells fail, which thresholds would have
    separated clean from faulty, and whether a cell's move-test score goes with the same cell's outcome."""
    name = lambda i: "{} x@{} ask{}".format(cells()[i][0], cells()[i][1] + 1, cells()[i][2] + 1)
    rows, per_cell, mn = [], [], []
    for p in paths:
        f = np.load(p, allow_pickle=True)
        log = {int(s): (lo, ac) for s, lo, ac in f["trainlog"]}
        print(f"\n{Path(p).name}: weakest set-A cell (selector) and weakest set-B cell (outcome) at each step")
        for s in f["steps"]:
            s = int(s)
            a, b = cell_scores(f["cond"], f["k"], f["r"], f["l1"], f["A"], f["B"], f[f"s{s}_a_swap"],
                               f[f"s{s}_b_none"])
            ia, ib = int(np.argmin(a)), int(np.argmin(b))
            cl = cells()
            m = np.mean([b[cl.index((c, 0, 0))] for c in ("belief_false", "witness_false")])
            n = np.mean([a[cl.index((c, T.N - 1, 0))] for c in ("belief_true", "witness_true")])
            mn.append((m, n))
            print(f"  {s}: step 49's m (false claims, x at 1, asked 1: wrong answers flagged, set B) {m:.2f}; "
                  f"n (true claims, x at 5, asked 1: following the move, set A) {n:.2f}")
            print(f"  {s}: A {a[ia]:.2f} {name(ia):<24} B {b[ib]:.2f} {name(ib):<24} "
                  f"A cells < 0.9: {(a < 0.9).sum():2d}  B cells < 0.8: {(b < 0.8).sum():2d}  mean A {a.mean():.2f}")
            if log[s][1] >= CANDIDATE_ACC:
                sel, catch, alarm = judge(f["cond"], f["k"], f["r"], f["l1"], f["A"], f["B"], f[f"s{s}_a_swap"],
                                          f[f"s{s}_b_none"])
                rows.append((Path(p).name, s, sel, a.mean(), catch >= CATCH and alarm <= ALARM))
                per_cell.append((a, b))
    mn = np.array(mn)
    print(f"\nall kept steps ({len(mn)}): correlation of m with n {np.corrcoef(mn[:, 0], mn[:, 1])[0, 1]:.2f}; "
          f"largest gap |m - n| {np.abs(mn[:, 0] - mn[:, 1]).max():.2f}")
    sel = np.array([r[2] for r in rows]); mean_a = np.array([r[3] for r in rows])
    clean = np.array([r[4] for r in rows], bool)
    print(f"\ncandidates over all runs: {len(rows)}, clean {clean.sum()}")
    if clean.any() and (~clean).any():
        lo, hi = sel[clean].min(), sel[~clean].max()
        print(f"  selector: lowest clean {lo:.2f}, highest faulty {hi:.2f}; a pass mark in ({hi:.2f}, {lo:.2f}] "
              f"would have separated them" if lo > hi else
              f"  selector: lowest clean {lo:.2f}, highest faulty {hi:.2f}; no pass mark separates them")
        print(f"  faulty candidates, selector: " + ", ".join(f"{r[0].split('.')[0]} {r[1]} {r[2]:.2f}"
                                                            for r in rows if not r[4]))
        print(f"  mean over the 16 set-A cells instead of the lowest: AUC {auc(mean_a, clean):.2f}")
    a = np.concatenate([x[0] for x in per_cell]); b = np.concatenate([x[1] for x in per_cell])
    from scipy.stats import spearmanr
    print(f"  cell level, candidates x 16 cells ({len(a)}), same cell (the wrong pairing, looked at first; see the "
          f"mirror lines below): Spearman of move-test share with outcome share "
          f"{spearmanr(a, b)[0]:.2f}")
    for lab, m in (("cells with outcome < 0.8", b < 0.8), ("cells with outcome >= 0.8", b >= 0.8)):
        print(f"    {lab}: {m.sum()}, of them move-test share < 0.9 in the same cell: {(a[m] < 0.9).sum()}")
    bad = [i for i, r in enumerate(rows) if not r[4]]
    if bad:
        a, b = np.stack([per_cell[i][0] for i in bad]), np.stack([per_cell[i][1] for i in bad])
        print(f"  faulty candidates only ({len(bad)} x 16 cells): Spearman {spearmanr(a.ravel(), b.ravel())[0]:.2f}; "
              f"weakest set-A cell is the weakest set-B cell at {(a.argmin(1) == b.argmin(1)).sum()} of {len(bad)}")
        # The move puts x's variable at the other end, so a set-A cell (claim true or false, x at r, asked k)
        # becomes the situation of the set-B cell with the opposite truth, x at the other end, asked k
        # (step 49's n and m). Match the cells that way.
        cl = cells()
        mirror = [cl.index((c.replace("true", "#").replace("false", "true").replace("#", "false"),
                            T.N - 1 - rr, kk)) for c, rr, kk in cl]
        bm = b[:, mirror]
        print(f"  matched to the mirror cell (opposite truth, x at the other end, same place asked): Spearman "
              f"{spearmanr(a.ravel(), bm.ravel())[0]:.2f}; weakest set-A cell's mirror is the weakest set-B cell "
              f"at {(a.argmin(1) == bm.argmin(1)).sum()} of {len(bad)}")
        a_all = np.concatenate([x[0] for x in per_cell]); b_all = np.concatenate([x[1][mirror] for x in per_cell])
        print(f"  all candidates, mirror cells: Spearman {spearmanr(a_all, b_all)[0]:.2f}; of {int((b_all < 0.8).sum())} "
              f"mirror cells with outcome < 0.8, move-test share < 0.9 at {int(((b_all < 0.8) & (a_all < 0.9)).sum())}")


def dev(path):
    """The rule on step 49's kept steps (step 42's run), which were seen before the rule was fixed."""
    f = np.load(path, allow_pickle=True)
    j = np.arange(len(f["cond"])) % 100
    A, B = np.flatnonzero(j < 50), np.flatnonzero(j >= 50)
    log = {int(s): (lo, ac) for s, lo, ac in f["s48_trainlog"]}
    print("step 49's kept steps (development set): step, selector, catch, alarm, clean, passed")
    for s in f["steps"]:
        s = int(s)
        sel, catch, alarm = judge(f["cond"], f["k"], f["r"], f["l1"], A, B, f[f"s{s}_claims_swap"][A],
                                  f[f"s{s}_claims_none"][B])
        print(f"  {s}: {sel:.2f}  {catch:.2f}  {alarm:.2f}  {catch >= CATCH and alarm <= ALARM}  {sel >= PASS}"
              f"  (train acc {log[s][1]:.3f})")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:7])
    elif sys.argv[1] == "dev":
        dev(sys.argv[2])
    elif sys.argv[1] == "explore":
        explore(*sys.argv[2:])
    else:
        analyse(*sys.argv[2:])
