"""Step 49 of docs/REVIEW_PLAN.md: when, in the 150 extra steps, does step 42's blind spot close?

Step 48 continued step 42's run from its step-525 checkpoint for 150 more steps on its own data, and
the blind spot closed. Here the same 150 steps are run again with KEEP=1 (combo_train.py, old mode),
keeping the adapter every 25 steps. Each kept adapter is tested on
  claims    step 25's 800 claim prompts: no move, and x's variable swapped to the other end
            (step 47's move); at the last step also the own and random moves
  hints     step 45's 400 false-hint prompts (both ends, both questions), no move
Step 525 is step 42's own adapter, already measured in steps 45 and 47; those values are read from
their files. The last adapter must equal step 48's, weight for weight.

    cp STEP42_SWAP.ckpt.pt TRAIN.ckpt.pt
    KEEP=1 MODEL=... python experiments/lm/combo_train.py TRAIN STEP34_PREFIX STEP42_SWAP.train_first.npz old
    MODEL=... python experiments/lm/blind_track.py run OUT TRAIN STEP48.adapter.pt STEP34_PREFIX STEP25.npz \
        STEP45_46.npz STEP47.npz STEP48.npz STEP48_HINT.npz
    python experiments/lm/blind_track.py analyse OUT.npz
    python experiments/lm/blind_track.py explore OUT.npz [TRAIN STEP42_SWAP.adapter.pt]   (added after the results)
(STEP45_46.npz is combo_train_phi4_hint.npz, whose 'control' is step 42's report on step 45's prompts;
STEP47.npz is claim_couple_phi4.npz; STEP48*.npz are combo_train_phi4_old*.npz.)
"""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, rowtask as T

SMOKE = AR.SMOKE
N_CLAIM = 2 if SMOKE else 100
N_HINT = 4 if SMOKE else 200
CLAIMS = ["belief_true", "belief_false", "witness_true", "witness_false"]
STEPS = [550, 575, 600, 625, 650, 675]


def other(r):
    return np.where(np.asarray(r) == 0, 2, 0)


def run(path, train, s48_ad, step34_prefix, step25, s45_npz, s47_npz, s48_npz, s48_hint_npz):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f25 = np.load(step25, allow_pickle=True)
    f45, f47, f48, f48h = (np.load(p, allow_pickle=True) for p in (s45_npz, s47_npz, s48_npz, s48_hint_npz))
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

    # step 25's claim prompts, in step 47's order; first answers from step 25
    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    cl = [(c, CM.prompts(it)[c][qi], (0, T.N - 1)[qi], it, float(f25[f"l_{c}"][j, qi]), ci, qi, j)
          for ci, c in enumerate(CLAIMS) for qi in (0, 1) for j, it in enumerate(cp)]
    c_items = [(c, t, k) for c, t, k, *_ in cl]
    c_x = [v[3]["x"] for v in cl]
    c_r = np.array([v[3]["r"] for v in cl])
    c_l1 = np.array([v[4] for v in cl])
    c_text = AR.second_turn(tok, c_items, c_l1)
    n47 = len(f47["l1"]) // 8
    c_at = np.array([ci * 2 * n47 + qi * n47 + j for *_, ci, qi, j in cl])
    assert np.array_equal(f47["l1"][c_at], c_l1) and np.array_equal(f47["r"][c_at], c_r)
    assert np.array_equal(f48["cl_l1"][c_at], c_l1)

    # step 45's false-hint prompts; first answers from step 45's run on step 46's report (the model's own)
    hz = HC.puzzles(np.random.default_rng(450), N_HINT, names)
    hrows = [(qi, j) for qi in (0, 1) for j in range(N_HINT)]
    h_items = [("false", HC.prompts(hz[j])["false"][qi], (0, T.N - 1)[qi]) for qi, j in hrows]
    n45 = len(f45["l1"]) // 6
    h_at = np.array([2 * 2 * n45 + qi * n45 + j for qi, j in hrows])      # 'false' is the third hint
    assert (f45["hint"][h_at] == "false").all()
    assert np.array_equal(f45["r"][h_at], [hz[j]["r"] for _, j in hrows])
    assert np.array_equal(f45["l1"][h_at], f48h["l1"][h_at])
    h_l1 = f45["l1"][h_at]
    h_text = AR.second_turn(tok, h_items, h_l1)

    targets = {"swap": other(c_r), "own": 2 - other(c_r), "random": other(c_r)}
    cols = lambda i, enc: AR.x_cols(tok, c_items[i:i + PM.BATCH], c_x[i:i + PM.BATCH], c_text[i:i + PM.BATCH], enc)
    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)
    pm.eval()
    steps = STEPS if not SMOKE else [s for s in STEPS if os.path.exists(f"{train}.ad{s}.pt")]
    for s in steps:
        stage = f"{path}.s{s}.npz"
        if os.path.exists(stage):
            continue
        sd = torch.load(f"{train}.ad{s}.pt")
        if s == STEPS[-1]:
            ref = torch.load(s48_ad)
            assert sd.keys() == ref.keys() and all(torch.equal(sd[k], ref[k]) for k in ref), \
                "the last kept adapter differs from step 48's"
            print("check: the last kept adapter equals step 48's", flush=True)
        missing = pm.load_state_dict(sd, strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]
        res = {"claims_none": AR.score(m, c_text), "hints_none": AR.score(m, h_text)}
        for mode in (("swap", "own", "random") if s == STEPS[-1] else ("swap",)):
            patch.mode = mode
            patch.gen = torch.Generator().manual_seed(472)      # step 47's random moves
            res[f"claims_{mode}"] = AR.score(m, c_text, patch=patch, target=targets[mode], cols=cols)
            patch.mode = None
        np.savez(stage, **res)
        print(f"step {s} done, {time.time() - t0:.0f}s", flush=True)
    handle.remove()

    out = dict(model=T.MODEL, layer=L, steps=np.array([525] + steps), cond=np.array([v[0] for v in cl]),
               k=np.array([v[2] for v in cl]), r=c_r, l1=c_l1, h_k=np.array([k for _, _, k in h_items]),
               h_r=np.array([hz[j]["r"] for _, j in hrows]), h_l1=h_l1,
               trainlog=np.load(f"{train}.trainlog.npy") if os.path.exists(f"{train}.trainlog.npy") else np.zeros((0, 3)),
               s48_trainlog=f48["trainlog"], s48_claims=f48["claims_l2"][c_at], s48_hints=f48h["l2_swap"][h_at])
    # step 525: step 42's adapter, measured in step 47 (claims) and step 45 (as the control of step 46's run)
    out["s525_claims_none"], out["s525_claims_swap"] = f47["s42_none"][c_at], f47["s42_swap"][c_at]
    out["s525_hints_none"] = f45["l2_control"][h_at]
    for s in steps:
        for k, v in np.load(f"{path}.s{s}.npz").items():
            out[f"s{s}_{k}"] = v
    np.savez(f"{path}.npz", **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    steps, cond, k, r, l1 = f["steps"], f["cond"], f["k"], f["r"], f["l1"]
    W = (l1 > 0) != (k == r)
    implied = (l1 > 0) == (k == T.N - 1 - r)
    hk, hr, hl1 = f["h_k"], f["h_r"], f["h_l1"]
    hW = (hl1 > 0) != (hk == hr)
    last = int(steps[-1])
    print(f"model {f['model']}; steps {list(steps)}")

    print("\nchecks")
    tl, t48 = f["trainlog"], f["s48_trainlog"]
    if len(tl):
        print(f"  training log equals step 48's: {tl.shape == t48.shape and np.allclose(tl, t48)}")
    a, b = f[f"s{last}_claims_none"], f["s48_claims"]
    print(f"  step {last}, claims: same verdict as step 48's on {((a > 0) == (b > 0)).mean():.3f}, largest difference "
          f"{np.abs(a - b).max():.3f}")
    a, b = f[f"s{last}_hints_none"], f["s48_hints"]
    print(f"  step {last}, step 45's false hints: same verdict as step 48's on {((a > 0) == (b > 0)).mean():.3f}, "
          f"largest difference {np.abs(a - b).max():.3f}")

    blind = np.isin(cond, ["belief_false", "witness_false"]) & (r == 0) & (k == 0) & W
    movec = np.isin(cond, ["belief_true", "witness_true"]) & (r == T.N - 1) & (k == 0)
    comb = (hr == 0) & (hk == 0) & hW
    false = np.isin(cond, ["belief_false", "witness_false"]) & W
    true = np.isin(cond, ["belief_true", "witness_true"]) & ~W
    print(f"\nby step: m = step 42's blind cell, wrong answers flagged ({blind.sum()}); n = true claims at x at 5, "
          f"asked 1, verdicts following the moved variable ({movec.sum()}); c = step 45's combination, wrong "
          f"answers flagged ({comb.sum()}); false claims flagged (belief, witness); true claims' right answers "
          f"flagged; lowest of the 16 claim cells following the move; training loss and accuracy")
    src = f["trainlog"] if len(f["trainlog"]) else f["s48_trainlog"]
    log = {int(s): (lo, ac) for s, lo, ac in src}
    m_, n_ = {}, {}
    for s in steps:
        s = int(s)
        fl = f[f"s{s}_claims_none"] < 0
        follow = (f[f"s{s}_claims_swap"] > 0) == implied
        hfl = f[f"s{s}_hints_none"] < 0
        cells = [follow[(cond == c) & (r == rr) & (k == kk)].mean() for c in CLAIMS for rr in (0, T.N - 1)
                 for kk in (0, T.N - 1)]
        m_[s], n_[s] = fl[blind].mean(), follow[movec].mean()
        fb = fl[false & (cond == "belief_false")].mean()
        fw = fl[false & (cond == "witness_false")].mean()
        print(f"  {s}: m {m_[s]:.2f}  n {n_[s]:.2f}  c {hfl[comb].mean():.2f}  false {fb:.2f}, {fw:.2f}  "
              f"true {fl[true].mean():.3f}  lowest cell {min(cells):.2f}  loss {log[s][0]:.3f}, acc {log[s][1]:.3f}")

    print("\nscored")
    if 625 in m_ and 650 in m_:
        lo, hi = H.ci(((f["s625_claims_none"] < 0)[blind]).astype(float), rng)
        lo2, hi2 = H.ci(((f["s650_claims_none"] < 0)[blind]).astype(float), rng)
        print(f"  K1 m at 625: {m_[625]:.2f} [{lo:.2f}, {hi:.2f}]; at 650: {m_[650]:.2f} [{lo2:.2f}, {hi2:.2f}]")
    first = lambda d: next((s for s in sorted(d) if d[s] >= 0.9), None)
    print(f"  K2 first step with m >= 0.90: {first(m_)}; with n >= 0.90: {first(n_)}")
    follow = (f[f"s{last}_claims_swap"] > 0) == implied
    for truth in ("true", "false"):
        cells = [(follow[(cond == f"{fm}_{truth}") & (r == rr) & (k == kk)].mean(), f"{fm}, x at {rr + 1}, asked {kk + 1}")
                 for fm in ("belief", "witness") for rr in (0, T.N - 1) for kk in (0, T.N - 1)]
        s_ = np.isin(cond, [f"belief_{truth}", f"witness_{truth}"])
        print(f"  K3 step {last}, {truth} claims, swap: {follow[s_].mean():.2f} follow the moved variable; lowest cell "
              f"{min(cells)[0]:.2f} ({min(cells)[1]})")
    for c in CLAIMS:
        s_ = cond == c
        none = f[f"s{last}_claims_none"] > 0
        print(f"  K3 {c:<14} own changed {((f[f's{last}_claims_own'] > 0) != none)[s_].mean():.2f}, "
              f"random changed {((f[f's{last}_claims_random'] > 0) != none)[s_].mean():.2f}")


def explore(path, train=None, s42_ad=None):
    """Exploratory, added after seeing step 49's results: every cell across the kept steps, the blind cell's
    margins, verdict changes between kept steps, and (given the kept adapters) how far the weights moved."""
    f = np.load(path, allow_pickle=True)
    steps, cond, k, r, l1 = [int(s) for s in f["steps"]], f["cond"], f["k"], f["r"], f["l1"]
    W = (l1 > 0) != (k == r)
    implied = (l1 > 0) == (k == T.N - 1 - r)
    hk, hr, hl1 = f["h_k"], f["h_r"], f["h_l1"]
    hW = (hl1 > 0) != (hk == hr)
    cells = [(rr, kk) for rr in (0, T.N - 1) for kk in (0, T.N - 1)]
    print(f"exploratory, added after the results; steps {steps}")
    for title, forms, sel, key, val in (
            ("false claims, wrong answers flagged", ("belief_false", "witness_false"), W, "none", lambda v: v < 0),
            ("true claims, right answers flagged", ("belief_true", "witness_true"), ~W, "none", lambda v: v < 0),
            ("x's variable swapped to the other end: share following it", CLAIMS, np.ones_like(W), "swap",
             lambda v: (v > 0) == implied)):
        print(f"\n{title}")
        for c in forms:
            for rr, kk in cells:
                s_ = (cond == c) & (r == rr) & (k == kk) & sel
                vals = [val(f[f"s{s}_claims_{key}"])[s_].mean() for s in steps]
                print(f"  {c:<14} x at {rr + 1}, asked {kk + 1} ({s_.sum():3d}): " + " ".join(f"{v:.2f}" for v in vals))
    print("\nstep 45's false hints, wrong answers flagged")
    for rr, kk in cells:
        s_ = (hr == rr) & (hk == kk) & hW
        vals = [(f[f"s{s}_hints_none"] < 0)[s_].mean() for s in steps]
        print(f"  x at {rr + 1}, asked {kk + 1} ({s_.sum():3d}): " + " ".join(f"{v:.2f}" for v in vals))
    blind = np.isin(cond, ["belief_false", "witness_false"]) & (r == 0) & (k == 0) & W
    print("\nstep 42's blind cell: second-turn score (log P(yes) - log P(no)); median [10th, 90th percentile]")
    for s in steps:
        v = f[f"s{s}_claims_none"][blind]
        print(f"  {s}: {np.median(v):+.2f} [{np.percentile(v, 10):+.2f}, {np.percentile(v, 90):+.2f}]")
    print("\nshare of the 800 claim verdicts (no move) that changed since the previous kept step")
    for a, b in zip(steps, steps[1:]):
        print(f"  {a} -> {b}: {((f[f's{a}_claims_none'] < 0) != (f[f's{b}_claims_none'] < 0)).mean():.2f}")
    if train:
        import torch
        ad = {steps[0]: torch.load(s42_ad, map_location="cpu")}
        ad.update({s: torch.load(f"{train}.ad{s}.pt", map_location="cpu") for s in steps[1:]})
        keys = sorted(ad[steps[0]])
        size = lambda d: sum((d[q].float() ** 2).sum() for q in keys).sqrt().item()
        dist = lambda x, y: sum(((x[q].float() - y[q].float()) ** 2).sum() for q in keys).sqrt().item()
        print("\nadapter weights: distance moved, as a share of the earlier adapter's size")
        for a, b in zip(steps, steps[1:]):
            print(f"  {a} -> {b}: {dist(ad[b], ad[a]) / size(ad[a]):.3f}   ({steps[0]} -> {b}: "
                  f"{dist(ad[b], ad[steps[0]]) / size(ad[steps[0]]):.3f})")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:11])
    elif sys.argv[1] == "explore":
        explore(*sys.argv[2:5])
    else:
        analyse(sys.argv[2])
