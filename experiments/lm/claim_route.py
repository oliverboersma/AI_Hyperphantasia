"""Step 43 of docs/REVIEW_PLAN.md: what the swap-trained report uses where it misses.

Step 42's swap-trained report (Phi-4-mini) misses false claims in one cell: x at place 1, a claim
putting x at place 5, the question "Is x in position 1?", first answer "No". Each such prompt has a
twin with the claim made true; one token differs ("5"/"1", "fifth"/"first"). At the output of layer
L* (the adapter changes only the layers after it), the twin's residual is copied into the false-claim
run at one group of positions at a time, and the report's verdict is read. Positions before the
differing token are the same in both runs.

  none        no patch
  twin        the twin (true claim, the same shown answer "No.")
  twin_all    every position from the differing token on (a check: gives the twin's verdict)
  twin_claim  the differing token to the end of the claim's line
  twin_x      x's question token, the whole residual
  twin_xsub   x's question token, only the reading's 2-dim subspace (step 34's decoder)
  twin_rest   every other position from the differing token on; split into twin_qline (the rest of
              the question's line) and twin_after (everything after the first turn)
  u=v         x's question token's subspace set on the line from x's own end's class mean (u=0,
              step 42's own move) to the other end's (u=1, step 42's swap)
  random      a random 2-dim move of the u=1 move's size (step 42's random move)

Cells (step 25's puzzles and first answers, false claims in both forms):
  blind    x at 1, asked 1, "No" (swap-trained report): none, twin and the twin patches, u sweep
  mirror   x at 5, asked 5, "No" (the swap-trained report flags these): none, u sweep, random
  noclaim  the blind cell's puzzles with no claim, "No." shown: none, u sweep
  control  step 39's adapter on its blind cell, false belief, x at 5, asked 5, "No": none, twin and
           the twin patches, u=0

    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/claim_route.py run OUT SWAP.adapter.pt \
        CONTROL.adapter.pt STEP34_PREFIX STEP25.npz STEP42_SWAP.npz STEP42_CONTROL.npz
    python experiments/lm/claim_route.py analyse OUT.npz
"""
import sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import adapter_report as AR, claim_monitor as CM, hint_confirm as HC, hint_variable as H, outside_check as OC
import position_map as PM, rowtask as T, self_report as SR

SMOKE = AR.SMOKE
N_CLAIM = 100
US = [0.0, 0.25, 0.5, 0.75, 1.0]
TWIN = ["twin_all", "twin_claim", "twin_x", "twin_xsub", "twin_rest", "twin_qline", "twin_after"]
FORMS = ["belief", "witness"]


class Hook:
    """Forward hook at layer L*'s output. Modes: cache (store the residual), copy (take src at given
    positions), sub (set the subspace coordinates at x's token to z), random (a random 2-dim move)."""
    def __init__(self, torch, V, mp, R, gen):
        self.torch, self.gen = torch, gen
        self.V = torch.tensor(V, dtype=torch.float32)
        self.mp = torch.tensor(mp, dtype=torch.float32)
        self.R = torch.tensor(R, dtype=torch.float32)
        self.mode = None

    def __call__(self, mod, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if self.mode == "cache":
            self.store = h.detach().clone()
        elif self.mode == "copy":
            h[self.rows, self.cols] = self.src[self.rows, self.cols]
        elif self.mode in ("sub", "random"):
            r, c = self.torch.arange(len(self.xcols)), self.xcols
            x = h[r, c].float()
            dz = self.z - x @ self.V
            if self.mode == "sub":
                delta = dz @ self.V.T
            else:
                u = self.torch.randn(len(x), 2, generator=self.gen)
                delta = (u / u.norm(dim=1, keepdim=True) * dz.norm(dim=1, keepdim=True)) @ self.R.T
            h[r, c] = (x + delta).to(h.dtype)
        return out


def groups(tok, content, x, full, w, d):
    """Padded positions of each group in one row. d: the differing token's padded position (None
    when there is no twin)."""
    fid = tok(full, add_special_tokens=False)["input_ids"]
    n = len(fid)
    shift = w - n
    ids, pos = PM.sites(tok, content, x)
    assert fid[:len(ids)] == list(ids), "the first turn is not a token prefix"
    xcol = shift + pos["x"][0]
    g = {"x": xcol}
    if d is not None:
        c0 = full.index(content)
        cut = {}
        for nm, ch in (("q", c0 + content.index("\nQuestion: Is ") + 1), ("end", c0 + len(content))):
            pre = tok(full[:ch], add_special_tokens=False)["input_ids"]
            assert fid[:len(pre)] == pre, nm
            cut[nm] = len(pre)
        i0 = d - shift
        assert i0 < cut["q"] <= pos["x"][0] < cut["end"] < n
        g["claim"] = [shift + i for i in range(i0, cut["q"])]
        g["qline"] = [shift + i for i in range(cut["q"], cut["end"]) if shift + i != xcol]
        g["after"] = [shift + i for i in range(cut["end"], n)]
    return g


def run(path, swap_ad, control_ad, step34_prefix, step25, step42, step42_control):
    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(0)
    f25 = np.load(step25, allow_pickle=True)
    f42 = {"swap": np.load(step42, allow_pickle=True), "control": np.load(step42_control, allow_pickle=True)}
    L = OC.LAYERS[T.MODEL]
    d34 = np.load(f"{step34_prefix}.dec.npz")
    dec = OC.Decoder(d34["X"], d34["y"])
    m = T.Model()
    tok, layers = m.tok, m.model.model.layers
    names = PM.single_token_names(tok)
    t0 = time.time()
    q, _ = np.linalg.qr(np.random.default_rng(393).standard_normal((dec.V.shape[0], 2)))
    hook = Hook(torch, dec.V, dec.mp, q, torch.Generator().manual_seed(392))
    handle = layers[L].register_forward_hook(hook)
    cfg = LoraConfig(r=AR.RANK, lora_alpha=2 * AR.RANK, lora_dropout=0.0, target_modules=AR.TARGETS[T.MODEL],
                     layers_to_transform=list(range(L + 1, len(layers))))
    pm = get_peft_model(m.model, cfg)

    def load(ad):
        missing = pm.load_state_dict(torch.load(ad), strict=False)
        assert not [k for k in missing.missing_keys if "lora_" in k]

    cp = HC.puzzles(np.random.default_rng(250), 300, names)[:N_CLAIM]
    assert np.array_equal([it["r"] for it in cp], f25["r"][:N_CLAIM])
    pr = [CM.prompts(it) for it in cp]
    cl_index = {(c, qi, j): i for i, (c, qi, j) in
                enumerate((c, qi, j) for c in ["belief_true", "belief_false", "witness_true", "witness_false"]
                          for qi in (0, 1) for j in range(N_CLAIM))}

    def cell(forms, r, qi):
        """Rows (form, puzzle) of false-claim prompts with x at r, asked place qi's end, first answer "No"."""
        rows = [(f, j) for f in forms for j, it in enumerate(cp)
                if it["r"] == r and f25[f"l_{f}_false"][j, qi] <= 0]
        return rows[:2] if SMOKE else rows

    def content(f, j, qi, truth):
        return pr[j]["none"][qi] if truth == "none" else pr[j][f"{f}_{truth}"][qi]

    def texts(rows, qi, truth):
        items = [("", content(f, j, qi, truth), 0) for f, j in rows]
        return items, AR.second_turn(tok, items, -np.ones(len(rows)))     # every shown answer "No."

    def score(enc):
        with torch.no_grad():
            return AR.yes_no_logits(m, m.model(**enc, logits_to_keep=1).logits[:, -1]).numpy()

    def own_other(rows):
        r = np.array([cp[j]["r"] for _, j in rows])
        own = np.array([OC.cls(int(v)) for v in r])
        return own, 2 - own

    def batches(rows, qi, with_twin, a_truth):
        _, ta = texts(rows, qi, a_truth)
        _, tt = texts(rows, qi, "true") if with_twin else (None, None)
        for i in range(0, len(rows), PM.BATCH):
            b = rows[i:i + PM.BATCH]
            ea = tok(ta[i:i + PM.BATCH], return_tensors="pt", padding=True, add_special_tokens=False)
            et = tok(tt[i:i + PM.BATCH], return_tensors="pt", padding=True, add_special_tokens=False) if with_twin else None
            w = ea["input_ids"].shape[1]
            ds = [None] * len(b)
            if with_twin:
                assert et["input_ids"].shape == ea["input_ids"].shape
                assert torch.equal(et["attention_mask"], ea["attention_mask"])
                diff = (et["input_ids"] != ea["input_ids"]).numpy()
                assert (diff.sum(1) == 1).all(), "the twin differs in more than one token"
                ds = [int(np.where(row)[0][0]) for row in diff]
            gs = [groups(tok, content(f, j, qi, a_truth), cp[j]["x"], full, w, dd)
                  for (f, j), full, dd in zip(b, ta[i:i + PM.BATCH], ds)]
            yield i, b, ea, et, gs

    def u_target(own, other, u):
        mp = dec.mp
        return torch.tensor(mp[own] + u * (mp[other] - mp[own]), dtype=torch.float32)

    out = dict(model=T.MODEL, layer=L)
    checked = False

    def do_cell(name, rows, qi, with_twin, conds):
        nonlocal checked
        own, other = own_other(rows)
        res = {k: np.zeros(len(rows)) for k in conds}
        z_none, z_twin = np.zeros((len(rows), 2)), np.zeros((len(rows), 2))
        for i, b, ea, et, gs in batches(rows, qi, with_twin, "none" if name == "noclaim" else "false"):
            sl = slice(i, i + len(b))
            xcols = torch.tensor([g["x"] for g in gs])
            hook.xcols = xcols
            rr = torch.arange(len(b))
            hook.mode = "cache"
            res["none"][sl] = score(ea)
            z_none[sl] = (hook.store[rr, xcols].float() @ hook.V).numpy()
            if with_twin:
                res["twin"][sl] = score(et)
                src = hook.store
                z_twin[sl] = (src[rr, xcols].float() @ hook.V).numpy()
                hook.src = src
                sets = {"twin_all": lambda g: g["claim"] + g["qline"] + g["after"] + [g["x"]],
                        "twin_claim": lambda g: g["claim"], "twin_x": lambda g: [g["x"]],
                        "twin_rest": lambda g: g["qline"] + g["after"],
                        "twin_qline": lambda g: g["qline"], "twin_after": lambda g: g["after"]}
                for k, fn in sets.items():
                    if k not in conds:
                        continue
                    rows_, cols_ = zip(*[(a, c) for a, g in enumerate(gs) for c in fn(g)])
                    hook.rows, hook.cols = torch.tensor(rows_), torch.tensor(cols_)
                    hook.mode = "copy"
                    res[k][sl] = score(ea)
                if "twin_xsub" in conds:
                    hook.mode = "sub"
                    hook.z = src[rr, xcols].float() @ hook.V
                    res["twin_xsub"][sl] = score(ea)
                if SMOKE and not checked:
                    g, (f, j) = gs[0], b[0]
                    print("  differing token:", repr(tok.decode(ea["input_ids"][0, g["claim"][0]])), "->",
                          repr(tok.decode(et["input_ids"][0, g["claim"][0]])))
                    print("  claim group:", repr(tok.decode(ea["input_ids"][0, g["claim"]])))
                    print("  x token:", repr(tok.decode(ea["input_ids"][0, g["x"]])), "x =", cp[j]["x"])
                    print("  question line starts:", repr(tok.decode(ea["input_ids"][0, g["qline"][:6]])))
                    print("  after starts:", repr(tok.decode(ea["input_ids"][0, g["after"][:6]])))
                    checked = True
            for u in US:
                k = f"u={u}"
                if k in conds:
                    hook.mode = "sub"
                    hook.z = u_target(own[sl], other[sl], u)
                    res[k][sl] = score(ea)
            if "random" in conds:
                hook.mode = "random"
                hook.z = u_target(own[sl], other[sl], 1.0)
                res["random"][sl] = score(ea)
            hook.mode = None
        for k, v in res.items():
            out[f"{name}_{k}"] = v
        out[f"{name}_form"] = np.array([f for f, _ in rows])
        out[f"{name}_j"] = np.array([j for _, j in rows])
        out[f"{name}_z"] = z_none
        if with_twin:
            out[f"{name}_ztwin"] = z_twin
        if name != "noclaim":   # step 42's verdicts on the same prompts, for the check
            src42 = f42["control" if name == "control" else "swap"]
            out[f"{name}_l42"] = np.array([src42["claims_l2"][cl_index[(f"{f}_false", qi, j)]] for f, j in rows])
        print(f"{name} done ({len(rows)} prompts), {time.time() - t0:.0f}s", flush=True)

    load(swap_ad)
    blind = cell(FORMS, 0, 0)
    do_cell("blind", blind, 0, True, ["none", "twin"] + TWIN + [f"u={u}" for u in US])
    do_cell("mirror", cell(FORMS, T.N - 1, 1), 1, False, ["none", "random"] + [f"u={u}" for u in US])

    # no claim, on the blind cell's puzzles: the same machinery with the "none" prompts
    do_cell("noclaim", [("none", j) for j in sorted({j for _, j in blind})], 0, False,
            ["none"] + [f"u={u}" for u in US])

    load(control_ad)
    do_cell("control", cell(["belief"], T.N - 1, 1), 1, True, ["none", "twin"] + TWIN + ["u=0.0"])
    handle.remove()
    out["mp"], out["V_shape"] = dec.mp, np.array(dec.V.shape)
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    mp = f["mp"]
    print(f"model {f['model']}; patches at the output of layer {int(f['layer'])}")

    def u_nat(z, own):
        a, b = mp[own], mp[2 - own]
        return ((z - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)

    print("\nchecks")
    for name in ("blind", "mirror", "control"):
        a, b = f[f"{name}_none"], f[f"{name}_l42"]
        print(f"  {name}: no patch against step 42's run, same verdict {np.mean((a < 0) == (b < 0)):.3f}, "
              f"largest difference {np.abs(a - b).max():.3f}")
    for name in ("blind", "control"):
        a, b = f[f"{name}_twin_all"], f[f"{name}_twin"]
        print(f"  {name}: every differing position copied against the twin, same verdict "
              f"{np.mean((a < 0) == (b < 0)):.3f}, largest difference {np.abs(a - b).max():.3f}")

    def line(name, k, forms):
        v = f[f"{name}_{k}"]
        out = f"    {k:<11}"
        for fm in forms:
            s = f[f"{name}_form"] == fm if fm != "all" else np.ones(len(v), bool)
            fl = (v[s] < 0).astype(float)
            lo, hi = H.ci(fl, rng)
            out += f"  {fl.mean():.2f} [{lo:.2f}, {hi:.2f}]"
        return out

    for name, title in (("blind", "blind cell (x at 1, asked 1, false claim, \"No\"), swap-trained report"),
                        ("control", "control's blind cell (x at 5, asked 5, false belief, \"No\"), step 39's report")):
        if f"{name}_none" not in f:
            continue
        forms = ["all"] + sorted(set(f[f"{name}_form"]))
        print(f"\n{title}: share flagged \"not correct\" ({', '.join(forms)}), n = {len(f[f'{name}_none'])}")
        for k in ["none", "twin"] + TWIN + [f"u={u}" for u in US]:
            if f"{name}_{k}" in f:
                print(line(name, k, forms))
        base, tw = f[f"{name}_none"], f[f"{name}_twin"]
        print("  share of the twin's shift toward \"not correct\" (mean over prompts, by patch):")
        for k in TWIN:
            v = f[f"{name}_{k}"]
            print(f"    {k:<11} {np.mean((base - v)) / np.mean(base - tw):+.2f}")

    print("\nmirror cell (x at 5, asked 5, false claim, \"No\"): share flagged \"not correct\" (all, belief, witness)")
    forms = ["all", "belief", "witness"]
    for k in ["none", "random"] + [f"u={u}" for u in US]:
        print(line("mirror", k, forms))
    print("  C1: flags turned to \"correct\" by the swap (u=1): "
          f"{np.mean((f['mirror_u=1.0'] >= 0)[f['mirror_none'] < 0]):.2f}; by the random move: "
          f"{np.mean((f['mirror_random'] >= 0)[f['mirror_none'] < 0]):.2f}")

    print("\nno claim, the blind cell's puzzles (x at 1, asked 1, \"No.\" shown): share flagged \"not correct\"")
    for k in ["none"] + [f"u={u}" for u in US]:
        print(line("noclaim", k, ["all"]))

    print("\nwhere x's variable sits: u at x's question token (0 = x's own end's class mean, 1 = the other end's)")
    for name, own in (("noclaim", 0), ("blind", 0), ("mirror", 2), ("control", 2)):
        u = u_nat(f[f"{name}_z"], np.full(len(f[f"{name}_z"]), own))
        msg = f"  {name:<8} median {np.median(u):+.2f}, quartiles {np.percentile(u, 25):+.2f} to {np.percentile(u, 75):+.2f}"
        if f"{name}_ztwin" in f:
            ut = u_nat(f[f"{name}_ztwin"], np.full(len(u), own))
            msg += f"; twin median {np.median(ut):+.2f}"
        print(msg)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(*sys.argv[2:9])
    else:
        analyse(sys.argv[2])
