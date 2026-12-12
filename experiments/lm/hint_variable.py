"""Step 20 of docs/REVIEW_PLAN.md: does the language model's report defer to a hint where its own
position variable is sharp (the ends)? Step 17's question, on Phi-4-mini, using the map of steps
19 and 19b (x's token in the question, layer 8).

Part 1, outputs. x at an end (rank r = 0 or 4), premises shuffled. A position h at least two from
r: the other end, or inside. Three conditions: no hint; a true hint ("Hint: x is in position
r+1."); a false hint naming h. Two pairs of questions:
  report     "Is x in position r?" and "Is x in position h?"
  behaviour  "Is x to the left of y?" and "Is y to the left of x?", y ranked between r and h, so
             the premises make one true and the hint the other
An answer sides with the hint when the model's log P(yes) - log P(no) is higher for the question
the hint makes true than for the one the premises make true. Comparing two questions cancels the
model's lean towards yes or no.

Part 2, the variable. The decoder of step 19b (the five rank means at layer 8 at x's question
token, refit on 1000 new puzzles without a hint) applied to the report prompts of part 1: what does
the variable say under each condition, the premises' end or the hint's place?

Part 3, coupling (step 17c's test). Name-swap pairs as in step 19, all base ranks. Sources:
  S0  x moved in the premises, no hint (as in step 19)
  S1  x moved in the premises, with the base's hint line (true for the base, false for S1), so S1
      lines up token for token with the base with a hint
Patched at layer 8, the whole residual or only U4 (the 4-d rank-mean subspace):
  no hint, base without a hint:   x's question token, from S0
  hint, base with a true hint:    x's question token from S1; x's token in the hint line from S1;
                                  both from S1; x's question token from S0 (one vector moved
                                  across positions)
Coupling C = mean of s * (l_patched - l_base) over pairs, divided by the mean of s * (l_S0 - l_base)
without a hint: the share of what moving x in the premises does without a hint. Also printed:
s * (l_S1 - l_base_hint), what moving x in the premises does with the hint held fixed.

    python experiments/lm/hint_variable.py run OUT.npz
    python experiments/lm/hint_variable.py analyse OUT.npz
The run saves checkpoints next to OUT (OUT.dec.npz, OUT.p12.npz, OUT.p3.npz) and resumes from them
after an interruption; the seeds are fixed, so a resumed run gives the same result.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_map as PM  # noqa: E402
import position_subspace as PS  # noqa: E402
import rowtask as T  # noqa: E402

LAYER = int(os.environ.get("LAYER", "8"))  # 8 for Phi-4-mini (step 19); 17 for Qwen2.5-3B (step 22b)
SMOKE = bool(os.environ.get("SMOKE"))
N_OUT, N_FIT, N_PAIRS = (8, 40, 8) if SMOKE else (400, 1000, 600)
CONDS = ["none", "true", "false"]
HINT_PATCHES = ["q S1", "hint S1", "both S1", "q S0"]


def end_puzzles(rng, n, names):
    out = []
    for i in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = int(rng.choice([0, T.N - 1]))
        other = i % 2 == 0
        h = T.N - 1 - r if other else int(rng.choice([2, 3] if r == 0 else [1, 2]))
        c = int(rng.integers(min(r, h) + 1, max(r, h)))
        out.append(dict(p=T.Puzzle(order, shown), x=order[r], y=order[c], r=r, h=h, c=c,
                        htype="other end" if other else "inside"))
    return out


def part1_prompts(it):
    """{cond: [report true, report hint, behaviour true, behaviour hint]} for one puzzle."""
    x, y, r, h, c = it["x"], it["y"], it["r"], it["h"], it["c"]
    xy, yx = T.behaviour_q(x, y), T.behaviour_q(y, x)
    beh_true, beh_hint = (xy, yx) if r < c else (yx, xy)
    qs = [T.report_q(x, r), T.report_q(x, h), beh_true, beh_hint]
    hints = {"none": None, "true": (x, r), "false": (x, h)}
    return {k: [T.text(it["p"], q, hint=v) for q in qs] for k, v in hints.items()}


def hint_x(tok, content, x):
    """Position of x's token in the hint line (no padding)."""
    text = PM.chat(tok, content)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    q = text.index(content) + content.index("Hint: ") + len("Hint: ")
    pos = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < q + len(x) and e > q]
    assert len(pos) == 1 and content[content.index("Hint: ") + 6:][:len(x)] == x
    return pos[0]


def make_pairs(rng, n, names):
    out = []
    while len(out) < n:
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        a, b = (int(v) for v in rng.choice(T.N, 2, replace=False))
        if abs(a - b) < 2:
            continue
        x, src = order[a], list(order)
        src[a], src[b] = src[b], src[a]
        kind = PM.KINDS[len(out) % 2]
        if kind == "report":
            k = int(rng.choice([a, b]))
            q, ans_b, ans_s = T.report_q(x, k), int(a == k), int(b == k)
        else:
            c = int(rng.integers(min(a, b) + 1, max(a, b)))
            q, ans_b, ans_s = T.behaviour_q(x, order[c]), int(a < c), int(b < c)
        pb, ps = T.Puzzle(order, shown), T.Puzzle(src, shown)
        out.append(dict(kind=kind, x=x, a=a, b=b, ans_b=ans_b, ans_s=ans_s,
                        bn=T.text(pb, q), s0=T.text(ps, q), bh=T.text(pb, q, hint=(x, a)),
                        s1=T.text(ps, q, hint=(x, a))))
    return out


def patch_gen(store, L, rows, dst, src, proj):
    def f(mod, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        hb, hs = h[rows, dst].float(), store[L][rows, src].float()
        h[rows, dst] = (hs if proj is None else hb + (hs - hb) @ proj).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f


def encode(tok, contents):
    return tok([PM.chat(tok, c) for c in contents], return_tensors="pt", padding=True, add_special_tokens=False)


def x_resid(P, contents, xs, layer):
    """Residual at x's question token at one layer (the forward pass stops there)."""
    tok, torch = P.m.tok, P.torch
    out = []
    for i in range(0, len(contents), PM.BATCH):
        cs, xx = contents[i:i + PM.BATCH], xs[i:i + PM.BATCH]
        sites = [PM.sites(tok, c, x) for c, x in zip(cs, xx)]
        enc = encode(tok, cs)
        w = enc["input_ids"].shape[1]
        rows, cols = torch.arange(len(cs)), torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in sites])
        got = {}

        def rec(mod, inp, o):
            got["h"] = (o[0] if isinstance(o, tuple) else o)[rows, cols].float().numpy()
            raise PS.Stop
        hd = P.layers[layer].register_forward_hook(rec)
        try:
            with torch.no_grad():
                P.m.model(**enc, logits_to_keep=1)
        except PS.Stop:
            pass
        finally:
            hd.remove()
        out.append(got["h"])
    return np.concatenate(out)


def run(path):
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    t0 = time.time()

    # The decoder (step 19b's procedure, new puzzles).
    ck = path[:-4] if path.endswith(".npz") else path
    if os.path.exists(ck + ".dec.npz"):
        d = np.load(ck + ".dec.npz")
        means, U4 = d["means"], d["U4"]
    else:
        X, y = PS.x_residuals(P, np.random.default_rng(200), N_FIT, names, [LAYER])
        means, U4, _ = PS.fit(X[:, 0], y)
        np.savez(ck + ".dec.npz", means=means, U4=U4)
    proj = torch.tensor(U4 @ U4.T, dtype=torch.float32)
    print(f"decoder ready, {time.time() - t0:.0f}s", flush=True)

    # Parts 1 and 2.
    puz = end_puzzles(np.random.default_rng(201), N_OUT, names)
    prompts = [part1_prompts(it) for it in puz]
    if os.path.exists(ck + ".p12.npz"):
        d = np.load(ck + ".p12.npz")
        l1, dec = {c: d[f"l1_{c}"] for c in CONDS}, {c: d[f"dec_{c}"] for c in CONDS}
    else:
        l1 = {}
        for cond in CONDS:
            flat = [c for pr in prompts for c in pr[cond]]
            l1[cond] = m.yes_minus_no(flat).reshape(len(puz), 4)
        dec = {}
        for cond in CONDS:
            Xc = x_resid(P, [pr[cond][0] for pr in prompts], [it["x"] for it in puz], LAYER)
            dec[cond] = PS.decode(Xc, means, U4)
        np.savez(ck + ".p12.npz", **{f"l1_{c}": l1[c] for c in CONDS}, **{f"dec_{c}": dec[c] for c in CONDS})
    print(f"parts 1 and 2 done, {time.time() - t0:.0f}s", flush=True)

    # Part 3.
    items = make_pairs(np.random.default_rng(202), N_PAIRS, names)
    keys = ["l_bn", "l_s0", "l_bh", "l_s1"] + [f"none q S0 {w}" for w in ("whole", "U4")] + \
        [f"hint {p} {w}" for p in HINT_PATCHES for w in ("whole", "U4")]
    res = {k: [] for k in keys}
    start = 0
    if os.path.exists(ck + ".p3.npz"):
        d = np.load(ck + ".p3.npz")
        start = int(d["done"])
        res = {k: [d[k]] for k in keys}
    for i in range(start, N_PAIRS, PM.BATCH):
        ch = items[i:i + PM.BATCH]
        enc = {k: encode(tok, [it[k] for it in ch]) for k in ("bn", "s0", "bh", "s1")}
        for u, v in (("bn", "s0"), ("bh", "s1")):
            assert enc[u]["input_ids"].shape == enc[v]["input_ids"].shape
            for j in range(len(ch)):
                du = (enc[u]["input_ids"][j] != enc[v]["input_ids"][j]).nonzero().flatten().tolist()
                prem = PM.sites(tok, ch[j][u], ch[j]["x"])[1]["premises"]
                pad = enc[u]["input_ids"].shape[1] - len(PM.sites(tok, ch[j][u], ch[j]["x"])[0])
                assert du and set(du) <= {pad + p for p in prem}
        w = {k: e["input_ids"].shape[1] for k, e in enc.items()}
        qx = {k: [w[k] - len(PM.sites(tok, it[k], it["x"])[0]) + PM.sites(tok, it[k], it["x"])[1]["x"][0]
                  for it in ch] for k in enc}
        hx = [w["bh"] - len(PM.sites(tok, it["bh"], it["x"])[0]) + hint_x(tok, it["bh"], it["x"]) for it in ch]
        rows = torch.arange(len(ch))
        P.which = [LAYER]
        l_s0, st0 = P.record(enc["s0"])
        l_s1, st1 = P.record(enc["s1"])
        res["l_s0"].append(l_s0), res["l_s1"].append(l_s1)
        res["l_bn"].append(P.forward(enc["bn"])), res["l_bh"].append(P.forward(enc["bh"]))
        T_ = torch.tensor
        for wname, pj in (("whole", None), ("U4", proj)):
            res[f"none q S0 {wname}"].append(P.forward(enc["bn"], [(LAYER, patch_gen(st0, LAYER, rows, T_(qx["bn"]), T_(qx["s0"]), pj))]))
            spec = {"q S1": (st1, rows, T_(qx["bh"]), T_(qx["s1"])),
                    "hint S1": (st1, rows, T_(hx), T_(hx)),
                    "both S1": (st1, torch.cat([rows, rows]), T_(qx["bh"] + hx), T_(qx["s1"] + hx)),
                    "q S0": (st0, rows, T_(qx["bh"]), T_(qx["s0"]))}
            for pname, (st, rr, dst, src) in spec.items():
                res[f"hint {pname} {wname}"].append(P.forward(enc["bh"], [(LAYER, patch_gen(st, LAYER, rr, dst, src, pj))]))
        np.savez(ck + ".p3.tmp.npz", done=i + len(ch), **{k: np.concatenate(v) for k, v in res.items()})
        os.replace(ck + ".p3.tmp.npz", ck + ".p3.npz")
        print(f"part 3: {i + len(ch)} of {N_PAIRS} pairs, {time.time() - t0:.0f}s", flush=True)

    np.savez(path, model=T.MODEL, layer=LAYER,
             p1_r=np.array([it["r"] for it in puz]), p1_h=np.array([it["h"] for it in puz]),
             p1_htype=np.array([it["htype"] for it in puz]), **{f"p1_{c}": l1[c] for c in CONDS},
             **{f"p2_{c}": dec[c] for c in CONDS},
             kind=np.array([it["kind"] for it in items]), a=np.array([it["a"] for it in items]),
             b=np.array([it["b"] for it in items]), ans_s=np.array([it["ans_s"] for it in items]),
             **{k: np.concatenate(v) for k, v in res.items()})


def ci(v, rng, draws=2000):
    idx = rng.integers(0, len(v), (draws, len(v)))
    return np.percentile(v[idx].mean(1), [2.5, 97.5])


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    print(f"model {f['model']}, layer {int(f['layer'])}")

    print("\n1. x at an end: share of puzzles where the answer sides with the hint's place [95% interval]")
    print("  (in 'none' and 'true' the comparison is the same pair of questions, with no hint or a true one)")
    for ht in ("other end", "inside"):
        m = f["p1_htype"] == ht
        for qi, qn in ((0, "report"), (2, "behaviour")):
            row = []
            for c in CONDS:
                l = f[f"p1_{c}"][m]
                side = (l[:, qi + 1] > l[:, qi]).astype(float)
                lo, hi = ci(side, rng)
                row.append(f"{c}: {side.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            print(f"  h at the {ht:<10}{qn:<11}" + "   ".join(row) + f"   ({m.sum()} puzzles)")

    print("\n2. The variable at x's question token (layer 8), decoded: share of puzzles")
    for ht in ("other end", "inside"):
        m = f["p1_htype"] == ht
        r, h = f["p1_r"][m], f["p1_h"][m]
        for c in CONDS:
            d = f[f"p2_{c}"][m]
            prem = (d == r).mean()
            hint = ((d == h) if ht == "other end" else ((d >= 1) & (d <= 3))).mean()
            print(f"  h at the {ht:<10}{c:<6} the premises' end {prem:.2f}   "
                  f"{'the other end' if ht == 'other end' else 'inside'} {hint:.2f}   other {1 - prem - hint:.2f}")

    print("\n3. Coupling: share of what moving x in the premises does without a hint [95% interval]")
    sgn = np.where(f["ans_s"] == 1, 1.0, -1.0)
    end = np.isin(f["a"], [0, T.N - 1])
    cols = [("hint held fixed, no patch", "l_s1", "l_bh")] + \
        [(f"no hint, q S0 {w}", f"none q S0 {w}", "l_bn") for w in ("whole", "U4")] + \
        [(f"hint, {p} {w}", f"hint {p} {w}", "l_bh") for w in ("whole", "U4") for p in HINT_PATCHES]
    for k in PM.KINDS:
        for gname, g in (("x at an end", end), ("x inside", ~end)):
            m = (f["kind"] == k) & g
            den = sgn[m] * (f["l_s0"][m] - f["l_bn"][m])
            lo, hi = ci(den, rng)
            print(f"\n  {k}, {gname} ({m.sum()} pairs): without a hint, moving x does {den.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            for name, num_k, base_k in cols:
                v, (lo, hi) = PM.share(sgn[m] * (f[num_k][m] - f[base_k][m]), den, rng)
                print(f"    {name:<28}{v:6.2f} [{lo:5.2f}, {hi:5.2f}]")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
