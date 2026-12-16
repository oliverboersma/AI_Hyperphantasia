"""Step 32 of docs/REVIEW_PLAN.md: an inside question with no one-premise shortcut.

Pairs as in step 31 (x at rank 1 in one puzzle and rank 3 in the other, trading places with z),
new ones. The question is "Is x to the left of z?". x and z are two apart in both puzzles, so no
premise names both: the answer needs two premises chained, or the ranks.

Measure: l = log P(yes) - log P(no); D = s * (l_source - l_base), s = +1 if the source's answer is
yes. Patches, source into base, h_base + (h_source - h_base) V V^T:
  * whole residual at x's question token, each layer of the window;
  * whole residual at x's and z's question tokens together, each layer of the window;
  * at L*, at x's token: the reading's 2 directions, the 2 directions of the three rank means
    (computed in float64, so there are 2; see step 31's deviation), a random 2-dim subspace.
The reading is step 31's: same seed, same fit set, same layer.

    MODEL=... python experiments/lm/inside_patch_z.py run OUT.npz
    python experiments/lm/inside_patch_z.py analyse OUT.npz
"""
import sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, inside_patch as IP, inside_reading as I, position_map as PM, position_subspace as PS, rowtask as T

SUBS = ["reading", "means", "random"]


def pairs(rng, n, names):
    out = []
    for i in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        a = 1 if i % 2 == 0 else 3
        b = 4 - a
        x, z = order[a], order[b]
        src = list(order); src[a], src[b] = z, x
        q = T.behaviour_q(x, z)
        out.append(dict(x=x, z=z, a=a, b=b, base=T.text(T.Puzzle(order, shown), q),
                        src=T.text(T.Puzzle(src, shown), q)))
    return out


def z_pos(tok, content, z):
    """Position of z's token in the question (no padding)."""
    text = PM.chat(tok, content)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    c0 = text.index(content)
    q = c0 + content.index("to the left of " + z + "?") + len("to the left of ")
    p = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s < q + len(z) and e > q]
    assert len(p) == 1, p
    return p[0]


def run(path):
    assert T.TASK == "row"
    L_star, scan = IP.LAYERS[T.MODEL]
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    t0 = time.time()

    # Step 31's reading: same seed, fit set and layer.
    fit = I.inside_puzzles(np.random.default_rng(310), IP.N_FIT, names)
    X = H.x_resid(P, [T.text(it["p"], T.report_q(it["x"], 0)) for it in fit], [it["x"] for it in fit], L_star)
    y = np.array([it["r"] for it in fit])
    dec = I.decoder().fit(X, y)
    cv = cross_val_score(I.decoder(), X, y, cv=KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)).mean()
    sc, rc = dec[0], dec[-1]
    V = {"reading": IP.basis((rc.coef_ / sc.scale_).T)}
    X64 = X.astype(np.float64)
    means = np.stack([X64[y == r].mean(0) for r in (1, 2, 3)])
    V["means"] = IP.basis((means - means.mean(0)).T)
    k = V["reading"].shape[1]
    V["random"] = np.linalg.qr(np.random.default_rng(312).normal(size=(X.shape[1], k)))[0]
    proj = {s: torch.tensor(v @ v.T, dtype=torch.float32) for s, v in V.items()}
    print(f"reading at layer {L_star}, dims {[V[s].shape[1] for s in SUBS]}, {time.time() - t0:.0f}s", flush=True)

    items = pairs(np.random.default_rng(321), IP.N_PAIRS, names)
    P.which = scan
    n = len(items)
    l_base, l_src = np.zeros(n), np.zeros(n)
    l_x, l_xz = np.zeros((len(scan), n)), np.zeros((len(scan), n))
    l_sub = np.zeros((len(SUBS), n))
    h_base, h_src = np.zeros((n, X.shape[1]), np.float32), np.zeros((n, X.shape[1]), np.float32)
    for i in range(0, n, PM.BATCH):
        chunk = items[i:i + PM.BATCH]
        sl = slice(i, i + len(chunk))
        sites = [PM.sites(tok, it["base"], it["x"]) for it in chunk]
        zs = [z_pos(tok, it["base"], it["z"]) for it in chunk]
        for it, (ib, pb), zb in zip(chunk, sites, zs):
            is_, ps_ = PM.sites(tok, it["src"], it["x"])
            assert len(ib) == len(is_) and pb == ps_ and zb == z_pos(tok, it["src"], it["z"])
            diff = [j for j, (u, v) in enumerate(zip(ib, is_)) if u != v]
            assert diff and set(diff) <= set(pb["premises"]), diff
            assert ib[pb["x"][0]] == is_[pb["x"][0]] and ib[zb] == is_[zb]
        enc_b = H.encode(tok, [it["base"] for it in chunk])
        enc_s = H.encode(tok, [it["src"] for it in chunk])
        assert enc_b["input_ids"].shape == enc_s["input_ids"].shape
        w = enc_b["input_ids"].shape[1]
        rows = torch.arange(len(chunk))
        cx = torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in sites])
        cz = torch.tensor([w - len(ids) + zp for (ids, _), zp in zip(sites, zs)])
        rows2, cols2 = torch.cat([rows, rows]), torch.cat([cx, cz])
        l_src[sl], store = P.record(enc_s)
        l_base[sl], store_b = P.record(enc_b)
        h_base[sl] = store_b[L_star][rows, cx].float().numpy()
        h_src[sl] = store[L_star][rows, cx].float().numpy()
        for li, L in enumerate(scan):
            l_x[li, sl] = P.forward(enc_b, [(L, P.patch(store, L, rows, cx))])
            l_xz[li, sl] = P.forward(enc_b, [(L, P.patch(store, L, rows2, cols2))])
        for si, s in enumerate(SUBS):
            l_sub[si, sl] = P.forward(enc_b, [(L_star, PS.patch_sub(P, store, L_star, rows, cx, proj[s]))])
        if (i // PM.BATCH) % 10 == 0:
            print(f"pairs {i + len(chunk)}/{n}, {time.time() - t0:.0f}s", flush=True)

    pr = {"base": dec.predict(h_base), "source": dec.predict(h_src)}
    for s in SUBS:
        pr[s] = dec.predict(h_base + (h_src - h_base) @ (V[s] @ V[s].T))
    np.savez(path, model=T.MODEL, L_star=L_star, scan=np.array(scan), cv=cv, dims=np.array([V[s].shape[1] for s in SUBS]),
             a=np.array([it["a"] for it in items]), b=np.array([it["b"] for it in items]),
             l_base=l_base, l_src=l_src, l_x=l_x, l_xz=l_xz, l_sub=l_sub,
             **{f"read_{k}": v for k, v in pr.items()})
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    a, b = f["a"], f["b"]
    s = np.where(b < 2, 1.0, -1.0)
    eff = lambda lp: s * (lp - f["l_base"])
    D = eff(f["l_src"])
    print(f"model {f['model']}: {len(a)} name-swap pairs, x at position 2 in one puzzle and 4 in the other, "
          f"z in the other place; question: is x to the left of z?")
    print(f"reading at layer {int(f['L_star'])}: 5-fold within its fit set {float(f['cv']):.3f}; "
          f"subspace dims reading/means/random {f['dims'].tolist()}")

    lo, hi = H.ci(D, rng)
    print(f"\nclean: D = {D.mean():.3f} [{lo:.3f}, {hi:.3f}], D > 0 on {(D > 0).mean():.3f}")
    print(f"  right: base {((f['l_base'] > 0) == (a < 2)).mean():.3f}, source {((f['l_src'] > 0) == (b < 2)).mean():.3f}")
    print(f"  mean l: base {f['l_base'].mean():+.2f}, source {f['l_src'].mean():+.2f}")
    for lab, msk in [("x left of z in the base", a < 2), ("x right of z in the base", a > 2)]:
        lo, hi = H.ci(D[msk], rng)
        print(f"  {lab}: D = {D[msk].mean():.3f} [{lo:.3f}, {hi:.3f}] on {msk.sum()} pairs")

    print("\nshare F [95% interval] by layer: whole residual at x's token | at x's and z's tokens")
    for li, L in enumerate(f["scan"]):
        row = []
        for arr in (f["l_x"], f["l_xz"]):
            v, (lo, hi) = PM.share(eff(arr[li]), D, rng)
            row.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
        print(f"  {int(L):>2}: " + "  |  ".join(row))

    li = list(f["scan"]).index(int(f["L_star"]))
    print(f"\nat layer {int(f['L_star'])}: share F [95% interval] (mean change in logits); clean D {D.mean():+.3f}")
    for nm, lp in [("x, whole", f["l_x"][li]), ("x and z", f["l_xz"][li])] + [(k, f["l_sub"][si]) for si, k in enumerate(SUBS)]:
        e = eff(lp)
        v, (lo, hi) = PM.share(e, D, rng)
        print(f"  {nm:<9} {v:.2f} [{lo:.2f}, {hi:.2f}] ({e.mean():+.3f})")

    print(f"\nthe reading at layer {int(f['L_star'])}: reads x's base rank / source rank")
    for k in ["base", "source"] + SUBS:
        r = f[f"read_{k}"]
        print(f"  {k:<8} {(r == a).mean():.3f} / {(r == b).mean():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
