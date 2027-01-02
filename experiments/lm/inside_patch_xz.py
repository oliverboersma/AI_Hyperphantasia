"""Step 33 of docs/REVIEW_PLAN.md: a reading of both ranks, at both names (Phi-4-mini).

Step 32's answer to "Is x to the left of z?" uses the question's two names together, and the reading
was patched at x's token only. Here a second reading, of z's rank at z's question token, is fitted
the same way, and both readings' directions are patched at once.

Pairs: step 32's kind, new ones (x at rank 1 in one puzzle and 3 in the other, trading places with z).
Patches at L*, source into base, h_base + (h_source - h_base) V V^T at each token:
  xz whole   the whole residual at x's and z's tokens (step 32's 0.78)
  z whole    the whole residual at z's token
  readings   reading X's 2 directions at x's token and reading Z's 2 directions at z's token
  reading z  reading Z's 2 directions at z's token
  means      the 2 directions of the three rank means at each token (float64)
  random     a random 2-dim subspace at each token
Reading X is step 31's (same seed, fit set, layer). Reading Z: 1500 puzzles with z inside, x any
other person, question "Is x to the left of z?", residual at z's token, label z's rank.

    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/inside_patch_xz.py run OUT.npz
    python experiments/lm/inside_patch_xz.py analyse OUT.npz
"""
import sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold, cross_val_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, inside_patch as IP, inside_patch_z as IZ, inside_reading as I, position_map as PM, position_subspace as PS, rowtask as T

PATCHES = ["xz whole", "z whole", "readings", "reading z", "means", "random"]


def z_fit_set(rng, n, names):
    out = []
    for _ in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = int(rng.integers(1, T.N - 1))
        x = order[int(rng.choice([j for j in range(T.N) if j != r]))]
        out.append(dict(content=T.text(T.Puzzle(order, shown), T.behaviour_q(x, order[r])), z=order[r], r=r))
    return out


def z_resid(P, items, layer):
    """Residual at z's question token at one layer (the forward pass stops there)."""
    tok, torch = P.m.tok, P.torch
    out = []
    for i in range(0, len(items), PM.BATCH):
        chunk = items[i:i + PM.BATCH]
        cs = [it["content"] for it in chunk]
        enc = H.encode(tok, cs)
        w = enc["input_ids"].shape[1]
        lens = [len(tok(PM.chat(tok, c), add_special_tokens=False)["input_ids"]) for c in cs]
        rows = torch.arange(len(cs))
        cols = torch.tensor([w - n + IZ.z_pos(tok, c, it["z"]) for n, c, it in zip(lens, cs, chunk)])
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


def subspaces(X, y, seed):
    dec = I.decoder().fit(X, y)
    cv = cross_val_score(I.decoder(), X, y, cv=KFold(2 if I.SMOKE else 5, shuffle=True, random_state=0)).mean()
    V = {"reading": IP.basis((dec[-1].coef_ / dec[0].scale_).T)}
    X64 = X.astype(np.float64)
    means = np.stack([X64[y == r].mean(0) for r in (1, 2, 3)])
    V["means"] = IP.basis((means - means.mean(0)).T)
    V["random"] = np.linalg.qr(np.random.default_rng(seed).normal(size=(X.shape[1], V["reading"].shape[1])))[0]
    return dec, cv, V


def patch2(store, L, rows, sites):
    """sites: list of (cols, proj); proj None means the whole residual."""
    def f(mod, inp, out):
        h = (out[0] if isinstance(out, tuple) else out).clone()
        for cols, p in sites:
            src = store[L][rows, cols]
            if p is None:
                h[rows, cols] = src.to(h.dtype)
            else:
                hb = h[rows, cols].float()
                h[rows, cols] = (hb + (src.float() - hb) @ p).to(h.dtype)
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
    return f


def run(path):
    assert T.TASK == "row"
    L_star, _ = IP.LAYERS[T.MODEL]
    m = T.Model()
    P = PM.Patcher(m)
    torch, tok = P.torch, m.tok
    names = PM.single_token_names(tok)
    t0 = time.time()

    fit = I.inside_puzzles(np.random.default_rng(310), IP.N_FIT, names)
    Xx = H.x_resid(P, [T.text(it["p"], T.report_q(it["x"], 0)) for it in fit], [it["x"] for it in fit], L_star)
    dec_x, cv_x, Vx = subspaces(Xx, np.array([it["r"] for it in fit]), 312)
    zfit = z_fit_set(np.random.default_rng(330), IP.N_FIT, names)
    Xz = z_resid(P, zfit, L_star)
    dec_z, cv_z, Vz = subspaces(Xz, np.array([it["r"] for it in zfit]), 332)
    pj = lambda v: torch.tensor(v @ v.T, dtype=torch.float32)
    print(f"readings at layer {L_star}: cv x {cv_x:.3f}, z {cv_z:.3f}; dims x {[v.shape[1] for v in Vx.values()]}, "
          f"z {[v.shape[1] for v in Vz.values()]}, {time.time() - t0:.0f}s", flush=True)

    items = IZ.pairs(np.random.default_rng(331), IP.N_PAIRS, names)
    P.which = [L_star]
    n, d = len(items), Xx.shape[1]
    l_base, l_src = np.zeros(n), np.zeros(n)
    l_p = np.zeros((len(PATCHES), n))
    h = {k: np.zeros((n, d), np.float32) for k in ["bx", "sx", "bz", "sz"]}
    for i in range(0, n, PM.BATCH):
        chunk = items[i:i + PM.BATCH]
        sl = slice(i, i + len(chunk))
        sites = [PM.sites(tok, it["base"], it["x"]) for it in chunk]
        zs = [IZ.z_pos(tok, it["base"], it["z"]) for it in chunk]
        for it, (ib, pb), zb in zip(chunk, sites, zs):
            is_, ps_ = PM.sites(tok, it["src"], it["x"])
            assert len(ib) == len(is_) and pb == ps_ and zb == IZ.z_pos(tok, it["src"], it["z"])
            diff = [j for j, (u, v) in enumerate(zip(ib, is_)) if u != v]
            assert diff and set(diff) <= set(pb["premises"]), diff
        enc_b = H.encode(tok, [it["base"] for it in chunk])
        enc_s = H.encode(tok, [it["src"] for it in chunk])
        assert enc_b["input_ids"].shape == enc_s["input_ids"].shape
        w = enc_b["input_ids"].shape[1]
        rows = torch.arange(len(chunk))
        cx = torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in sites])
        cz = torch.tensor([w - len(ids) + zp for (ids, _), zp in zip(sites, zs)])
        l_src[sl], store = P.record(enc_s)
        l_base[sl], store_b = P.record(enc_b)
        for k, st, c in [("bx", store_b, cx), ("sx", store, cx), ("bz", store_b, cz), ("sz", store, cz)]:
            h[k][sl] = st[L_star][rows, c].float().numpy()
        spec = {"xz whole": [(cx, None), (cz, None)], "z whole": [(cz, None)],
                "readings": [(cx, pj(Vx["reading"])), (cz, pj(Vz["reading"]))],
                "reading z": [(cz, pj(Vz["reading"]))],
                "means": [(cx, pj(Vx["means"])), (cz, pj(Vz["means"]))],
                "random": [(cx, pj(Vx["random"])), (cz, pj(Vz["random"]))]}
        for pi, k in enumerate(PATCHES):
            l_p[pi, sl] = P.forward(enc_b, [(L_star, patch2(store, L_star, rows, spec[k]))])
        if (i // PM.BATCH) % 10 == 0:
            print(f"pairs {i + len(chunk)}/{n}, {time.time() - t0:.0f}s", flush=True)

    pr = {}
    for nm, dec, V, b, s in [("x", dec_x, Vx, h["bx"], h["sx"]), ("z", dec_z, Vz, h["bz"], h["sz"])]:
        pr[f"{nm}_base"], pr[f"{nm}_source"] = dec.predict(b), dec.predict(s)
        for k in ["reading", "means", "random"]:
            pr[f"{nm}_{k}"] = dec.predict(b + (s - b) @ (V[k] @ V[k].T))
    np.savez(path, model=T.MODEL, L_star=L_star, cv_x=cv_x, cv_z=cv_z, patches=np.array(PATCHES),
             a=np.array([it["a"] for it in items]), b=np.array([it["b"] for it in items]),
             l_base=l_base, l_src=l_src, l_p=l_p, **{f"read_{k}": v for k, v in pr.items()})
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    a, b = f["a"], f["b"]
    s = np.where(b < 2, 1.0, -1.0)
    D = s * (f["l_src"] - f["l_base"])
    print(f"model {f['model']}: {len(a)} name-swap pairs, x and z at positions 2 and 4, trading places; "
          f"question: is x to the left of z?")
    print(f"readings at layer {int(f['L_star'])}, 5-fold within their fit sets: x {float(f['cv_x']):.3f}, z {float(f['cv_z']):.3f}")
    lo, hi = H.ci(D, rng)
    print(f"\nclean: D = {D.mean():.3f} [{lo:.3f}, {hi:.3f}], D > 0 on {(D > 0).mean():.3f}")
    print(f"  right: base {((f['l_base'] > 0) == (a < 2)).mean():.3f}, source {((f['l_src'] > 0) == (b < 2)).mean():.3f}")
    print(f"\nat layer {int(f['L_star'])}: share F [95% interval] (exact; mean change in logits)")
    for pi, k in enumerate(f["patches"]):
        e = s * (f["l_p"][pi] - f["l_base"])
        v, (lo, hi) = PM.share(e, D, rng)
        print(f"  {str(k):<10} {v:.2f} [{lo:.2f}, {hi:.2f}] ({v:.4f}; {e.mean():+.3f})")
    print("\nwhat each reading reads: the base's rank / the source's rank")
    for nm, rb, rs in [("x", a, b), ("z", b, a)]:
        for k in ["base", "source", "reading", "means", "random"]:
            r = f[f"read_{nm}_{k}"]
            print(f"  reading {nm}, {k:<8} {(r == rb).mean():.3f} / {(r == rs).mean():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
