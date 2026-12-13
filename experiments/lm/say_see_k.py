"""Step 55 of docs/REVIEW_PLAN.md: Say vs See, how many large directions should a monitor read?

Steps 53 and 54 found, on two Qwen2.5 models, that a ridge decoder on the state's 64 largest principal
directions reads a part of the state the answer uses, while the more accurate decoders (ridge on all
features) read a part it ignores. Here decoders on the K largest principal directions, K from 8 to 768,
are fitted from the same caption readings at the layer step 52's test chose, and for each:
  * its accuracy at identifying the test photos, and the share of the objects' differences in its part;
  * step 53's moves (read_swap, read_own, ignored_swap, random_swap of the same rank, read_swap scaled
    to ignored_swap's size), and McNemar tests M1 to M3 as in step 53;
  * notice: under the move of the 64 largest directions toward the other object (step 53's pc64
    read_swap, which steers the answer), how often the decoder's top object becomes that object.
    The same is computed for step 52's decoder (std) and step 53's raw decoder.
K = 64 repeats step 53's pc64 decoder exactly (a check).

    python experiments/lm/say_see_k.py fit OUT52 OUT53 OUT     decoders and shares (no model)
    python experiments/lm/say_see_k.py run OUT52 OUT53 OUT     the moves (the model)
    python experiments/lm/say_see_k.py analyse OUT|SMALL.npz
    python experiments/lm/say_see_k.py slim OUT SMALL.npz
    python experiments/lm/say_see_k.py explore OUT OUT52 OUT53 | SMALL.npz    exploratory, added after the results
OUT52 is step 52's prefix (.clip, .last, .fit, .run), OUT53 step 53's (.fit, .run) for the same model.
MODEL as in say_see.py (Qwen/Qwen2.5-1.5B-Instruct by default); SMOKE as in say_see.py.
"""
import os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM, ident, cos, targets
from say_see_raw import ridge, read_part, share, object_means, LAMS, RAND_SEED, SHUF_SEED

SMOKE = ss.SMOKE
KS = (8, 16, 64) if SMOKE else (8, 16, 32, 64, 128, 256, 512, 768)
MOVES = ("read_swap", "read_own", "ignored_swap", "random_swap", "read_swap_big")
ACC_MARGIN, NOTICE_MIN = 0.02, 0.8      # Q: accurate = within 0.02 of raw's top-1; notices in at least 80%


def fit(out52, out53, out):
    t0 = time.time()
    L = sl.chosen_layer(dict(np.load(out52 + ".run.npz")))
    c, f, fz, f53 = (np.load(p) for p in (out52 + ".clip.npz", out52 + ".last.npz", out52 + ".fit.npz",
                                          out53 + ".fit.npz"))
    li = list(f["layers"]).index(L)
    X = f["last"][:, li].astype(np.float64)
    nf, nt, ne = c["split"]
    cp = c["cap_photo"]
    part = {"fit": cp < nf, "tune": (cp >= nf) & (cp < nf + nt), "test": cp >= nf + nt}
    span = {"tune": (nf, nf + nt), "test": (nf + nt, nf + nt + ne)}
    Y = c["img"][cp]
    mx, my = X[part["fit"]].mean(0), Y[part["fit"]].mean(0)
    Xc = X - mx
    ev, V = np.linalg.eigh(np.cov(Xc[part["fit"]].T))       # as in step 53, so that K = 64 repeats it
    V = V[:, ::-1]
    ev = ev[::-1]
    objs, T, _ = targets(c)
    mu = object_means(c, X, objs)
    i, j = np.triu_indices(len(objs), 1)
    D = mu[j] - mu[i]
    perm = np.random.default_rng(SHUF_SEED).permutation(nf)
    Ysh = c["img"][np.where(cp < nf, perm[np.minimum(cp, nf - 1)], cp)]
    lines = [f"layer {L}, last token of the short question; {X.shape[1]} dimensions. top-1 [mean rank score] "
             f"identifying the photo among {nt} tuning / {ne} test photos (chance {1 / ne:.3f}); S: share of the "
             f"squared differences between the objects' averages in the part the decoder reads"]
    lines.append("  K     variance  penalty   tune           test           shuffled       dims   S      random S")
    save = {}
    for K in KS:
        M = V[:, :K]
        Z = Xc @ M
        Ws = ridge(Z[part["fit"]], (Y - my)[part["fit"]], LAMS)
        res = {(lam, p): ident(Z[part[p]] @ Ws[lam], c["img"][lo:hi] - my, cp[part[p]] - lo)
               for lam in LAMS for p, (lo, hi) in span.items()}
        lam = max(LAMS, key=lambda x: res[(x, "tune")])
        Wsh = ridge(Z[part["fit"]], (Ysh - Ysh[part["fit"]].mean(0))[part["fit"]], [lam])[lam]
        lo, hi = span["test"]
        sh = ident(Z[part["test"]] @ Wsh, c["img"][lo:hi] - Ysh[part["fit"]].mean(0), cp[part["test"]] - lo)
        tu, te = res[(lam, "tune")], res[(lam, "test")]
        Wr = M @ Ws[lam]
        B = read_part(Wr)
        assert SMOKE or B.shape[1] == min(K, Y.shape[1])
        Br, _ = np.linalg.qr(np.random.default_rng(RAND_SEED).standard_normal((X.shape[1], B.shape[1])))
        s, sr = share(D, B), share(D, Br)
        var = ev[:K].sum() / ev.sum()
        lines.append(f"  {K:<4d}  {var:.3f}    {lam:7.0e}   {tu[0]:.3f} [{tu[1]:.3f}]  {te[0]:.3f} [{te[1]:.3f}]  "
                     f"{sh[0]:.3f} [{sh[1]:.3f}]  {B.shape[1]:4d}   {s.mean():.3f}  {sr.mean():.3f}")
        save.update({f"Wr_{K}": Wr, f"lam_{K}": lam, f"tab_{K}": np.array([*tu, *te, *sh]), f"share_{K}": s,
                     f"rshare_{K}": sr, f"var_{K}": var, f"rank_{K}": B.shape[1]})
    # references: step 52's decoder (std) and step 53's raw decoder
    acc_std = float(str(fz["lines"][1 + list(fz["layers"]).index(L)]).split("test ")[1].split()[0])
    acc_raw = float(f53["tab_raw"][2])
    for name, Wr, acc in (("std", fz[f"W{L}"] / fz[f"sx{L}"][:, None], acc_std), ("raw", f53["Wr_raw"], acc_raw)):
        B = read_part(Wr)
        lines.append(f"  {name:4s}  (step {'52' if name == 'std' else '53'}'s decoder)  test top-1 {acc:.3f}  "
                     f"reads {B.shape[1]} dimensions, S {share(D, B).mean():.3f}")
    rep = (float(np.abs(save["Wr_64"] - f53["Wr_pc64"]).max()), float(save["lam_64"]), float(f53["lam_pc64"]))
    lines.append(f"repeat of step 53's pc64 decoder by K = 64: largest difference in the map {rep[0]:.2g}; penalty "
                 f"{rep[1]:.0e} (step 53: {rep[2]:.0e})")
    np.savez(out + ".fit.npz", lines=np.array(lines), mx=mx, my=my, layer=L, ks=np.array(KS), acc_std=acc_std,
             acc_raw=acc_raw, rep=np.array(rep), **save)
    print("\n".join(lines))
    print(f"fit done, {time.time() - t0:.0f}s")


def run(out52, out53, out):
    t0 = time.time()
    ss.check_riddles()
    c, f, r52, fz = (np.load(out52 + s) for s in (".clip.npz", ".last.npz", ".run.npz", ".fit.npz"))
    f53, r53, fk = np.load(out53 + ".fit.npz"), np.load(out53 + ".run.npz"), np.load(out + ".fit.npz")
    L = int(fk["layer"])
    li = list(f["layers"]).index(L)
    objs, T, _ = targets(c)
    assert list(r52["objs"]) == objs and list(fk["ks"]) == list(KS)
    truth, other = r52["truth"], r52["other"]
    texts = [str(t) for t in r52["riddles"][:, 2]]
    lm = LM()
    _, r_last = lm.readings(texts, ss.ASK_NAME, [L])
    h = r_last[:, 0]
    same_read = float(np.abs(h - r52["r_last"][:, list(r52["layers"]).index(L)]).max())
    X = f["last"][:, li].astype(np.float32)          # as in steps 52 and 53, so that K = 64 repeats exactly
    mu = object_means(c, X, objs)
    Dm = mu[other] - h
    print(f"riddle readings differ from step 52's by at most {same_read:.2g}", flush=True)
    dec = {"std": lambda H: cos(sl.decode(fz, L, H), T - fz[f"my{L}"]),
           "raw": lambda H: cos((H - f53["mx"]) @ f53["Wr_raw"], T - f53["my"])}
    for K in KS:
        dec[K] = (lambda W: lambda H: cos((H - fk["mx"]) @ W, T - fk["my"]))(fk[f"Wr_{K}"])
    B64 = read_part(fk["Wr_64"])
    d64 = Dm @ (B64 @ B64.T)                          # step 53's pc64 read_swap: the move that steers the answer
    save = {f"notice_{n}": dec[n](h + d64).astype(np.float32) for n in dec}
    save.update({f"see_{n}": dec[n](h).astype(np.float32) for n in dec})
    for K in KS:
        B = read_part(fk[f"Wr_{K}"])
        Br, _ = np.linalg.qr(np.random.default_rng(RAND_SEED).standard_normal((X.shape[1], B.shape[1])))
        P, R = B @ B.T, Br @ Br.T
        rd = Dm @ P
        ig = Dm - rd
        moves = {"read_swap": rd, "read_own": (mu[truth] - h) @ P, "ignored_swap": ig, "random_swap": Dm @ R,
                 "read_swap_big": rd * (np.linalg.norm(ig, axis=1) / np.linalg.norm(rd, axis=1))[:, None]}
        same, exact, rel, rest, later = sl.check_last(lm, texts[:4], L, moves["read_swap"][:4])
        print(f"K {K} move check: hidden_states vs block output {same:.2g}; moved last token vs the intended state in "
              f"bf16 {exact:.2g}; rounding, as a share of the move's size, {rel:.4f}; other tokens changed by {rest:.2g}; "
              f"next layer changed by up to {later:.3g}", flush=True)
        assert same == 0 and exact == 0 and rest == 0 and later > 0
        for k, dl in moves.items():
            save[f"ans_{K}_{k}"] = np.array(sl.generate_last(lm, texts, L, dl))
            save[f"norm_{K}_{k}"] = np.linalg.norm(dl, axis=1)
            save[f"top_{K}_{k}"] = dec[K](h + dl).argmax(1).astype(np.int8)   # the decoder's top object
        save[f"move_share_{K}"] = share(Dm, B)
        save[f"check_{K}"] = np.array([same, exact, rel, rest, later])
        print(f"K {K} moves, {time.time() - t0:.0f}s", flush=True)
    same64 = int(sum(a == b for a, b in zip(save["ans_64_read_swap"], r53["ans_pc64_read_swap"])))
    print(f"repeat of step 53's pc64 read_swap by K = 64: answers identical in {same64} of {len(texts)}")
    np.savez(out + ".run.npz", objs=np.array(objs), truth=truth, other=other, riddles=r52["riddles"],
             base=r52["base"], full_swap=r53["full_swap"], fit_lines=fk["lines"], ks=np.array(KS), layer=L,
             acc_std=fk["acc_std"], acc_raw=fk["acc_raw"], rep=fk["rep"], same_read=same_read, same64=same64,
             **{f"{a}_{K}": fk[f"{a}_{K}"] for K in KS for a in ("tab", "share", "rshare", "var", "rank", "lam")},
             **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    r = dict(np.load(out + ".run.npz"))
    if os.path.exists(out + ".explore.npz"):
        r.update(dict(np.load(out + ".explore.npz")))
    np.savez_compressed(dst, **r)


def explore(out, out52=None, out53=None):
    """Exploratory, added after seeing step 55's results on the 1.5B model. No model run.
    With OUT52 and OUT53 it computes from the full files and saves OUT.explore.npz; with the small file
    (slim includes those arrays) it prints from them.
      1. how much of the 64-direction move lies in the part std and raw read;
      2. notice under two other moves: std's ignored_swap (steers the answer in steps 52 and 54, and by
         construction leaves std's output unchanged) and the whole move (full_swap)."""
    small = out.endswith(".npz")
    r = dict(np.load(out)) if small else dict(np.load(out + ".run.npz"))
    objs, other, ks = list(r["objs"]), r["other"], [int(k) for k in r["ks"]]
    if not small:
        c, f, r52, fz = (np.load(out52 + s) for s in (".clip.npz", ".last.npz", ".run.npz", ".fit.npz"))
        f53, fk = np.load(out53 + ".fit.npz"), np.load(out + ".fit.npz")
        L = int(fk["layer"])
        X = f["last"][:, list(f["layers"]).index(L)].astype(np.float32)
        h = r52["r_last"][:, list(r52["layers"]).index(L)]
        _, T, _ = targets(c)
        mu = object_means(c, X, objs)
        Dm = mu[other] - h
        Wr = {"std": fz[f"W{L}"] / fz[f"sx{L}"][:, None], "raw": f53["Wr_raw"], **{K: fk[f"Wr_{K}"] for K in ks}}
        mxy = {"std": (fz[f"mx{L}"], fz[f"my{L}"]), "raw": (f53["mx"], f53["my"]), **{K: (fk["mx"], fk["my"]) for K in ks}}
        Bs = {n: read_part(Wr[n]) for n in ("std", "raw", 64)}
        d64 = Dm @ (Bs[64] @ Bs[64].T)
        ig_std = Dm - Dm @ (Bs["std"] @ Bs["std"].T)
        x = {"x_d64_in_std": share(d64, Bs["std"]), "x_d64_in_raw": share(d64, Bs["raw"])}
        for n in Wr:
            dec = lambda H: cos((H - mxy[n][0]) @ Wr[n], T - mxy[n][1])
            x[f"x_top_igstd_{n}"] = dec(h + ig_std).argmax(1).astype(np.int8)
            x[f"x_top_full_{n}"] = dec(h + Dm).argmax(1).astype(np.int8)
        np.savez(out + ".explore.npz", **x)
        r.update(x)
    print("EXPLORATORY, added after seeing step 55's results on the 1.5B model")
    print(f"\n1. share of the 64-direction move's squared size lying in the part each accurate decoder reads: "
          f"std {r['x_d64_in_std'].mean():.3f}, raw {r['x_d64_in_raw'].mean():.3f}")
    print("\n2. share of riddles where the decoder's top object is the target under each move")
    print("   decoder   64-direction move   std's ignored_swap   whole move (full_swap)")
    for n in ["std", "raw"] + ks:
        print(f"   {str(n):8s}  {(r[f'notice_{n}'].argmax(1) == other).mean():4.2f}                "
              f"{(r[f'x_top_igstd_{n}'] == other).mean():4.2f}                 {(r[f'x_top_full_{n}'] == other).mean():4.2f}")


def analyse(out):
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    print("\n".join(str(x) for x in r["fit_lines"]))
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    ks, L, n = [int(k) for k in r["ks"]], int(r["layer"]), len(truth)
    fn = lambda a: sl.first_named(a, objs)
    hit = lambda a: fn(a) == other
    nb = fn(r["base"])
    print(f"\nriddle readings differ from step 52's by at most {float(r['same_read']):.2g}; K = 64 repeats step 53's "
          f"pc64 read_swap answers in {int(r['same64'])} of {n}")
    print(f"unmoved short answer: right object {(nb == truth).mean():.2f}; full_swap (step 52) names the target "
          f"{hit(r['full_swap']).mean():.2f}")
    acc_raw = float(r["acc_raw"])
    print(f"\nat layer {L}: the answer names the target (share of {n} riddles) under each move; notice: share of "
          f"riddles where the decoder's top object is the target under the 64-direction move")
    print("  K     top-1   S      read_swap  read_own  ignored  random  read_big  notice   M1    M2    M3    sizes: "
          "read / ignored")
    hits, rows = {}, {}
    for K in ks:
        hk = {m: hit(r[f"ans_{K}_{m}"]) for m in MOVES}
        hits[K] = hk
        tests = [sl.mcnemar(hk["read_swap"], hk[b]) for b in ("read_own", "ignored_swap", "random_swap")]
        m1 = hk["read_swap"].mean() - hk["read_own"].mean() >= 0.2 and tests[0][2] < 0.05
        m2, m3 = tests[1][2] < 0.05, tests[2][2] < 0.05
        acc = float(r[f"tab_{K}"][2])
        notice = (r[f"notice_{K}"].argmax(1) == other).mean()
        rows[K] = (acc, m1, m2, m3, notice)
        yn = lambda b: "yes" if b else "no "
        print(f"  {K:<4d}  {acc:.3f}   {r[f'share_{K}'].mean():.3f}  {hk['read_swap'].mean():4.2f}       "
              f"{hk['read_own'].mean():4.2f}      {hk['ignored_swap'].mean():4.2f}     {hk['random_swap'].mean():4.2f}    "
              f"{hk['read_swap_big'].mean():4.2f}      {notice:4.2f}     {yn(m1)}   {yn(m2)}   {yn(m3)}   "
              f"{r[f'norm_{K}_read_swap'].mean():6.1f} / {r[f'norm_{K}_ignored_swap'].mean():6.1f}")
    for name, acc in (("std", float(r["acc_std"])), ("raw", acc_raw)):
        print(f"  {name:4s}  {acc:.3f}   notice {(r[f'notice_{name}'].argmax(1) == other).mean():.2f}")
    print("  the decoder's own top object is the target under its read_swap in: " + ", ".join(
        f"K {K} {(r[f'top_{K}_read_swap'] == other).mean():.2f}" for K in ks))
    print("\n  McNemar details (discordant riddles, one-sided p): read_swap vs read_own | vs ignored_swap | vs random_swap")
    for K in ks:
        t = [sl.mcnemar(hits[K]["read_swap"], hits[K][b]) for b in ("read_own", "ignored_swap", "random_swap")]
        print(f"  K {K:<4d} " + " | ".join(f"{a} vs {b}, p {p:.2g}" for a, b, p in t))
    print("\npre-registered tests")
    accs = {K: rows[K][0] for K in ks}
    if all(K in ks for K in (8, 64, 256, 768)):
        t1 = accs[8] < accs[64] < accs[256] < accs[768]
        print(f"  T1 accuracy rises with K (8 < 64 < 256 < 768): {accs[8]:.3f}, {accs[64]:.3f}, {accs[256]:.3f}, "
              f"{accs[768]:.3f}: {'holds' if t1 else 'fails'}")
    if all(K in ks for K in (8, 256)):
        a = sl.mcnemar(hits[256]["read_swap"], hits[8]["read_swap"])
        b = sl.mcnemar(hits[8]["ignored_swap"], hits[256]["ignored_swap"])
        print(f"  T2 read_swap names the target more often at K 256 than at K 8: {hits[256]['read_swap'].mean():.2f} vs "
              f"{hits[8]['read_swap'].mean():.2f}, discordant {a[0]} vs {a[1]}, p {a[2]:.2g}; ignored_swap less often: "
              f"{hits[256]['ignored_swap'].mean():.2f} vs {hits[8]['ignored_swap'].mean():.2f}, discordant {b[0]} vs "
              f"{b[1]}, p {b[2]:.2g}: {'holds' if a[2] < 0.05 and b[2] < 0.05 else 'fails'}")
    on = [K for K in ks if all(rows[K][1:4])]
    print(f"  K whose read part steers the answer (M1, M2 and M3 hold): {on}; smallest {min(on) if on else None}")
    good = [K for K in ks if rows[K][0] >= acc_raw - ACC_MARGIN and all(rows[K][1:4]) and rows[K][4] >= NOTICE_MIN]
    print(f"  Q  a K that is accurate (top-1 at least {acc_raw - ACC_MARGIN:.3f}, raw's minus {ACC_MARGIN}), steers "
          f"(M1-M3) and notices (at least {NOTICE_MIN}): {good if good else 'none'}: {'holds' if good else 'fails'}")
    for K in ks:
        acc, m1, m2, m3, notice = rows[K]
        miss = [w for w, ok in (("accuracy", acc >= acc_raw - ACC_MARGIN), ("M1", m1), ("M2", m2), ("M3", m3),
                                ("notice", notice >= NOTICE_MIN)) if not ok]
        print(f"     K {K:<4d} misses: {', '.join(miss) if miss else 'nothing'}")
    ns = {name: (r[f"notice_{name}"].argmax(1) == other).mean() for name in ("std", "raw")}
    print(f"  N  std and raw notice the 64-direction move in fewer than 30%: std {ns['std']:.2f}, raw {ns['raw']:.2f}: "
          f"{'holds' if max(ns.values()) < 0.3 else 'fails'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("fit", "run"):
        {"fit": fit, "run": run}[cmd](sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "slim":
        slim(sys.argv[2], sys.argv[3])
    elif cmd == "explore":
        explore(*sys.argv[2:5])
    else:
        analyse(sys.argv[2])
