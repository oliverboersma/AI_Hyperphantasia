"""Step 53 of docs/REVIEW_PLAN.md: Say vs See, a decoder that weighs the state's large directions.

In step 52, at layer 24 at the last token of the short question, the decoder (ridge on standardised
features) read a part of the state that holds only 0.11 of the differences between objects, and
moving that part never moved the answer, while moving the part it ignores did. Here two other
decoders from the same readings are fitted:
  raw    ridge on the centred features, not standardised (the penalty, from a wider range, chosen on
         the tuning photos)
  pc64   ridge on the state's 64 largest principal components (of the fitting captions' readings)
For each: the share of the objects' differences in the part it reads, and step 52's moves at layer
24 (read_swap, read_own, ignored_swap, random_swap of the same rank, and read_swap scaled to
ignored_swap's size).

    python experiments/lm/say_see_raw.py fit OUT52 OUT       decoders, shares (no model)
    python experiments/lm/say_see_raw.py run OUT52 OUT       the moves (the model)
    python experiments/lm/say_see_raw.py analyse OUT|SMALL.npz
    python experiments/lm/say_see_raw.py slim OUT SMALL.npz
    python experiments/lm/say_see_raw.py explore OUT|SMALL.npz [SMALL52.npz]   exploratory, added after the results
The layer is the one step 52's test chose on OUT52 (24 for Qwen2.5-1.5B). MODEL as in say_see.py.
OUT52 is step 52's prefix (its .clip, .last, .fit and .run files). SMOKE as in say_see.py.
"""
import os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM, ident, cos, names_in, targets, RIDDLES, ASK_NAME, MOVE_SEED

SMOKE = ss.SMOKE
LAMS = [10.0 ** k for k in range(9)]           # 1 to 1e8: raw features need a wider range than step 52's
K_PC = 64
RAND_SEED, SHUF_SEED = 5301, 5302
NEW = ("raw", "pc64")
MOVES = ("read_swap", "read_own", "ignored_swap", "random_swap", "read_swap_big")


def ridge(Z, Y, lams):
    s, V = np.linalg.eigh(Z.T @ Z)
    VZY = V.T @ (Z.T @ Y)
    return {lam: V @ (VZY / (s + lam)[:, None]) for lam in lams}


def read_part(Wr):
    """Orthonormal basis of the part of the state a decoder reads: the span of its raw-feature map."""
    U, s, _ = np.linalg.svd(Wr, full_matrices=False)
    return U[:, s > s[0] * 1e-6]


def share(D, B):
    """Share of each difference's squared size lying in the span of the orthonormal basis B."""
    return np.linalg.norm(D @ B, axis=1) ** 2 / np.linalg.norm(D, axis=1) ** 2


def object_means(c, X, objs):
    nf = int(c["split"][0])
    return np.array([X[np.array([c["cap_photo"][i] < nf and o in names_in(s)
                                 for i, s in enumerate(c["captions"])])].mean(0) for o in objs])


def fit(out52, out):
    t0 = time.time()
    L = sl.chosen_layer(dict(np.load(out52 + ".run.npz")))   # the layer step 52's test chose (24 on 1.5B)
    c, f, fz = np.load(out52 + ".clip.npz"), np.load(out52 + ".last.npz"), np.load(out52 + ".fit.npz")
    li = list(f["layers"]).index(L)
    X = f["last"][:, li].astype(np.float64)
    nf, nt, ne = c["split"]
    cp = c["cap_photo"]
    part = {"fit": cp < nf, "tune": (cp >= nf) & (cp < nf + nt), "test": cp >= nf + nt}
    span = {"tune": (nf, nf + nt), "test": (nf + nt, nf + nt + ne)}
    Y = c["img"][cp]
    mx, my = X[part["fit"]].mean(0), Y[part["fit"]].mean(0)
    Xc = X - mx
    lines = [f"layer {L}, last token of the short question: top-1 [mean rank score] identifying the photo among "
             f"{nt} tuning / {ne} test photos; chance {1 / ne:.3f}"]
    maps = {"std": np.eye(X.shape[1]) / fz[f"sx{L}"][None]}       # step 52's decoder, for reference
    ev, V = np.linalg.eigh(np.cov(Xc[part["fit"]].T))
    maps["raw"] = np.eye(X.shape[1])
    maps["pc64"] = V[:, ::-1][:, :K_PC]
    pc_share = ev[::-1][:K_PC].sum() / ev.sum()
    save = {}
    for name in NEW:
        M = maps[name]
        Z = Xc @ M
        Ws = ridge(Z[part["fit"]], (Y - my)[part["fit"]], LAMS)
        res = {(lam, p): ident(Z[part[p]] @ Ws[lam], c["img"][lo:hi] - my, cp[part[p]] - lo)
               for lam in LAMS for p, (lo, hi) in span.items()}
        lam = max(LAMS, key=lambda x: res[(x, "tune")])
        perm = np.random.default_rng(SHUF_SEED).permutation(nf)
        Ysh = c["img"][np.where(cp < nf, perm[np.minimum(cp, nf - 1)], cp)]
        Wsh = ridge(Z[part["fit"]], (Ysh - Ysh[part["fit"]].mean(0))[part["fit"]], [lam])[lam]
        lo, hi = span["test"]
        sh = ident(Z[part["test"]] @ Wsh, c["img"][lo:hi] - Ysh[part["fit"]].mean(0), cp[part["test"]] - lo)
        tu, te = res[(lam, "tune")], res[(lam, "test")]
        lines.append(f"  {name:5s} penalty {lam:9.0e}  tune {tu[0]:.3f} [{tu[1]:.3f}]  test {te[0]:.3f} [{te[1]:.3f}]  "
                     f"shuffled pairs: test {sh[0]:.3f} [{sh[1]:.3f}]")
        save.update({f"Wr_{name}": M @ Ws[lam], f"lam_{name}": lam, f"tab_{name}": np.array([*tu, *te, *sh])})
    t52 = [float(x) for x in str(fz["lines"][1 + list(fz["layers"]).index(L)]).split("test ")[1].split()[:1]]
    lines.append(f"  std   (step 52's decoder) test top-1 {t52[0]:.3f}")
    lines.append(f"  the 64 largest principal components hold {pc_share:.3f} of the fitting captions' variance")
    # the part each decoder reads, and how much of the objects' differences lies in it
    objs, T, _ = targets(c)
    mu = object_means(c, X, objs)
    i, j = np.triu_indices(len(objs), 1)
    D = mu[j] - mu[i]
    Wr = {"std": fz[f"W{L}"] / fz[f"sx{L}"][:, None], "raw": save["Wr_raw"], "pc64": save["Wr_pc64"]}
    lines.append("share of the squared differences between the objects' averages lying in the part each decoder reads "
                 "(and in a random part of the same size)")
    for name in ("std",) + NEW:
        B = read_part(Wr[name])
        Br, _ = np.linalg.qr(np.random.default_rng(RAND_SEED).standard_normal((X.shape[1], B.shape[1])))
        lines.append(f"  {name:5s} reads {B.shape[1]:4d} dimensions: {share(D, B).mean():.3f} (random part "
                     f"{share(D, Br).mean():.3f})")
        save[f"share_{name}"] = share(D, B)
    np.savez(out + ".fit.npz", lines=np.array(lines), mx=mx, my=my, layer=L, **save)
    print("\n".join(lines))
    print(f"fit done, {time.time() - t0:.0f}s")


def run(out52, out):
    t0 = time.time()
    ss.check_riddles()
    c, f, r52, fz = (np.load(out52 + s) for s in (".clip.npz", ".last.npz", ".run.npz", ".fit.npz"))
    f3 = np.load(out + ".fit.npz")
    L = int(f3["layer"])
    li = list(f["layers"]).index(L)
    objs, T, _ = targets(c)
    assert list(r52["objs"]) == objs
    truth, other = r52["truth"], r52["other"]
    texts = [str(t) for t in r52["riddles"][:, 2]]
    lm = LM()
    _, r_last = lm.readings(texts, ASK_NAME, [L])
    h = r_last[:, 0]
    same_read = float(np.abs(h - r52["r_last"][:, list(r52["layers"]).index(L)]).max())
    X = f["last"][:, li].astype(np.float32)          # as in step 52, so that its moves repeat exactly
    mu = object_means(c, X, objs)
    full = sl.generate_last(lm, texts, L, mu[other] - h)
    same_full = sum(a == b for a, b in zip(full, r52[f"ans_{L}_full_swap"]))
    print(f"repeat of step 52: riddle readings differ by at most {same_read:.2g}; full_swap answers identical in "
          f"{same_full} of {len(texts)}", flush=True)
    save = {"full_swap": np.array(full)}
    for name in NEW:
        Wr = f3[f"Wr_{name}"]
        B = read_part(Wr)
        Br, _ = np.linalg.qr(np.random.default_rng(RAND_SEED).standard_normal((X.shape[1], B.shape[1])))
        P, R = B @ B.T, Br @ Br.T
        Dm = mu[other] - h
        rd = Dm @ P
        ig = Dm - rd
        moves = {"read_swap": rd, "read_own": (mu[truth] - h) @ P, "ignored_swap": ig, "random_swap": Dm @ R,
                 "read_swap_big": rd * (np.linalg.norm(ig, axis=1) / np.linalg.norm(rd, axis=1))[:, None]}
        same, exact, rel, rest, later = sl.check_last(lm, texts[:4], L, moves["read_swap"][:4])
        print(f"{name} move check: hidden_states vs block output {same:.2g}; moved last token vs the intended state in "
              f"bf16 {exact:.2g}; rounding, as a share of the move's size, {rel:.4f}; other tokens changed by {rest:.2g}; "
              f"next layer changed by up to {later:.3g}", flush=True)
        assert same == 0 and exact == 0 and rest == 0 and later > 0
        dec = lambda Hm: cos((Hm - f3["mx"]) @ Wr, T - f3["my"])
        save[f"see_{name}"] = dec(h)
        for k, dl in moves.items():
            save[f"ans_{name}_{k}"] = np.array(sl.generate_last(lm, texts, L, dl))
            save[f"norm_{name}_{k}"] = np.linalg.norm(dl, axis=1)
            save[f"see_{name}_{k}"] = dec(h + dl)
        save[f"rank_{name}"] = B.shape[1]
        save[f"move_share_{name}"] = share(Dm, B)
        save[f"check_{name}"] = np.array([same, exact, rel, rest, later])
        print(f"{name} moves, {time.time() - t0:.0f}s", flush=True)
    np.savez(out + ".run.npz", objs=np.array(objs), truth=truth, other=other, riddles=r52["riddles"],
             base=r52["base"], full52=r52[f"ans_{L}_full_swap"], read_own52=r52[f"ans_{L}_read_own"],
             fit_lines=f3["lines"], same_read=same_read, same_full=same_full, layer=L,
             **{f"share_{n}": f3[f"share_{n}"] for n in ("std",) + NEW}, **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    np.savez_compressed(dst, **dict(np.load(out + ".run.npz")))


def analyse(out):
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    print("\n".join(str(x) for x in r["fit_lines"]))
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    n = len(truth)
    L = int(r["layer"]) if "layer" in r else 24   # step 53's files predate the key
    fn = lambda a: sl.first_named(a, objs)
    nb = fn(r["base"])
    print(f"\nrepeat of step 52: riddle readings differ by at most {float(r['same_read']):.2g}; full_swap answers "
          f"identical in {int(r['same_full'])} of {n}")
    full = fn(r["full_swap"]) == other
    own52 = fn(r["read_own52"]) == other
    print(f"power at layer {L} (step 52): full_swap names the target {full.mean():.2f}, read_own {own52.mean():.2f}")
    for name in NEW:
        print(f"\n{name}: reads {int(r[f'rank_{name}'])} dimensions; share of the swap moves in its part "
              f"{r[f'move_share_{name}'].mean():.3f}; move check rounding {r[f'check_{name}'][2]:.4f} of the move's size")
        s = r[f"see_{name}"]
        print(f"  see on the riddles: top-1 {(s.argmax(1) == truth).mean():.2f} [{sl.rank_scores(s, truth).mean():.3f}]")
        print("  move              size   see's top: target  own   answer names: target  own   none")
        print(f"  {'none':15s}  {'':5s}              {(s.argmax(1) == other).mean():4.2f}  {(s.argmax(1) == truth).mean():4.2f}"
              f"                 {(nb == other).mean():4.2f}  {(nb == truth).mean():4.2f}  {(nb < 0).mean():4.2f}")
        hit = {}
        for k in MOVES:
            a = fn(r[f"ans_{name}_{k}"])
            st = r[f"see_{name}_{k}"].argmax(1)
            hit[k] = a == other
            print(f"  {k:15s}  {r[f'norm_{name}_{k}'].mean():5.1f}              {(st == other).mean():4.2f}  "
                  f"{(st == truth).mean():4.2f}                 {(a == other).mean():4.2f}  {(a == truth).mean():4.2f}  "
                  f"{(a < 0).mean():4.2f}")
        for a_, b_, test in (("read_swap", "read_own", "M1"), ("read_swap", "ignored_swap", "M2"),
                             ("read_swap", "random_swap", "M3"), ("read_swap_big", "ignored_swap", "reported")):
            k1, k2, p = sl.mcnemar(hit[a_], hit[b_])
            print(f"  {test:8s} {a_} {hit[a_].mean():.2f} vs {b_} {hit[b_].mean():.2f}: difference "
                  f"{hit[a_].mean() - hit[b_].mean():+.2f}; discordant {k1} vs {k2}, one-sided p {p:.2g}")
    print(f"\nexamples ([right -> target] riddle: unmoved | raw read_swap | pc64 read_swap | pc64 ignored_swap)")
    for i in range(min(n, 12)):
        print(f"  [{objs[truth[i]]} -> {objs[other[i]]}] {r['riddles'][i, 2]}\n      "
              + " | ".join(repr(str(x)) for x in (r["base"][i], r["ans_raw_read_swap"][i], r["ans_pc64_read_swap"][i],
                                                    r["ans_pc64_ignored_swap"][i])))


def explore(out, f52=None):
    """Exploratory, added after seeing step 53's results: which decoder agrees with what the model says,
    where it says something other than the riddle's object. Step 52's decoder ("std") is read from
    step 52's small results file in this folder."""
    from sklearn.metrics import roc_auc_score
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    r52 = dict(np.load(f52 or os.path.join(os.path.dirname(os.path.abspath(__file__)), "say_see_last_qwen1.5b.npz")))
    L = int(r["layer"]) if "layer" in r else 24
    objs, truth = list(r["objs"]), r["truth"]
    assert list(r52["objs"]) == objs and (r52["truth"] == truth).all()
    nb = sl.first_named(r["base"], objs)
    named, wrong = nb >= 0, (nb >= 0) & (nb != truth)
    print("EXPLORATORY, added after seeing step 53's results")
    print(f"\nthe unmoved short answer names one of the 50 objects in {named.sum()} riddles; another object than the "
          f"right one in {wrong.sum()}")
    print("decoder   top-1 is the object the answer names   where the answer names another object:   AUC, right answer")
    print("          (of the riddles naming one)               top-1 = that object   = the right one     from rank score")
    for name, sims in (("std", r52[f"see_{L}"]), ("raw", r["see_raw"]), ("pc64", r["see_pc64"])):
        top = sims.argmax(1)
        auc = roc_auc_score(nb == truth, sl.rank_scores(sims, truth))
        print(f"  {name:5s}   {(top == nb)[named].mean():.2f}                                      "
              f"{(top == nb)[wrong].sum()} of {wrong.sum()}               {(top == truth)[wrong].sum()} of {wrong.sum()}"
              f"            {auc:.2f}")
    print("\nthe riddles where the answer names another object (right -> named: std top | raw top | pc64 top)")
    for i in np.where(wrong)[0]:
        print(f"  {objs[truth[i]]} -> {objs[nb[i]]} ({str(r['base'][i])!r}): " + " | ".join(
            objs[m[i].argmax()] for m in (r52[f"see_{L}"], r["see_raw"], r["see_pc64"])))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("fit", "run"):
        {"fit": fit, "run": run}[cmd](sys.argv[2], sys.argv[3])
    elif cmd == "slim":
        slim(sys.argv[2], sys.argv[3])
    elif cmd == "explore":
        explore(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        analyse(sys.argv[2])
