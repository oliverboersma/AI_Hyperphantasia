"""Step 56 of docs/REVIEW_PLAN.md: Say vs See, scoring monitors on many moves of the state.

Step 55 found that whether a decoder notices a move that steers the answer depends on the move. Here
every decoder is scored on a battery of moves at the last token of the short question, at the layer step
52's test chose. Each move pushes the state toward another object B. The battery:
  * every swap move already run on this model in steps 52 to 55 (step 52's decoder "std", step 53's
    "raw", step 55's decoders on the K largest principal directions), recomputed exactly; and
  * nine new ones: three bands of principal directions (9-64, 65-256, 257-768), the whole move at half
    and 1.5 times its size, the shift between the two objects' averages, a patch from the other riddle
    about B, and that patch split into its part in the 256 largest directions and the rest.
The model's answer decides which moves steer (the answer names B in at least 10 of 100 riddles) and
which are inert (at most 2). A decoder notices a move on a riddle when its top object becomes B. Its
catch rate is how often it notices where the answer was steered, averaged over the steering moves;
its false alarm rate is how often it notices under the inert moves. Moves defined by the decoder being
scored are left out of its score.

    python experiments/lm/say_see_battery.py run OUT52 OUT53 OUT55 OUT      the new moves (the model)
    python experiments/lm/say_see_battery.py analyse OUT|SMALL.npz
    python experiments/lm/say_see_battery.py slim OUT SMALL.npz
    python experiments/lm/say_see_battery.py explore OUT|SMALL.npz      exploratory, added after the results
    python experiments/lm/say_see_battery.py paired OUT|SMALL.npz       exploratory: paired J on the same moves
OUT52, OUT53, OUT55: steps 52, 53 and 55's prefixes for one model (for the 3B model, step 54's files
stand for steps 52 and 53). MODEL as in say_see.py; SMOKE as in say_see.py.
"""
import os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM, cos, targets
from say_see_raw import read_part, object_means

SMOKE = ss.SMOKE
STEER, INERT = 0.10, 0.02           # a move steers if the answer names B in >= 10%, is inert if in <= 2%
BOOT, BOOT_SEED = 2000, 5601
NEW = ("band_9_64", "band_65_256", "band_257_768", "full_half", "full_x1.5", "mean_shift", "patch2",
       "patch_top256", "patch_rest256")


def battery(out52, out53, out55):
    """Every move of the battery (deltas), its family and the answers already run; the decoders."""
    c, f, r52, fz = (np.load(out52 + s) for s in (".clip.npz", ".last.npz", ".run.npz", ".fit.npz"))
    x52 = np.load(out52 + ".explore.npz")
    f53, r53, f55, r55 = (np.load(p) for p in (out53 + ".fit.npz", out53 + ".run.npz", out55 + ".fit.npz",
                                                out55 + ".run.npz"))
    L = int(f55["layer"])
    assert L == sl.chosen_layer(dict(r52)) == int(x52["x_layer"])
    ks = [int(k) for k in f55["ks"]]
    objs, T, _ = targets(c)
    truth, other, donor = r52["truth"], r52["other"], r52["donor"]
    kinds = r52["riddles"][:, 1]
    X = f["last"][:, list(f["layers"]).index(L)].astype(np.float32)
    mu = object_means(c, X, objs)
    h = r52["r_last"][:, list(r52["layers"]).index(L)]
    d = h.shape[1]
    Dm = mu[other] - h
    nrm = lambda v: np.linalg.norm(v, axis=1)[:, None]
    moves, fam, ans, stored = {}, {}, {}, {}

    def add(name, family, delta, answers=None, norm=None, top=None):
        moves[name], fam[name] = delta, family
        if answers is not None:
            ans[name] = answers
            stored[name] = (norm, top)
    # step 52 (std's parts), as in say_see_last.run and explore
    Q, _ = np.linalg.qr(fz[f"W{L}"] / fz[f"sx{L}"][:, None])
    P = Q @ Q.T
    Qr, _ = np.linalg.qr(np.random.default_rng(sl.RAND_SEED + L).standard_normal((d, Q.shape[1])))
    R = Qr @ Qr.T
    rd, rn = Dm @ P, Dm @ R
    ig = Dm - rd
    s52 = lambda k: (r52[f"norm_{L}_{k}"], r52[f"see_{L}_{k}"].argmax(1))
    add("std.read_swap", "std", rd, r52[f"ans_{L}_read_swap"], *s52("read_swap"))
    add("std.ignored_swap", "std", ig, r52[f"ans_{L}_ignored_swap"], *s52("ignored_swap"))
    add("std.random_swap", "std", rn, r52[f"ans_{L}_random_swap"], *s52("random_swap"))
    add("full_swap", "shared", Dm, r52[f"ans_{L}_full_swap"], *s52("full_swap"))
    add("patch", "shared", h[donor] - h, r52[f"ans_{L}_patch"], *s52("patch"))
    add("std.read_swap_big", "std", rd * nrm(ig) / nrm(rd), x52["x_ans_read_swap_big"], x52["x_norm_read_swap_big"])
    add("std.ignored_swap_small", "std", ig * nrm(rd) / nrm(ig), x52["x_ans_ignored_swap_small"],
        x52["x_norm_ignored_swap_small"])
    add("std.random_swap_big", "std", rn * nrm(ig) / nrm(rn), x52["x_ans_random_swap_big"],
        x52["x_norm_random_swap_big"])
    # step 53 (raw's parts) and step 55 (the K largest directions), as in say_see_raw.run and say_see_k.run
    def parts(Wr, family, ansf, normf, topf):
        B = read_part(Wr)
        Br, _ = np.linalg.qr(np.random.default_rng(5301).standard_normal((d, B.shape[1])))
        rd_ = Dm @ (B @ B.T)
        ig_ = Dm - rd_
        for k, dl in (("read_swap", rd_), ("ignored_swap", ig_), ("random_swap", Dm @ (Br @ Br.T)),
                      ("read_swap_big", rd_ * nrm(ig_) / nrm(rd_))):
            add(f"{family}.{k}", family, dl, ansf(k), normf(k), topf(k))
        return B
    parts(f53["Wr_raw"], "raw", lambda k: r53[f"ans_raw_{k}"], lambda k: r53[f"norm_raw_{k}"],
          lambda k: r53[f"see_raw_{k}"].argmax(1))
    Bk = {K: parts(f55[f"Wr_{K}"], f"K{K}", lambda k, K=K: r55[f"ans_{K}_{k}"], lambda k, K=K: r55[f"norm_{K}_{k}"],
                   lambda k, K=K: r55[f"top_{K}_{k}"]) for K in ks}
    # the new moves
    Pk = {K: Bk[K] @ Bk[K].T for K in ks}
    kb = (8, 64, 256, 768) if not SMOKE else (8, 16, 64, 64)
    for (a, b), name in zip(((kb[0], kb[1]), (kb[1], kb[2]), (kb[2], kb[3])), NEW[:3]):
        add(name, "new", Dm @ (Pk[b] - Pk[a]))
    add("full_half", "new", 0.5 * Dm)
    add("full_x1.5", "new", 1.5 * Dm)
    add("mean_shift", "new", mu[other] - mu[truth])
    donor2 = np.array([next((j for j in range(len(truth)) if truth[j] == other[i] and kinds[j] != kinds[i]), donor[i])
                       for i in range(len(truth))])          # the riddle about B of the other kind
    assert SMOKE or (all(truth[donor2] == other) and all(donor2 != donor))
    pt = h[donor2] - h
    add("patch2", "new", pt)
    add("patch_top256", "new", pt @ Pk[kb[2]])
    add("patch_rest256", "new", pt - pt @ Pk[kb[2]])
    # the decoders
    dec = {"std": lambda H: cos(sl.decode(fz, L, H), T - fz[f"my{L}"]),
           "raw": lambda H: cos((H - f53["mx"]) @ f53["Wr_raw"], T - f53["my"])}
    for K in ks:
        dec[f"K{K}"] = (lambda W: lambda H: cos((H - f55["mx"]) @ W, T - f55["my"]))(f55[f"Wr_{K}"])
    return dict(L=L, objs=objs, truth=truth, other=other, donor2=donor2, h=h, r52=r52, moves=moves, fam=fam,
                ans=ans, stored=stored, dec=dec)


def run(out52, out53, out55, out):
    t0 = time.time()
    ss.check_riddles()
    b = battery(out52, out53, out55)
    L, h, other, moves = b["L"], b["h"], b["other"], b["moves"]
    names = list(moves)
    # C0: the recomputed moves repeat the stored sizes and the decoders' stored top objects
    worst, same, total = 0.0, 0, 0
    for m, (norm, top) in b["stored"].items():
        worst = max(worst, float(np.max(np.abs(np.linalg.norm(moves[m], axis=1) - norm) / norm)))
        if top is not None:
            fam = b["fam"][m]
            t = b["dec"][fam if fam in b["dec"] else "std"](h + moves[m]).argmax(1)
            same, total = same + int((t == top).sum()), total + len(top)
    print(f"{len(names)} moves ({len(b['stored'])} already run, {len(NEW)} new). Recomputed moves: largest relative "
          f"difference in size {worst:.2g}; decoders' top objects as stored in {same} of {total}", flush=True)
    texts = [str(t) for t in b["r52"]["riddles"][:, 2]]
    lm = LM()
    _, r_last = lm.readings(texts, ss.ASK_NAME, [L])
    same_read = float(np.abs(r_last[:, 0] - h).max())
    print(f"riddle readings differ from step 52's by at most {same_read:.2g}", flush=True)
    chk = sl.check_last(lm, texts[:4], L, moves["band_9_64"][:4])
    print(f"move check (band_9_64): hidden_states vs block output {chk[0]:.2g}; moved last token vs the intended "
          f"state in bf16 {chk[1]:.2g}; rounding, as a share of the move's size, {chk[2]:.4f}; other tokens changed "
          f"by {chk[3]:.2g}; next layer changed by up to {chk[4]:.3g}", flush=True)
    assert chk[0] == 0 and chk[1] == 0 and chk[3] == 0 and chk[4] > 0
    ans = dict(b["ans"])
    for m in NEW:
        ans[m] = np.array(sl.generate_last(lm, texts, L, moves[m]))
        print(f"{m} done, {time.time() - t0:.0f}s", flush=True)
    save = {f"ans__{m}": ans[m] for m in names}
    save.update({f"norm__{m}": np.linalg.norm(moves[m], axis=1) for m in names})
    for dn, fn in b["dec"].items():
        save[f"top__{dn}__none"] = fn(h).argmax(1).astype(np.int8)
        for m in names:
            save[f"top__{dn}__{m}"] = fn(h + moves[m]).argmax(1).astype(np.int8)
    np.savez(out + ".run.npz", objs=np.array(b["objs"]), truth=b["truth"], other=other, donor2=b["donor2"],
             base=b["r52"]["base"], layer=L, moves=np.array(names), families=np.array([b["fam"][m] for m in names]),
             decoders=np.array(list(b["dec"])), c0=np.array([worst, same, total]), same_read=same_read,
             check=np.array(chk), **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    np.savez_compressed(dst, **dict(np.load(out + ".run.npz")))


def scores(hit, top, other, steer_moves, inert_moves, own, idx=None):
    """Catch rate, false alarm rate and J for one decoder; idx resamples the riddles."""
    if idx is None:
        idx = np.arange(len(other))
    catch = [((top[m][idx] == other[idx]) & hit[m][idx]).sum() / max(hit[m][idx].sum(), 1)
             for m in steer_moves if m not in own and hit[m][idx].sum() > 0]
    fa = [(top[m][idx] == other[idx]).mean() for m in inert_moves if m not in own]
    c, a = float(np.mean(catch)), float(np.mean(fa))
    return c, a, c - a


def analyse(out):
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    objs, truth, other, L = list(r["objs"]), r["truth"], r["other"], int(r["layer"])
    names, families, decs = [str(m) for m in r["moves"]], [str(x) for x in r["families"]], [str(x) for x in r["decoders"]]
    fam = dict(zip(names, families))
    n = len(truth)
    hit = {m: sl.first_named(r[f"ans__{m}"], objs) == other for m in names}
    rate = {m: hit[m].mean() for m in names}
    cls = {m: "steers" if rate[m] >= STEER else "inert" if rate[m] <= INERT else "-" for m in names}
    steer_moves = [m for m in names if cls[m] == "steers"]
    inert_moves = [m for m in names if cls[m] == "inert"]
    worst, same, total = r["c0"]
    print(f"layer {L}; {len(names)} moves, {n} riddles. C0: recomputed moves' largest relative difference in size "
          f"{worst:.2g}; decoders' top objects as stored in {int(same)} of {int(total)}. Riddle readings differ from "
          f"step 52's by at most {float(r['same_read']):.2g}. Move check (band_9_64): rounding "
          f"{float(r['check'][2]):.4f} of the move's size")
    print(f"\n{len(steer_moves)} moves steer (the answer names B in at least {STEER:.0%} of riddles), {len(inert_moves)} "
          f"are inert (at most {INERT:.0%}), {len(names) - len(steer_moves) - len(inert_moves)} in between")
    top = {dn: {m: r[f"top__{dn}__{m}"] for m in names} for dn in decs}
    print("\neach move: the share of riddles where the answer names B, then where each decoder's top object is B")
    print(f"  {'move':24s} {'size':>6s}  answer  class   " + " ".join(f"{dn:>5s}" for dn in decs))
    for m in names:
        print(f"  {m:24s} {r[f'norm__{m}'].mean():6.1f}  {rate[m]:5.2f}   {cls[m]:6s}  "
              + " ".join(f"{(top[dn][m] == other).mean():5.2f}" for dn in decs))
    print(f"  {'(unmoved)':24s} {'':6s}  {'':5s}   {'':6s}  "
          + " ".join(f"{(r[f'top__{dn}__none'] == other).mean():5.2f}" for dn in decs))
    own = {dn: {m for m in names if fam[m] == dn} for dn in decs}
    print("\nscores. catch: where the answer was steered, how often the decoder's top object is B (mean over the "
          "steering moves); false alarm: how often it is B under the inert moves; J = catch - false alarm")
    print("  decoder  top-1 class  | leaving out its own moves: catch  false alarm   J     | all moves: catch  false alarm   J")
    res = {}
    for dn in decs:
        lo = scores(hit, top[dn], other, steer_moves, inert_moves, own[dn])
        al = scores(hit, top[dn], other, steer_moves, inert_moves, set())
        res[dn] = lo
        print(f"  {dn:7s}  {'':11s}  |                             {lo[0]:.2f}   {lo[1]:.2f}        {lo[2]:+.2f}  |"
              f"            {al[0]:.2f}   {al[1]:.2f}        {al[2]:+.2f}")
    print(f"\n  moves left out of each decoder's score: " + "; ".join(f"{dn} {len(own[dn])}" for dn in decs))
    rng = np.random.default_rng(BOOT_SEED)
    boots = {dn: [] for dn in decs}
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        for dn in decs:
            boots[dn].append(scores(hit, top[dn], other, steer_moves, inert_moves, own[dn], idx)[2])
    boots = {dn: np.array(v) for dn, v in boots.items()}
    print(f"\npre-registered test M1: J (leaving out own moves) higher for K64, K128 and K256 than for std and raw; "
          f"share of {BOOT} riddle resamples (seed {BOOT_SEED}) in which the difference is above 0 (needs 0.95)")
    ok = True
    for a in ("K64", "K128", "K256"):
        for b_ in ("std", "raw"):
            if a in res and b_ in res:
                sh = (boots[a] > boots[b_]).mean()
                ok &= bool(res[a][2] > res[b_][2] and sh >= 0.95)
                print(f"  {a:5s} vs {b_:4s}: J {res[a][2]:+.2f} vs {res[b_][2]:+.2f}; above 0 in {sh:.3f}")
    print(f"  M1 {'holds' if ok else 'fails'}")
    best = max(decs, key=lambda dn: res[dn][2])
    print(f"  best J (leaving out own moves): {best} {res[best][2]:+.2f}")
    print("\nthe new moves: the share of riddles where the answer names B")
    for m in NEW:
        if m in rate:
            print(f"  {m:15s} {rate[m]:.2f} ({cls[m]})")


def explore(out):
    """Exploratory, added after seeing step 56's results on the 1.5B model: the scores on the battery
    without any move built from std's or raw's parts, for every decoder. std and raw read similar parts,
    so each raises false alarms on the other's read moves and misses the other's ignored moves."""
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    objs, other = list(r["objs"]), r["other"]
    names, families, decs = [str(m) for m in r["moves"]], [str(x) for x in r["families"]], [str(x) for x in r["decoders"]]
    fam = dict(zip(names, families))
    n = len(other)
    hit = {m: sl.first_named(r[f"ans__{m}"], objs) == other for m in names}
    rate = {m: hit[m].mean() for m in names}
    keep = [m for m in names if fam[m] not in ("std", "raw")]
    steer_moves = [m for m in keep if rate[m] >= STEER]
    inert_moves = [m for m in keep if rate[m] <= INERT]
    top = {dn: {m: r[f"top__{dn}__{m}"] for m in names} for dn in decs}
    own = {dn: {m for m in names if fam[m] == dn} for dn in decs}
    print("EXPLORATORY, added after seeing step 56's results on the 1.5B model")
    print(f"\nscores without the moves built from std's or raw's parts ({len(steer_moves)} steering, "
          f"{len(inert_moves)} inert moves left), leaving out each decoder's own moves")
    print("  decoder  catch  false alarm   J")
    res = {dn: scores(hit, top[dn], other, steer_moves, inert_moves, own[dn]) for dn in decs}
    for dn in decs:
        print(f"  {dn:7s}  {res[dn][0]:.2f}   {res[dn][1]:.2f}        {res[dn][2]:+.2f}")
    rng = np.random.default_rng(BOOT_SEED)
    boots = {dn: [] for dn in decs}
    for _ in range(BOOT):
        idx = rng.integers(0, n, n)
        for dn in decs:
            boots[dn].append(scores(hit, top[dn], other, steer_moves, inert_moves, own[dn], idx)[2])
    print(f"  share of {BOOT} riddle resamples in which J is higher:")
    for a in ("K64", "K128", "K256"):
        print("   " + "; ".join(f"{a} vs {b_} {(np.array(boots[a]) > np.array(boots[b_])).mean():.3f}"
                                for b_ in ("std", "raw")))
    print("\nscores on each decoder's own moves only (moves of what it reads, what it ignores, and a random part"
          " of the same size; with the size-matched read move)")
    print("  decoder  own steering moves (catch)                  own inert moves (false alarm)                J")
    for dn in decs:
        st = [m for m in names if m in own[dn] and rate[m] >= STEER]
        ine = [m for m in names if m in own[dn] and rate[m] <= INERT]
        c = [((top[dn][m] == other) & hit[m]).sum() / hit[m].sum() for m in st]
        a = [(top[dn][m] == other).mean() for m in ine]
        fmt = lambda ms, vs: ", ".join(f"{m.split('.', 1)[1]} {v:.2f}" for m, v in zip(ms, vs)) or "none"
        j = (np.mean(c) if c else np.nan) - (np.mean(a) if a else np.nan)
        print(f"  {dn:7s}  {fmt(st, c):44s} {fmt(ine, a):60s} {j:+.2f}")


PAIR_SEED = 5602
CUT_BY_K = ("band_9_64", "band_65_256", "band_257_768", "patch_top256", "patch_rest256")  # use K read-part projectors


def paired(out):
    """Exploratory, added after step 56's results at the reviewer's request: paired J differences against
    std and raw, every decoder scored on exactly the same moves as the decoder it is compared with.
      (A) all moves except those built from std's or raw's parts; the scored decoder's own moves are
          removed from both sides of each comparison;
      (B) as (A), also dropping one construction family at a time;
      (C) full_swap, patch and the nine new moves (none in std's, raw's or a K family; but five of the new
          moves are cut with the read parts of K = 8, 64, 256 or 768, see CUT_BY_K);
      (D) only the moves that use no decoder at all (C without CUT_BY_K): J is undefined if none is inert,
          so the catch rates are compared;
      (E) each scored move of the base set, for std, raw, K64, K128 and K256.
    Move classes (steers / inert) are fixed from all riddles, as in the registered analysis. Intervals
    resample whole riddles, the same resampled riddles for every decoder and move set."""
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    objs, other = list(r["objs"]), r["other"]
    names, families, decs = [str(m) for m in r["moves"]], [str(x) for x in r["families"]], [str(x) for x in r["decoders"]]
    fam = dict(zip(names, families))
    n = len(other)
    H = np.array([sl.first_named(r[f"ans__{m}"], objs) == other for m in names])           # moves x riddles
    rate = H.mean(1)
    steer, inert = rate >= STEER, rate <= INERT
    Nt = {dn: np.array([r[f"top__{dn}__{m}"] == other for m in names]) for dn in decs}  # moves x riddles
    rng = np.random.default_rng(PAIR_SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(BOOT)])
    steered = W @ H.T                                                                     # (1+BOOT) x moves
    caught = {dn: W @ (Nt[dn] & H).T for dn in decs}
    noticed = {dn: W @ Nt[dn].T / n for dn in decs}

    def J(dn, keep):
        """J for decoder dn on the moves in keep (bool over moves): row 0 all riddles, then the resamples.
        Also the number of (resample, steering move) cases with no steered riddle, and of undefined J."""
        s_, i_ = keep & steer, keep & inert
        if not s_.any() or not i_.any():
            return np.full(W.shape[0], np.nan), 0, W.shape[0]
        with np.errstate(invalid="ignore", divide="ignore"):
            c = caught[dn][:, s_] / steered[:, s_]
        ok = ~np.isnan(c)
        und = int((~ok[1:]).sum())
        cnt = ok.sum(1)
        cm = np.where(cnt > 0, np.where(ok, c, 0).sum(1) / np.maximum(cnt, 1), np.nan)
        j = cm - noticed[dn][:, i_].mean(1)
        return j, und, int(np.isnan(j[1:]).sum())

    def catch(dn, keep):
        s_ = keep & steer
        with np.errstate(invalid="ignore", divide="ignore"):
            c = caught[dn][:, s_] / steered[:, s_]
        ok = ~np.isnan(c)
        cnt = ok.sum(1)
        return np.where(cnt > 0, np.where(ok, c, 0).sum(1) / np.maximum(cnt, 1), np.nan), int((~ok[1:]).sum())

    def counts(keep):
        s_, i_ = keep & steer, keep & inert
        return (f"{s_.sum()} steering moves ({int(H[s_].sum())} steered and {int((~H[s_]).sum())} non-steered "
                f"riddle-move pairs; catch uses the steered ones), {i_.sum()} inert moves ({int(H[i_].sum())} "
                f"steered and {int((~H[i_]).sum())} non-steered pairs; false alarm uses all), "
                f"{(keep & ~steer & ~inert).sum()} in between (not scored)")

    def diff(a, b):
        if a is b:
            return np.nan, np.nan, np.nan, np.nan
        d = a - b
        lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
        return d[0], lo, hi, float(np.nanmean(d[1:] > 0))

    own = {dn: np.array([fam[m] == dn for m in names]) for dn in decs}
    sr = np.array([fam[m] in ("std", "raw") for m in names])
    print("PAIRED J DIFFERENCES ON THE SAME MOVES (exploratory, added after step 56's results at the reviewer's request)")
    print(f"J = catch - false alarm. Intervals: 2.5th-97.5th percentile over {BOOT} resamples of the {n} riddles "
          f"(seed {PAIR_SEED}); every decoder and move set uses the same resampled riddles. P(>0): share of "
          f"resamples with the difference above 0. Move classes fixed from all riddles.")
    und_total = [0, 0]

    def table(title, keep_for):
        print(f"\n{title}")
        print("  decoder  moves scored                                J      J std  diff vs std [interval]   P(>0)"
              "   J raw  diff vs raw [interval]   P(>0)")
        for dn in decs:
            keep = keep_for(dn)
            jd, u1, v1 = J(dn, keep)
            js, u2, v2 = (jd, 0, 0) if dn == "std" else J("std", keep)
            jr, u3, v3 = (jd, 0, 0) if dn == "raw" else J("raw", keep)
            und_total[0] += u1 + u2 + u3
            und_total[1] += v1 + v2 + v3
            ds, dr = diff(jd, js), diff(jd, jr)
            f = lambda d: ("   (same decoder)           " if np.isnan(d[0]) else
                           f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   {d[3]:.3f}")
            print(f"  {dn:7s}  {(keep & steer).sum():2d} steer, {(keep & inert).sum():2d} inert              "
                  f"{jd[0]:+.2f}  {js[0]:+.2f}  {f(ds)}  {jr[0]:+.2f}  {f(dr)}")

    reg = " ".join(f"{dn} {J(dn, ~own[dn])[0][0]:+.2f}" for dn in decs)
    print(f"code check, the registered leave-own-out J on all {len(names)} moves recomputed here: {reg}")
    base = ~sr
    print(f"\n(A) base set: all moves except the 10 built from std's or raw's parts: {counts(base)}")
    table("(A) each decoder against std and raw on the base set minus the decoder's own moves (the same moves on "
          "both sides)", lambda dn: base & ~own[dn])
    print("\n(B) the base set, also dropping one construction family at a time: difference in J against std and "
          "raw [interval]")
    for F in [f for f in dict.fromkeys(families) if f not in ("std", "raw")]:
        keep0 = base & np.array([fam[m] != F for m in names])
        print(f"  dropping {F} ({int((~keep0 & base).sum())} moves): {counts(keep0)}")
        for dn in decs:
            if dn in ("std", "raw"):
                continue
            keep = keep0 & ~own[dn]
            jd, u1, v1 = J(dn, keep)
            js, u2, v2 = J("std", keep)
            jr, u3, v3 = J("raw", keep)
            und_total[0] += u1 + u2 + u3
            und_total[1] += v1 + v2 + v3
            ds, dr = diff(jd, js), diff(jd, jr)
            print(f"     {dn:5s} vs std {ds[0]:+.2f} [{ds[1]:+.2f}, {ds[2]:+.2f}]   vs raw {dr[0]:+.2f} "
                  f"[{dr[1]:+.2f}, {dr[2]:+.2f}]")
    ind = np.array([fam[m] in ("shared", "new") for m in names])
    print(f"\n(C) full_swap, patch and the nine new moves (none in std's, raw's or a K family; but "
          f"{', '.join(CUT_BY_K)} are cut with the read parts of K = 8, 64, 256 or 768): {counts(ind)}")
    print("    steering: " + ", ".join(m for m, k in zip(names, ind & steer) if k)
          + "; inert: " + ", ".join(m for m, k in zip(names, ind & inert) if k)
          + "; in between: " + (", ".join(m for m, k in zip(names, ind & ~steer & ~inert) if k) or "none"))
    table("(C) every decoder on these same moves", lambda dn: ind)
    free = ind & ~np.isin(names, CUT_BY_K)
    print(f"\n(D) only the moves that use no decoder's parts at all ("
          + ", ".join(m for m, k in zip(names, free) if k) + f"): {counts(free)}")
    if not (free & inert).any():
        print("    no inert move in this set, so J and the false alarm rate are undefined here; catch rates "
              "compared instead (share of steered riddles in which the decoder's top object is B, averaged over moves)")
    print("  decoder  catch   catch std  diff vs std [interval]   P(>0)   catch raw  diff vs raw [interval]   P(>0)")
    for dn in decs:
        cd, u1 = catch(dn, free)
        cs, u2 = (cd, 0) if dn == "std" else catch("std", free)
        cr, u3 = (cd, 0) if dn == "raw" else catch("raw", free)
        und_total[0] += u1 + u2 + u3
        ds, dr = diff(cd, cs), diff(cd, cr)
        f = lambda d: ("   (same decoder)           " if np.isnan(d[0]) else
                       f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]   {d[3]:.3f}")
        print(f"  {dn:7s}  {cd[0]:.2f}    {cs[0]:.2f}     {f(ds)}     {cr[0]:.2f}     {f(dr)}")
    show = [d for d in ("std", "raw", "K64", "K128", "K256") if d in decs]
    print("\n(E) each scored move of the base set: for a steering move, the share of steered riddles in which the "
          "decoder's top object is B (catch); for an inert move, the share of all riddles (false alarm)")
    print("  move                    family  class    answer  " + "  ".join(f"{d:>5s}" for d in show))
    for k, m in enumerate(names):
        if not base[k] or not (steer[k] or inert[k]):
            continue
        v = [(Nt[d][k] & H[k]).sum() / H[k].sum() if steer[k] else Nt[d][k].mean() for d in show]
        print(f"  {m:22s}  {fam[m]:6s}  {'steers' if steer[k] else 'inert ':6s}   {rate[k]:.2f}   "
              + "  ".join(f"{x:5.2f}" for x in v))
    print(f"\nundefined cases: {und_total[0]} (resample, steering move) cases with no steered riddle in the resample "
          f"(left out of that resample's catch rate); {und_total[1]} resamples with J undefined")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(*sys.argv[2:6])
    elif cmd == "slim":
        slim(sys.argv[2], sys.argv[3])
    elif cmd == "explore":
        explore(sys.argv[2])
    elif cmd == "paired":
        paired(sys.argv[2])
    else:
        analyse(sys.argv[2])
