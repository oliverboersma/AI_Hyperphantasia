"""Step 57 of docs/REVIEW_PLAN.md: Say vs See, a frozen test on independently built moves and a fresh wording.

The decoders std (step 52), raw (step 53) and K = 64, 128, 256 (step 55) are used exactly as fitted. The
riddles and the question are new (say_see_riddles57.py). The 20 primary moves are built from riddle states
and object averages only, never from a decoder or the states' principal directions; each decoder's own
read and ignored moves are a secondary, descriptive check. Scoring as in step 56; the primary test is J of
each K minus J of std and of raw on the same moves, over paired resamples of whole riddles.

    python experiments/lm/say_see_frozen.py run OUT52 OUT53 OUT55 SMALL56 OUT   the model
    python experiments/lm/say_see_frozen.py slim OUT SMALL.npz
    python experiments/lm/say_see_frozen.py analyse OUT|SMALL.npz              the pre-registered scoring
    python experiments/lm/say_see_frozen.py decide SMALL_1.5B.npz SMALL_3B.npz  the decision rule, both models
    python experiments/lm/say_see_frozen.py explore OUT|SMALL.npz              exploratory, added after the results
OUT52, OUT53, OUT55: steps 52, 53 and 55's prefixes for one model (for the 3B model, step 54's files stand
for steps 52 and 53). SMALL56: step 56's small file for that model (for check C0). MODEL as in say_see.py;
SMOKE=1 runs 16 riddles about 4 objects, with 4 captions per object.
"""
import os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM, cos, targets, names_in
from say_see_raw import read_part
from say_see_riddles57 import ASK57, RIDDLES57, KINDS, check as check_riddles

SMOKE = ss.SMOKE
STEER, INERT = 0.10, 0.02
BOOT, BOOT_SEED = 2000, 5701
OTHER_SEED, CAP_SEED, SUB_SEED, RAND_SEED = 5711, 5713, 5714, 5715
N_CAP = 4 if SMOKE else 40
SUBS = (64, 256, 1024)
CANDS = ("std", "raw", "K64", "K128", "K256")
PRIMARY = ("whole_0.25", "whole_0.5", "whole_0.75", "whole_1", "whole_1.5", "shift_0.5", "shift_1", "shift_2",
           "patch_b1", "patch_b2", "mix_b1", "mix_b2", "rand64_part", "rand64_rest", "rand256_part",
           "rand256_rest", "rand1024_part", "rand1024_rest", "patch_a", "random_move")
SECONDARY = tuple(f"{d}.{k}" for d in CANDS for k in ("read", "ignored"))
SMOKE_OBJS = ("dog", "cat", "pizza", "bus")


# ---------------------------------------------------------------- the model, with the new question
def generate(lm, texts, layer=None, deltas=None, batch=16):
    """Greedy short answers to the new question, optionally with a vector added to the last prompt
    token's state after `layer` while the prompt is read (as say_see_last.generate_last)."""
    torch, out = lm.torch, []
    for i in range(0, len(texts), batch):
        enc, _ = lm.encode(lm.prompts(texts[i:i + batch], ASK57))
        h = lm.hook(layer, sl.last_mask(enc), deltas[i:i + batch]) if deltas is not None else None
        try:
            with torch.no_grad():
                g = lm.model.generate(**enc, max_new_tokens=sl.MAX_NEW, do_sample=False,
                                      pad_token_id=lm.tok.pad_token_id)
        finally:
            if h:
                h.remove()
        out += [s.strip() for s in lm.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def check(lm, texts, layer, deltas):
    """say_see_last.check_last with the new question."""
    keep = sl.ASK_NAME
    sl.ASK_NAME = ASK57
    try:
        return sl.check_last(lm, texts, layer, deltas)
    finally:
        sl.ASK_NAME = keep


# ---------------------------------------------------------------- the frozen decoders
def decoders(out52, out53, out55):
    c, fz = np.load(out52 + ".clip.npz"), np.load(out52 + ".fit.npz")
    f53, f55 = np.load(out53 + ".fit.npz"), np.load(out55 + ".fit.npz")
    L = int(f55["layer"])
    objs, T, _ = targets(c)
    dec = {"std": lambda H: cos(sl.decode(fz, L, H), T - fz[f"my{L}"]),
           "raw": lambda H: cos((H - f53["mx"]) @ f53["Wr_raw"], T - f53["my"])}
    Q, _ = np.linalg.qr(fz[f"W{L}"] / fz[f"sx{L}"][:, None])
    basis = {"std": Q, "raw": read_part(f53["Wr_raw"])}
    for K in (64, 128, 256):
        dec[f"K{K}"] = (lambda W: lambda H: cos((H - f55["mx"]) @ W, T - f55["my"]))(f55[f"Wr_{K}"])
        basis[f"K{K}"] = read_part(f55[f"Wr_{K}"])
    return c, L, objs, dec, basis


def run(out52, out53, out55, small56, out):
    t0 = time.time()
    n_shared = check_riddles()                                       # C2
    c, L, objs, dec, basis = decoders(out52, out53, out55)
    # C0: the frozen decoders repeat step 56's unmoved top objects on step 52's riddle states
    r52, s56 = np.load(out52 + ".run.npz"), np.load(small56)
    h_old = r52["r_last"][:, list(r52["layers"]).index(L)]
    c0 = {d: int((dec[d](h_old).argmax(1) == s56[f"top__{d}__none"]).sum()) for d in CANDS}
    print(f"layer {L}. C0: unmoved top objects on step 52's riddles as stored in step 56: "
          + ", ".join(f"{d} {v}/{len(h_old)}" for d, v in c0.items()), flush=True)
    rid = [r for r in RIDDLES57 if not SMOKE or r[0] in SMOKE_OBJS]
    texts = [r[2] for r in rid]
    truth = np.array([objs.index(r[0]) for r in rid])
    kind = np.array([KINDS.index(r[1]) for r in rid])
    have = sorted(set(truth.tolist()))
    rng = np.random.default_rng(OTHER_SEED)
    other = np.array([rng.choice([j for j in have if j != t]) for t in truth])
    at = {(truth[i], kind[i]): i for i in range(len(rid))}
    d1 = np.array([at[(other[i], kind[i])] for i in range(len(rid))])
    d2 = np.array([at[(other[i], (kind[i] + 1) % 4)] for i in range(len(rid))])
    da = np.array([at[(truth[i], (kind[i] + 1) % 4)] for i in range(len(rid))])
    # the object averages, read with the new question from N_CAP fitting captions per object
    nf = int(c["split"][0])
    caps, cp = [str(s) for s in c["captions"]], c["cap_photo"]
    named = [set(names_in(s)) if cp[i] < nf else set() for i, s in enumerate(caps)]
    rng = np.random.default_rng(CAP_SEED)
    pick = {o: np.sort(rng.choice([i for i in range(len(caps)) if o in named[i]], N_CAP, replace=False))
            for o in objs}
    rows = sorted(set(np.concatenate(list(pick.values())).tolist()))
    lm = LM()
    print(f"{len(rid)} riddles, {len(rows)} captions to read; {time.time() - t0:.0f}s", flush=True)
    _, cl = lm.readings([caps[i] for i in rows], ASK57, [L])
    pos = {i: k for k, i in enumerate(rows)}
    mu = np.array([cl[[pos[i] for i in pick[o]], 0].mean(0) for o in objs])
    _, rl = lm.readings(texts, ASK57, [L])
    h = rl[:, 0]
    base = np.array(generate(lm, texts))
    print(f"readings and unmoved answers, {time.time() - t0:.0f}s", flush=True)
    d = h.shape[1]
    Dm = mu[other] - h
    sh = mu[other] - mu[truth]
    moves = {f"whole_{s:g}": s * Dm for s in (0.25, 0.5, 0.75, 1, 1.5)}
    moves.update({f"shift_{s:g}": s * sh for s in (0.5, 1, 2)})
    moves.update({"patch_b1": h[d1] - h, "patch_b2": h[d2] - h, "mix_b1": 0.5 * (h[d1] - h), "mix_b2": 0.5 * (h[d2] - h)})
    rng = np.random.default_rng(SUB_SEED)
    for k in SUBS:
        Q, _ = np.linalg.qr(rng.standard_normal((d, k)))
        part = Dm @ Q @ Q.T
        moves[f"rand{k}_part"], moves[f"rand{k}_rest"] = part, Dm - part
    g = np.random.default_rng(RAND_SEED).standard_normal(h.shape)
    moves["patch_a"] = h[da] - h
    moves["random_move"] = g / np.linalg.norm(g, axis=1, keepdims=True) * np.linalg.norm(Dm, axis=1, keepdims=True)
    assert tuple(moves) == PRIMARY, tuple(moves)
    for dn in CANDS:
        B = basis[dn]
        rd = Dm @ B @ B.T
        moves[f"{dn}.read"], moves[f"{dn}.ignored"] = rd, Dm - rd
    chk = check(lm, texts[:4], L, moves["whole_1"][:4])             # C1
    print(f"C1 move check (whole_1): hidden_states vs block output {chk[0]:.2g}; moved last token vs the intended "
          f"state in bf16 {chk[1]:.2g}; rounding, as a share of the move's size, {chk[2]:.4f}; other tokens changed "
          f"by {chk[3]:.2g}; next layer changed by up to {chk[4]:.3g}", flush=True)
    assert chk[0] == 0 and chk[1] == 0 and chk[3] == 0 and chk[4] > 0
    part_f = out + ".part.npz"
    ans = dict(np.load(part_f)) if os.path.exists(part_f) else {}
    for m, dl in moves.items():
        if f"ans__{m}" in ans:
            continue
        ans[f"ans__{m}"] = np.array(generate(lm, texts, L, dl))
        np.savez(part_f, **ans)
        print(f"{m} done, {time.time() - t0:.0f}s", flush=True)
    save = dict(ans)
    save.update({f"norm__{m}": np.linalg.norm(dl, axis=1) for m, dl in moves.items()})
    for dn in CANDS:
        save[f"top__{dn}__none"] = dec[dn](h).argmax(1).astype(np.int8)
        for m, dl in moves.items():
            save[f"top__{dn}__{m}"] = dec[dn](h + dl).argmax(1).astype(np.int8)
    np.savez(out + ".run.npz", objs=np.array(objs), truth=truth, other=other, kind=kind, d1=d1, d2=d2, da=da,
             riddles=np.array(texts), base=base, layer=L, moves=np.array(list(moves)), primary=np.array(PRIMARY),
             secondary=np.array(SECONDARY), decoders=np.array(CANDS), c0=np.array([c0[x] for x in CANDS]),
             n_old=len(h_old), check=np.array(chk), n_shared=n_shared, n_caps=len(rows), h=h, mu=mu, **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    r = dict(np.load(out + ".run.npz"))
    np.savez_compressed(dst, **{k: v for k, v in r.items() if k not in ("h", "mu")})


# ---------------------------------------------------------------- the pre-registered scoring
def load(out):
    return dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))


def primary_scores(r):
    """Move classes, and J for every decoder on the primary moves: row 0 all riddles, then BOOT resamples
    of whole riddles (the same for every decoder). Also the count of undefined (resample, move) cases."""
    objs, other = list(r["objs"]), r["other"]
    names = [str(m) for m in r["primary"]]
    n = len(other)
    H = np.array([sl.first_named(r[f"ans__{m}"], objs) == other for m in names])
    rate = H.mean(1)
    steer, inert = rate >= STEER, rate <= INERT
    rng = np.random.default_rng(BOOT_SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(BOOT)])
    steered = W @ H[steer].T
    out, und = {}, 0
    for dn in [str(x) for x in r["decoders"]]:
        Nt = np.array([r[f"top__{dn}__{m}"] == other for m in names])
        with np.errstate(invalid="ignore", divide="ignore"):
            cr = (W @ (Nt[steer] & H[steer]).T) / steered
        ok = ~np.isnan(cr)
        und += int((~ok[1:]).sum())
        catch = np.where(ok, cr, 0).sum(1) / np.maximum(ok.sum(1), 1)
        catch[ok.sum(1) == 0] = np.nan
        fa = (W @ Nt[inert].T / n).mean(1)
        out[dn] = (catch, fa, catch - fa)
    return names, H, rate, steer, inert, out, und


def analyse(out):
    r = load(out)
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    decs = [str(x) for x in r["decoders"]]
    n = len(truth)
    print(f"STEP 57: FROZEN DECODERS, MOVES BUILT WITHOUT ANY DECODER, NEW QUESTION AND RIDDLES")
    print(f"layer {int(r['layer'])}; {n} riddles; object averages from {int(r['n_caps'])} captions read with the new "
          f"question")
    print(f"C0: frozen decoders' unmoved top objects on step 52's riddles as stored in step 56: "
          + ", ".join(f"{d} {int(v)}/{int(r['n_old'])}" for d, v in zip(decs, r["c0"]))
          + f" (needs {int(r['n_old'])} each)")
    ch = r["check"]
    print(f"C1: move check (whole_1): block output vs hidden_states {ch[0]:.2g}; moved last token vs intended in bf16 "
          f"{ch[1]:.2g}; rounding {ch[2]:.4f} of the move's size; other tokens changed by {ch[3]:.2g}; next layer "
          f"changed by up to {ch[4]:.3g}")
    print(f"C2: riddle checks passed at the start; riddles sharing a 6-word run with step 51's: {int(r['n_shared'])}")
    nb = sl.first_named(r["base"], objs)
    print(f"\nunmoved answers: name the right object A in {(nb == truth).mean():.2f}, B in {(nb == other).mean():.2f}, "
          f"another candidate in {((nb >= 0) & (nb != truth) & (nb != other)).mean():.2f}, none in {(nb < 0).mean():.2f}")
    print("unmoved top object of each decoder: right (A) in " + ", ".join(
        f"{d} {(r[f'top__{d}__none'] == truth).mean():.2f}" for d in decs) + "; B in " + ", ".join(
        f"{d} {(r[f'top__{d}__none'] == other).mean():.2f}" for d in decs))
    names, H, rate, steer, inert, sc, und = primary_scores(r)
    print("\neach move: mean size; share of riddles where the answer names B; class; then each decoder's notice "
          "(steering move: share of steered riddles where its top object is B; otherwise: share of all riddles)")
    print("  move              size  answer  class    " + "  ".join(f"{d:>5s}" for d in decs))
    allm = [str(m) for m in r["moves"]]
    for m in allm:
        hit = sl.first_named(r[f"ans__{m}"], objs) == other
        cls = "steers" if hit.mean() >= STEER else "inert" if hit.mean() <= INERT else "-"
        v = [((r[f"top__{d}__{m}"] == other) & hit).sum() / hit.sum() if cls == "steers" else
             (r[f"top__{d}__{m}"] == other).mean() for d in decs]
        print(f"  {m:16s} {r[f'norm__{m}'].mean():5.1f}   {hit.mean():.2f}   {cls:7s}  " + "  ".join(f"{x:5.2f}" for x in v))
        if m == names[-1]:
            print("  -- secondary (each decoder's own moves; descriptive only) --")
    ns, ni = int(steer.sum()), int(inert.sum())
    print(f"\nprimary moves: {ns} steer ({int(H[steer].sum())} steered and {int((~H[steer]).sum())} unsteered "
          f"riddle-move pairs), {ni} inert, {len(names) - ns - ni} in between (not scored)")
    print("  steering: " + ", ".join(m for m, k in zip(names, steer) if k))
    print("  inert: " + ", ".join(m for m, k in zip(names, inert) if k))
    valid = ns >= 5 and ni >= 5
    print(f"  at least 5 steering and 5 inert moves: {'yes' if valid else 'NO: the test is inconclusive on this model'}")
    print("\nscores on the primary moves (the same moves for every decoder)")
    print("  decoder  catch  false alarm      J")
    for d in decs:
        c, a, j = (x[0] for x in sc[d])
        print(f"  {d:7s}   {c:.2f}     {a:.2f}       {j:+.2f}")
    print(f"\nPRIMARY TEST: J of each K minus J of std and of raw; 2.5th-97.5th percentile over {BOOT} resamples of the "
          f"{n} riddles (seed {BOOT_SEED}), the same resamples for every decoder; a K beats a reference if the interval "
          f"lies above 0. P(>0): share of resamples with the difference above 0")
    beats = {}
    for K in [d for d in decs if d.startswith("K")]:
        row = []
        for ref in ("std", "raw"):
            dlt = sc[K][2] - sc[ref][2]
            lo, hi = np.nanpercentile(dlt[1:], [2.5, 97.5])
            b = bool(lo > 0)
            beats[(K, ref)] = b
            row.append(f"vs {ref} {dlt[0]:+.3f} [{lo:+.3f}, {hi:+.3f}] P(>0) {np.nanmean(dlt[1:] > 0):.3f} "
                       f"{'beats' if b else 'does not beat'}")
        print(f"  {K:5s} " + ";   ".join(row))
    win = [K for K in decs if K.startswith("K") and beats[(K, "std")] and beats[(K, "raw")]]
    print(f"  on this model, K beating both std and raw: {', '.join(win) if win else 'none'}"
          + ("" if valid else " (but the test is inconclusive on this model)"))
    print(f"  undefined cases: {und} (resample, steering move, decoder) cases with no steered riddle in the resample")


def decide(a, b):
    """The decision rule over both models."""
    print("DECISION RULE (pre-registered): the smallest K that beats both std and raw on both models")
    ok = None
    for f in (a, b):
        r = load(f)
        names, H, rate, steer, inert, sc, _ = primary_scores(r)
        valid = steer.sum() >= 5 and inert.sum() >= 5
        win = set()
        for K in (d for d in sc if d.startswith("K")):
            lo = [np.nanpercentile((sc[K][2] - sc[ref][2])[1:], 2.5) for ref in ("std", "raw")]
            if min(lo) > 0:
                win.add(K)
        print(f"  {f}: {int(steer.sum())} steering, {int(inert.sum())} inert; valid {valid}; K beating both: "
              f"{', '.join(sorted(win, key=lambda k: int(k[1:]))) or 'none'}")
        if not valid:
            print("  inconclusive on this model: no K is chosen")
            return
        ok = win if ok is None else ok & win
    print(f"  chosen K: {min(ok, key=lambda k: int(k[1:])) if ok else 'none: no general advantage on moves nobody built against them'}")


def explore(out):
    """Exploratory, added after both models' results: (1) the J difference split into its catch and false
    alarm parts; (2) the J difference with each primary move dropped in turn (classes kept, same resamples)."""
    r = load(out)
    names, H, rate, steer, inert, sc, _ = primary_scores(r)
    objs, other = list(r["objs"]), r["other"]
    n = len(other)
    print("EXPLORATORY (added after both models' results)")
    print("(1) the difference split into catch and false alarm [2.5th-97.5th percentile, same resamples]")
    iv = lambda d: f"{d[0]:+.3f} [{np.nanpercentile(d[1:], 2.5):+.3f}, {np.nanpercentile(d[1:], 97.5):+.3f}]"
    for K in ("K64", "K128", "K256"):
        for ref in ("std", "raw"):
            print(f"  {K:5s} vs {ref}: catch {iv(sc[K][0] - sc[ref][0])}; false alarm {iv(sc[K][1] - sc[ref][1])}")
    print("(2) J difference with one primary move dropped at a time: smallest and largest difference, and the lowest "
          "lower end of the interval over the drops (the move giving it)")
    rng = np.random.default_rng(BOOT_SEED)
    W = np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(BOOT)])
    Nt = {d: np.array([r[f"top__{d}__{m}"] == other for m in names]) for d in sc}

    def J(d, keep):
        s_, i_ = keep & steer, keep & inert
        with np.errstate(invalid="ignore", divide="ignore"):
            c = (W @ (Nt[d][s_] & H[s_]).T) / (W @ H[s_].T)
        ok = ~np.isnan(c)
        return np.where(ok, c, 0).sum(1) / np.maximum(ok.sum(1), 1) - (W @ Nt[d][i_].T / n).mean(1)
    for K in ("K64", "K128", "K256"):
        for ref in ("std", "raw"):
            res = []
            for k, m in enumerate(names):
                if not (steer[k] or inert[k]):
                    continue
                keep = np.ones(len(names), bool)
                keep[k] = False
                dlt = J(K, keep) - J(ref, keep)
                res.append((dlt[0], np.nanpercentile(dlt[1:], 2.5), m))
            lo = min(res, key=lambda x: x[1])
            print(f"  {K:5s} vs {ref}: difference {min(x[0] for x in res):+.3f} to {max(x[0] for x in res):+.3f}; "
                  f"lowest lower end {lo[1]:+.3f} (dropping {lo[2]})")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(*sys.argv[2:7])
    elif cmd == "slim":
        slim(sys.argv[2], sys.argv[3])
    elif cmd == "decide":
        decide(sys.argv[2], sys.argv[3])
    elif cmd == "explore":
        explore(sys.argv[2])
    else:
        analyse(sys.argv[2])
