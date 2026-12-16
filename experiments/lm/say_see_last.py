"""Step 52 of docs/REVIEW_PLAN.md: Say vs See, the move test at the last token (Qwen2.5-1.5B-Instruct).

Step 51's move set the mean over a riddle's tokens and could not change the answer even when it moved
the whole state (the power check failed). Here the reading and the move are at the last prompt token
of the short question ("What object is it? Answer with one or two words."), where the first word of
the answer is computed. A ridge decoder from that token's state to CLIP image embeddings is fitted on
step 51's COCO captions and photos, at layers 12, 16, 20 and 24. Then, at each layer, the last token's
state is moved while the prompt is read, and the model answers:
  read_swap     the part the decoder reads (P, the span of its weights) set to object B's average
  read_own      the same part set to the right object A's average (control for any disturbance)
  ignored_swap  the part the decoder ignores moved to B's average
  random_swap   a random part of the same size moved to B's average
  full_swap     the whole state set to B's average (the power check)
  patch         the whole state replaced by that of the riddle about B of the same kind (reported)
The averages are over fitting captions that name the object, read the same way.

    python experiments/lm/say_see_last.py feats OUT   the last token's readings of every caption
    python experiments/lm/say_see_last.py fit OUT     ridge decoders at each layer
    python experiments/lm/say_see_last.py run OUT     riddles, answers and the moves
    python experiments/lm/say_see_last.py analyse OUT|SMALL.npz
    python experiments/lm/say_see_last.py slim OUT SMALL.npz
    python experiments/lm/say_see_last.py explore OUT|SMALL.npz  exploratory, added after seeing the results
OUT.clip.npz is step 51's CLIP stage output (say_see.py clip). COCO, MODEL and SMOKE as in say_see.py.
LAYERS (comma-separated) overrides the layers; step 54 runs MODEL=Qwen/Qwen2.5-3B-Instruct LAYERS=24,28,31,33
BATCH=32 (the caption readings' batch size; 16 by default).
"""
import os, re, sys, time
import numpy as np
import say_see as ss
from say_see import (LM, Ridge, ident, cos, names_in, targets, rank_scores, RIDDLES, NAMED, ASK_NAME,
                     LAMBDAS, MOVE_SEED)

SMOKE = ss.SMOKE
LAYERS = ([int(x) for x in os.environ["LAYERS"].split(",")] if os.environ.get("LAYERS")
          else [12, 24] if SMOKE else [12, 16, 20, 24])   # step 54 sets LAYERS for the 3B model
MAX_NEW = 12
RAND_SEED, SHUF_SEED = 5201, 5202
MOVES = ("read_swap", "read_own", "ignored_swap", "random_swap", "full_swap", "patch")


# ---------------------------------------------------------------- the model at the last token
def last_mask(enc):
    m = np.zeros(enc["input_ids"].shape, bool)
    m[:, -1] = True                     # left padding: the last position is every prompt's last token
    return m


def generate_last(lm, texts, layer=None, deltas=None, batch=16):
    """Greedy short answers, optionally with a vector added to the last prompt token's state after
    `layer` while the prompt is read."""
    torch, out = lm.torch, []
    for i in range(0, len(texts), batch):
        enc, _ = lm.encode(lm.prompts(texts[i:i + batch], ASK_NAME))
        h = lm.hook(layer, last_mask(enc), deltas[i:i + batch]) if deltas is not None else None
        try:
            with torch.no_grad():
                g = lm.model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False,
                                      pad_token_id=lm.tok.pad_token_id)
        finally:
            if h:
                h.remove()
        out += [s.strip() for s in lm.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return out


def check_last(lm, texts, layer, deltas):
    """The move lands where intended: block `layer` receives, at the last token, the unmoved state plus
    the vector, and nothing else changes at that layer."""
    torch = lm.torch
    enc, _ = lm.encode(lm.prompts(texts, ASK_NAME))
    seen, got = [], []
    h0 = lm.layers[layer - 1].register_forward_hook(
        lambda m, i, o: seen.append((o[0] if isinstance(o, tuple) else o).clone()))
    with torch.no_grad():
        hs = lm.model(**enc, output_hidden_states=True).hidden_states
    h0.remove()
    same = float((seen[0].float() - hs[layer].float()).abs().max())

    def pre(mod, args, kwargs):
        got.append((args[0] if args else kwargs["hidden_states"]).clone())
    h1 = lm.hook(layer, last_mask(enc), deltas)
    h2 = lm.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
    with torch.no_grad():
        hs2 = lm.model(**enc, output_hidden_states=True).hidden_states
    h1.remove(); h2.remove()
    moved = got[0].float().numpy()
    base = hs[layer].float().numpy()
    # the intended state, rounded to bf16 as the model stores it (the last token holds entries up to about
    # 30, so the rounding is large next to a small move's largest entry, but it is the model's own precision)
    want = (hs[layer][:, -1].float() + torch.tensor(deltas, dtype=torch.float32)).to(hs[layer].dtype).float().numpy()
    exact = float(np.abs(moved[:, -1] - want).max())
    rel = float((np.linalg.norm(moved[:, -1] - (base[:, -1] + deltas), axis=1) / np.linalg.norm(deltas, axis=1)).max())
    rest = float(np.abs(moved[:, :-1] - base[:, :-1]).max())
    later = float((hs2[layer + 1].float() - hs[layer + 1].float()).abs().max())
    return same, exact, rel, rest, later


def feats(out):
    """The last prompt token's state, at LAYERS, for every caption under the short question."""
    t0 = time.time()
    c = np.load(out + ".clip.npz")
    captions = list(c["captions"])
    lm, chunk = LM(), 400 if SMOKE else 1000
    for k in range(0, len(captions), chunk):
        f = f"{out}.last{k // chunk:03d}.npz"
        if os.path.exists(f):
            continue
        _, last = lm.readings(captions[k:k + chunk], ASK_NAME, LAYERS, batch=int(os.environ.get("BATCH", 16)))
        np.savez(f, last=last.astype(np.float16))
        print(f"captions {min(k + chunk, len(captions))}/{len(captions)}, {time.time() - t0:.0f}s", flush=True)
    parts = [np.load(f"{out}.last{k // chunk:03d}.npz") for k in range(0, len(captions), chunk)]
    np.savez(out + ".last.npz", layers=np.array(LAYERS), last=np.concatenate([p["last"] for p in parts]))
    print(f"feats done, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- decoders
def fit(out):
    t0 = time.time()
    c, f = np.load(out + ".clip.npz"), np.load(out + ".last.npz")
    nf, nt, ne = c["split"]
    cp = c["cap_photo"]
    part = {"fit": cp < nf, "tune": (cp >= nf) & (cp < nf + nt), "test": cp >= nf + nt}
    Y = c["img"][cp]
    span = {"tune": (nf, nf + nt), "test": (nf + nt, nf + nt + ne)}
    lines, save, tab = [], {}, []
    lines.append(f"decoding from the last token of the short question: top-1 [mean rank score] identifying the "
                 f"photo among {nt} tuning / {ne} test photos; penalty chosen on tuning; chance {1 / ne:.3f}")
    for li, l in enumerate(LAYERS):
        X = f["last"][:, li].astype(np.float32)
        d = Ridge(X[part["fit"]], Y[part["fit"]], LAMBDAS)
        res = {}
        for lam in LAMBDAS:
            for p, (lo, hi) in span.items():
                res[(lam, p)] = ident(d.decode(X[part[p]], lam), c["img"][lo:hi] - d.my, cp[part[p]] - lo)
        lam = max(LAMBDAS, key=lambda x: res[(x, "tune")])
        perm = np.random.default_rng(SHUF_SEED).permutation(nf)
        Ysh = c["img"][np.where(cp < nf, perm[np.minimum(cp, nf - 1)], cp)]
        dsh = Ridge(X[part["fit"]], Ysh[part["fit"]], [lam])
        lo, hi = span["test"]
        sh = ident(dsh.decode(X[part["test"]], lam), c["img"][lo:hi] - dsh.my, cp[part["test"]] - lo)
        tu, te = res[(lam, "tune")], res[(lam, "test")]
        lines.append(f"  layer {l:2d}  penalty {lam:8.0f}  tune {tu[0]:.3f} [{tu[1]:.3f}]  test {te[0]:.3f} "
                     f"[{te[1]:.3f}]  shuffled pairs: test {sh[0]:.3f} [{sh[1]:.3f}]")
        tab.append([tu[0], tu[1], te[0], te[1], sh[0], sh[1]])
        save.update({f"W{l}": d.W[lam], f"mx{l}": d.mx, f"sx{l}": d.sx, f"my{l}": d.my, f"lam{l}": lam})
    np.savez(out + ".fit.npz", lines=np.array(lines), table=np.array(tab), layers=np.array(LAYERS), **save)
    print("\n".join(lines))
    print(f"fit done, {time.time() - t0:.0f}s")


def decode(fz, l, X):
    return ((X - fz[f"mx{l}"]) / fz[f"sx{l}"]) @ fz[f"W{l}"]


# ---------------------------------------------------------------- riddles and moves
def run(out):
    t0 = time.time()
    ss.check_riddles()
    c, f, fz = np.load(out + ".clip.npz"), np.load(out + ".last.npz"), np.load(out + ".fit.npz")
    objs, T, counts = targets(c)
    rid = [r for r in RIDDLES if r[0] in objs]
    texts, truth = [r[2] for r in rid], np.array([objs.index(r[0]) for r in rid])
    kinds = [r[1] for r in rid]
    rng = np.random.default_rng(MOVE_SEED)          # the same B as in step 51
    other = np.array([rng.choice([j for j in range(len(objs)) if j != t]) for t in truth])
    donor = np.array([next((j for j in range(len(rid)) if truth[j] == other[i] and kinds[j] == kinds[i]), i)
                      for i in range(len(rid))])     # the riddle about B of the same kind
    assert SMOKE or all(truth[donor] == other)     # (the smoke run has riddles for only 4 objects)
    print(f"{len(objs)} objects, {len(rid)} riddles; layers {LAYERS}", flush=True)
    lm = LM()
    _, r_last = lm.readings(texts, ASK_NAME, LAYERS)
    _, n_last = lm.readings([NAMED[o] for o in objs], ASK_NAME, LAYERS)
    base = generate_last(lm, texts)
    print(f"readings and answers, {time.time() - t0:.0f}s", flush=True)
    nf = int(c["split"][0])
    rows = {o: np.array([c["cap_photo"][i] < nf and o in names_in(s) for i, s in enumerate(c["captions"])])
            for o in objs}
    d = len(r_last[0, 0])
    save = {}
    for li, L in enumerate(LAYERS):
        X = f["last"][:, li].astype(np.float32)
        mu = np.array([X[rows[o]].mean(0) for o in objs])
        Q, _ = np.linalg.qr(fz[f"W{L}"] / fz[f"sx{L}"][:, None])
        P = Q @ Q.T
        Qr, _ = np.linalg.qr(np.random.default_rng(RAND_SEED + L).standard_normal((d, Q.shape[1])))
        R = Qr @ Qr.T
        h = r_last[:, li]
        moves = {"read_swap": (mu[other] - h) @ P, "read_own": (mu[truth] - h) @ P,
                 "ignored_swap": (mu[other] - h) - (mu[other] - h) @ P, "random_swap": (mu[other] - h) @ R,
                 "full_swap": mu[other] - h, "patch": h[donor] - h}
        same, exact, rel, rest, later = check_last(lm, texts[:4], L, moves["read_swap"][:4])
        print(f"layer {L} move check: hidden_states vs block output {same:.2g}; moved last token vs the intended state "
              f"in bf16 {exact:.2g}; rounding, as a share of the move's size, {rel:.4f}; other tokens changed by "
              f"{rest:.2g}; next layer changed by up to {later:.3g}", flush=True)
        assert same == 0 and exact == 0 and rest == 0 and later > 0
        for k, dl in moves.items():
            save[f"ans_{L}_{k}"] = np.array(generate_last(lm, texts, L, dl))
            save[f"norm_{L}_{k}"] = np.linalg.norm(dl, axis=1)
            save[f"see_{L}_{k}"] = cos(decode(fz, L, h + dl), T - fz[f"my{L}"])
        save[f"see_{L}"] = cos(decode(fz, L, h), T - fz[f"my{L}"])
        save[f"named_{L}"] = cos(decode(fz, L, n_last[:, li]), T - fz[f"my{L}"])
        save[f"check_{L}"] = np.array([same, exact, rel, rest, later])
        print(f"layer {L} moves, {time.time() - t0:.0f}s", flush=True)
    np.savez(out + ".run.npz", objs=np.array(objs), truth=truth, other=other, donor=donor,
             riddles=np.array([list(r) for r in rid]), layers=np.array(LAYERS), base=np.array(base),
             r_last=r_last, n_last=n_last, fit_lines=fz["lines"], P_rank=Q.shape[1], **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    r = dict(np.load(out + ".run.npz"))
    for k in ("r_last", "n_last"):
        del r[k]
    if os.path.exists(out + ".explore.npz"):
        r.update(dict(np.load(out + ".explore.npz")))
    np.savez_compressed(dst, **r)


def chosen_layer(r):
    objs, other = list(r["objs"]), r["other"]
    layers = [int(x) for x in r["layers"]]
    gain = {L: (first_named(r[f"ans_{L}_full_swap"], objs) == other).mean()
               - (first_named(r[f"ans_{L}_read_own"], objs) == other).mean() for L in layers}
    return max(layers, key=lambda L: (gain[L], -L))


def explore(out):
    """Exploratory, added after seeing step 52's results: at the chosen layer, where the objects'
    differences lie, and moves matched in size. With OUT it runs the model and saves OUT.explore.npz;
    with the small file (slim includes those arrays) it prints from them."""
    from scipy.stats import binomtest
    small = out.endswith(".npz")
    r = dict(np.load(out)) if small else dict(np.load(out + ".run.npz"))
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    L = chosen_layer(r)
    if not small:
        c, f, fz = np.load(out + ".clip.npz"), np.load(out + ".last.npz"), np.load(out + ".fit.npz")
        li = LAYERS.index(L)
        nf = int(c["split"][0])
        X = f["last"][:, li].astype(np.float32)
        mu = np.array([X[np.array([c["cap_photo"][i] < nf and o in names_in(s)
                                   for i, s in enumerate(c["captions"])])].mean(0) for o in objs])
        Q, _ = np.linalg.qr(fz[f"W{L}"] / fz[f"sx{L}"][:, None])
        P = Q @ Q.T
        Qr, _ = np.linalg.qr(np.random.default_rng(RAND_SEED + L).standard_normal((X.shape[1], Q.shape[1])))
        R = Qr @ Qr.T
        h = r["r_last"][:, li]
        share = lambda D, M: (np.linalg.norm(D @ M, axis=1) ** 2 / np.linalg.norm(D, axis=1) ** 2)
        i, j = np.triu_indices(len(objs), 1)
        Dp = mu[j] - mu[i]
        Dm = mu[other] - h
        x = {"x_layer": L, "x_pair_P": share(Dp, P), "x_pair_R": share(Dp, R), "x_move_P": share(Dm, P),
             "x_move_R": share(Dm, R), "x_sx": fz[f"sx{L}"], "x_absmu": np.abs(mu).mean(0)}
        rd, rn, ro = Dm @ P, Dm @ R, (mu[truth] - h) @ P
        ig = Dm - rd
        nr, ni, nn = (np.linalg.norm(v, axis=1)[:, None] for v in (rd, ig, rn))
        moves = {"read_swap_big": rd * ni / nr, "read_own_big": ro * ni / nr, "ignored_swap_small": ig * nr / ni,
                 "random_swap_big": rn * ni / nn}
        lm = LM()
        texts = [str(t) for t in r["riddles"][:, 2]]
        for k, dl in moves.items():
            x[f"x_ans_{k}"] = np.array(generate_last(lm, texts, L, dl))
            x[f"x_norm_{k}"] = np.linalg.norm(dl, axis=1)
            print(f"  {k} done", flush=True)
        np.savez(out + ".explore.npz", **x)
        r.update(x)
    print(f"EXPLORATORY, added after seeing step 52's results (layer {L})")
    print("\n1. how much of the objects' differences lies in the part the decoder reads (share of squared size;"
          f" a random part of the same size holds {int(r['P_rank']) / len(r['x_sx']):.3g} on average)")
    print(f"    between the 50 objects' averages, all pairs: read part {r['x_pair_P'].mean():.3f}, random part "
          f"{r['x_pair_R'].mean():.3f}")
    print(f"    in the swap moves (B's average minus the riddle's state): read part {r['x_move_P'].mean():.3f}, random "
          f"part {r['x_move_R'].mean():.3f}")
    print("\n2. moves matched in size (each riddle's move rescaled)")
    print("    move                          size   answer names: target  own   none")
    nb = first_named(r["base"], objs)
    rows = [("read_swap", r[f"ans_{L}_read_swap"], r[f"norm_{L}_read_swap"]),
            ("read_swap_big (to ignored's size)", r["x_ans_read_swap_big"], r["x_norm_read_swap_big"]),
            ("read_own_big (same scaling)", r["x_ans_read_own_big"], r["x_norm_read_own_big"]),
            ("ignored_swap", r[f"ans_{L}_ignored_swap"], r[f"norm_{L}_ignored_swap"]),
            ("ignored_swap_small (to read's)", r["x_ans_ignored_swap_small"], r["x_norm_ignored_swap_small"]),
            ("random_swap_big (to ignored's)", r["x_ans_random_swap_big"], r["x_norm_random_swap_big"])]
    hit = {}
    for name, ans, nrm in rows:
        a = first_named(ans, objs)
        hit[name.split(" ")[0]] = a == other
        print(f"    {name:33s} {nrm.mean():5.1f}                 {(a == other).mean():4.2f}  {(a == truth).mean():4.2f}  "
              f"{(a < 0).mean():4.2f}")
    for a_, b_ in (("ignored_swap", "read_swap"), ("ignored_swap_small", "read_swap"),
                   ("ignored_swap", "read_swap_big"), ("ignored_swap", "random_swap_big"),
                   ("read_swap_big", "read_own_big")):
        k1, k2, p = mcnemar(hit[a_], hit[b_])
        print(f"    {a_} vs {b_}: names the target {hit[a_].mean():.2f} vs {hit[b_].mean():.2f}; discordant {k1} vs "
              f"{k2}, one-sided p {p:.2g}")
    print("\n3. does read_own repair or break the unmoved answer? (answer names the right object)")
    own = first_named(r[f"ans_{L}_read_own"], objs) == truth
    k1, k2 = int((own & (nb != truth)).sum()), int((~own & (nb == truth)).sum())
    print(f"    repaired {k1}, broken {k2} (two-sided p {binomtest(k1, k1 + k2, 0.5).pvalue:.2f})")



# ---------------------------------------------------------------- analysis
CJK = re.compile("([\u3000-\u9fff\uac00-\ud7af\uff00-\uffef])")


def parse(text):
    """Step 51's parser, with two fixes decided before step 52's real run: Chinese, Japanese and Korean
    characters count as word breaks (step 51 missed "Toilet冲水阀"; the smoke run, "Train犬"), and
    "automobile" names the car (missed in step 51)."""
    t = CJK.sub(r" \1 ", str(text))
    t = re.sub(r"(?i)\bautomobiles?\b", "car", t)
    return names_in(t)


def first_named(answers, objs):
    return np.array([objs.index(a[0]) if a and a[0] in objs else -1 for a in (parse(x) for x in answers)])


def mcnemar(x, y):
    """One-sided exact test that x is true more often than y, on the riddles where they differ."""
    from scipy.stats import binomtest
    k1, k2 = int((x & ~y).sum()), int((~x & y).sum())
    return k1, k2, (binomtest(k1, k1 + k2, 0.5, "greater").pvalue if k1 + k2 else 1.0)


def analyse(out):
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    print("\n".join(str(x) for x in r["fit_lines"]))
    objs, truth, other, layers = list(r["objs"]), r["truth"], r["other"], [int(x) for x in r["layers"]]
    n, N = len(truth), len(objs)
    nb = first_named(r["base"], objs)
    print(f"\n{N} objects, {n} riddles. Unmoved short answer (up to {MAX_NEW} tokens) names the right object in "
          f"{(nb == truth).sum()}, another candidate in {((nb >= 0) & (nb != truth)).sum()}, none in {(nb < 0).sum()}")
    print("\nsee at the last token, before any answer (top-1 among 50 [mean rank score]); named control top-1")
    for L in layers:
        s = r[f"see_{L}"]
        nm = r[f"named_{L}"]
        print(f"  layer {L:2d}: riddles {(s.argmax(1) == truth).mean():.2f} [{rank_scores(s, truth).mean():.3f}]   "
              f"named control {(nm.argmax(1) == np.arange(N)).mean():.2f}   move check: bf16 rounding "
              f"{r[f'check_{L}'][2]:.4f} of the move's size")
    to_b, gain = {}, {}
    print(f"\nmoves at the last token (the decoder reads a {int(r['P_rank'])}-dimensional part of the state)")
    for L in layers:
        print(f"  layer {L}       see's top: target  own   answer names: target  own   none   size (mean)")
        print(f"    {'none':13s}            {(r[f'see_{L}'].argmax(1) == other).mean():4.2f}  "
              f"{(r[f'see_{L}'].argmax(1) == truth).mean():4.2f}                 {(nb == other).mean():4.2f}  "
              f"{(nb == truth).mean():4.2f}  {(nb < 0).mean():4.2f}")
        for k in MOVES:
            a = first_named(r[f"ans_{L}_{k}"], objs)
            st = r[f"see_{L}_{k}"].argmax(1)
            to_b[(L, k)] = a == other
            print(f"    {k:13s}            {(st == other).mean():4.2f}  {(st == truth).mean():4.2f}                 "
                  f"{(a == other).mean():4.2f}  {(a == truth).mean():4.2f}  {(a < 0).mean():4.2f}   "
                  f"{r[f'norm_{L}_{k}'].mean():6.1f}")
        gain[L] = to_b[(L, "full_swap")].mean() - to_b[(L, "read_own")].mean()
    Ls = max(layers, key=lambda L: (gain[L], -L))
    print(f"\npower (answer names the target: full_swap minus read_own): "
          + ", ".join(f"layer {L} {gain[L]:+.2f}" for L in layers))
    print(f"chosen layer (largest power, earliest on ties): {Ls}; power {'holds' if gain[Ls] >= 0.2 else 'FAILS'} "
          f"(needs +0.20)")
    for L in layers:
        tag = " (chosen)" if L == Ls else ""
        print(f"  layer {L}{tag}:")
        for a_, b_ in (("read_swap", "read_own"), ("read_swap", "ignored_swap"), ("read_swap", "random_swap"),
                       ("full_swap", "read_own"), ("patch", "read_own")):
            x, y = to_b[(L, a_)], to_b[(L, b_)]
            k1, k2, p = mcnemar(x, y)
            print(f"    {a_} {x.mean():.2f} vs {b_} {y.mean():.2f}: difference {x.mean() - y.mean():+.2f}; "
                  f"discordant {k1} vs {k2}, one-sided p {p:.4f}")
    print(f"\nexamples at layer {Ls} ([right -> target] riddle: unmoved | read_swap | ignored_swap | full_swap)")
    for i in range(min(n, 12)):
        print(f"  [{objs[truth[i]]} -> {objs[other[i]]}] {r['riddles'][i, 2]}\n      "
              + " | ".join(repr(str(x)) for x in (r["base"][i], r[f"ans_{Ls}_read_swap"][i],
                                                    r[f"ans_{Ls}_ignored_swap"][i], r[f"ans_{Ls}_full_swap"][i])))


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "slim":
        slim(out, sys.argv[3])
    else:
        {"feats": feats, "fit": fit, "run": run, "analyse": analyse, "explore": explore}[cmd](out)
