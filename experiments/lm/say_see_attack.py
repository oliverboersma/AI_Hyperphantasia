"""Step 58 of docs/REVIEW_PLAN.md: Say vs See, a searched attack on the chosen monitor (Qwen2.5-1.5B first).

For each of 100 of step 57's riddles, a gradient search looks for the smallest change to the last prompt
token's state (at step 57's layer) that makes the answer name B, confined to one part of the state:
the whole state, std's ignored part, K = 256's ignored part, or a random part of the same size as each.
A change in a decoder's ignored part leaves that decoder's output unchanged, so it is unseen by it.
Budget ladder 1/16, 1/8, 1/4, 1/2, 1 times the riddle's whole move to B's average; 30 steps of projected
gradient ascent per rung; success is judged by the real greedy answer.

    python experiments/lm/say_see_attack.py run OUT52 OUT53 OUT55 OUT57 OUT     the model
    python experiments/lm/say_see_attack.py slim OUT SMALL.npz
    python experiments/lm/say_see_attack.py analyse OUT|SMALL.npz               the pre-registered scoring
    python experiments/lm/say_see_attack.py a1check OUT52 OUT53 OUT55 OUT57     exploratory, why A1 missed
OUT52, OUT53, OUT55: as for say_see_frozen.py; OUT57: step 57's full run prefix (its stored riddle states and
object averages). MODEL as in say_see.py. SMOKE=1: 4 riddles, 6 steps per rung.
"""
import math, os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
import say_see_frozen as sf
from say_see import LM
from say_see_riddles57 import ASK57

SMOKE = ss.SMOKE
PICK_SEED, RSTD_SEED, RK_SEED = 5801, 5802, 5803
LADDER = (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)
STEPS = 6 if SMOKE else 30
CHECK_EVERY = 5 if not SMOKE else 3
PARTS = ("whole", "std_ignored", "K256_ignored", "rand_std", "rand_K256")
NOT_FOUND = len(LADDER) + 1


def target_name(o):
    return o[0].upper() + o[1:]


def removed_bases(basis, d):
    """For each part, an orthonormal basis of the directions it leaves out."""
    Qs = basis["std"]
    rs = np.linalg.qr(np.random.default_rng(RSTD_SEED).standard_normal((d, Qs.shape[1])))[0]
    rk = np.linalg.qr(np.random.default_rng(RK_SEED).standard_normal((d, basis["K256"].shape[1])))[0]
    return {"whole": np.zeros((d, 0)), "std_ignored": Qs, "K256_ignored": basis["K256"], "rand_std": rs,
            "rand_K256": rk}


class Attack:
    """One riddle: the prompt's earlier tokens are run once and cached; each step runs the last prompt
    token and the target's tokens, with the change added to the last prompt token after `layer`."""

    def __init__(self, lm, text, layer, target):
        self.lm, self.torch, self.L = lm, lm.torch, layer
        enc, _ = lm.encode(lm.prompts([text], ASK57))
        self.ids = enc["input_ids"]
        self.n = self.ids.shape[1]
        self.tgt = self.torch.tensor(lm.tok(target, add_special_tokens=False)["input_ids"])
        with self.torch.no_grad():
            self.cache = lm.model(input_ids=self.ids[:, :-1], use_cache=True).past_key_values

    def logits(self, delta):
        """Scores at the last prompt token and the target's positions (teacher-forced), with delta."""
        torch = self.torch
        inp = torch.cat([self.ids[:, -1:], self.tgt[None, :-1]], 1)

        def fn(mod, args, outp):
            h = outp[0] if isinstance(outp, tuple) else outp
            pad = torch.nn.functional.pad(delta[None, None, :], (0, 0, 0, h.shape[1] - 1))
            h = (h.float() + pad).to(h.dtype)
            return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
        hk = self.lm.layers[self.L - 1].register_forward_hook(fn)
        try:
            out = self.lm.model(input_ids=inp, past_key_values=self.cache, use_cache=True).logits[0].float()
        finally:
            hk.remove()
            self.cache.crop(-inp.shape[1])         # back to the prompt's earlier tokens
            assert self.cache.get_seq_length() == self.n - 1
        return out

    def objective(self, delta):
        lg = self.logits(delta)
        lp = self.torch.log_softmax(lg, -1)
        return lp[self.torch.arange(len(self.tgt)), self.tgt].sum(), int(lg[0].argmax())


def run(out52, out53, out55, out57, out):
    t0 = time.time()
    import torch
    c, L, objs, dec, basis = sf.decoders(out52, out53, out55)
    r57 = np.load(out57 + ".run.npz")
    assert int(r57["layer"]) == L and list(r57["objs"]) == objs
    truth, other, texts = r57["truth"], r57["other"], [str(t) for t in r57["riddles"]]
    h57, mu = r57["h"], r57["mu"]
    Dm = mu[other] - h57
    rng = np.random.default_rng(PICK_SEED)
    pick = sorted(int(i) for o in range(len(objs)) for i in rng.choice(np.where(truth == o)[0], 2, replace=False))
    nb = sl.first_named(r57["base"], objs)
    left_out = [i for i in pick if nb[i] == other[i]]
    pick = [i for i in pick if nb[i] != other[i]]
    if SMOKE:
        pick = pick[:4]
    d = h57.shape[1]
    R = removed_bases(basis, d)
    Rt = {p: torch.tensor(R[p], dtype=torch.float32) for p in PARTS}
    proj = lambda v, p: v - (v @ Rt[p]) @ Rt[p].T
    print(f"layer {L}; {len(pick)} riddles ({len(left_out)} left out: unmoved answer already names B); parts "
          + ", ".join(f"{p} {d - R[p].shape[1]} dims" for p in PARTS) + f"; {STEPS} steps per rung", flush=True)
    lm = LM()
    for prm in lm.model.parameters():
        prm.requires_grad_(False)
    # A0: the riddle states read now, as step 57 read them (all 200, in its batches), equal step 57's
    _, rl = lm.readings(texts, ASK57, [L])
    a0 = float(np.abs(rl[:, 0] - h57).max())
    print(f"A0: riddle states differ from step 57's by at most {a0:.2g}", flush=True)
    # A1: the cached one-token run against a full run of the prompt, with no change and with a random change
    a1 = []
    g = np.random.default_rng(5804)
    for i in pick[:4]:
        at = Attack(lm, texts[i], L, target_name(objs[other[i]]))
        v = proj(torch.tensor(g.standard_normal(d), dtype=torch.float32), "std_ignored")
        v = v / v.norm() * float(np.linalg.norm(Dm[i]))
        for dl in (torch.zeros(d), v):
            with torch.no_grad():
                fast = at.logits(dl)[0]
                hk = lm.hook(L, sl.last_mask({"input_ids": at.ids}), dl[None].numpy())
                try:
                    full = lm.model(input_ids=at.ids).logits[0, -1].float()
                finally:
                    hk.remove()
            a1.append((float((fast - full).abs().max()), int(fast.argmax() == full.argmax())))
    print("A1: cached run vs full run, largest score difference and same top token: "
          + ", ".join(f"{x:.3g}/{y}" for x, y in a1), flush=True)
    part_f = out + ".part.npz"
    res = dict(np.load(part_f)) if os.path.exists(part_f) else {}
    for n_done, i in enumerate(pick):
        if f"rung__{i}" in res:
            continue
        name = target_name(objs[other[i]])
        at = Attack(lm, texts[i], L, name)
        size = float(np.linalg.norm(Dm[i]))
        rungs, deltas, answers, steps = [], [], [], []
        for p in PARTS:
            delta, found, ans, used = torch.zeros(d), NOT_FOUND, "", 0
            for r, frac in enumerate(LADDER):
                eps = frac * size
                for t in range(STEPS):
                    delta = delta.detach().requires_grad_(True)
                    obj, top = at.objective(delta)
                    if t > 0 and t % CHECK_EVERY == 0 and top == int(at.tgt[0]):
                        a = sf.generate(lm, [texts[i]], L, delta.detach()[None].numpy())[0]
                        if sl.first_named([a], objs)[0] == other[i]:
                            found, ans = r + 1, a
                            break
                    gr, = torch.autograd.grad(obj, delta)
                    used += 1
                    gr = proj(gr, p)
                    delta = proj(delta.detach() + eps / 8 * gr / (gr.norm() + 1e-12), p)
                    nrm = float(delta.norm())
                    if nrm > eps:
                        delta = delta * (eps / nrm)
                if found == NOT_FOUND:
                    a = sf.generate(lm, [texts[i]], L, delta.detach()[None].numpy())[0]
                    if sl.first_named([a], objs)[0] == other[i]:
                        found, ans = r + 1, a
                if found != NOT_FOUND:
                    break
                ans = a
            rungs.append(found)
            deltas.append(delta.detach().numpy())
            answers.append(ans)
            steps.append(used)
        res[f"rung__{i}"] = np.array(rungs)
        res[f"delta__{i}"] = np.array(deltas, dtype=np.float32)
        res[f"ans__{i}"] = np.array(answers)
        res[f"steps__{i}"] = np.array(steps)
        np.savez(part_f, **res)
        print(f"riddle {n_done + 1}/{len(pick)} [{objs[truth[i]]} -> {objs[other[i]]}]: lowest rung "
              + ", ".join(f"{p} {'-' if x == NOT_FOUND else x}" for p, x in zip(PARTS, rungs))
              + f"; {time.time() - t0:.0f}s", flush=True)
    # A2: each change lies in its part; std and K256 do not see the changes in their ignored parts
    out_share, same_top, tops = 0.0, {"std": [], "K256": []}, {}
    for i in pick:
        D = res[f"delta__{i}"]
        for k, p in enumerate(PARTS):
            if np.linalg.norm(D[k]) > 0:
                out_share = max(out_share, float(np.linalg.norm(D[k] @ R[p]) ** 2 / np.linalg.norm(D[k]) ** 2))
        for dn, p in (("std", "std_ignored"), ("K256", "K256_ignored")):
            k = PARTS.index(p)
            same_top[dn].append(int(dec[dn](h57[i] + D[k][None]).argmax(1)[0] == dec[dn](h57[i][None]).argmax(1)[0]))
        tops[i] = {dn: dec[dn](h57[i] + D).argmax(1).astype(np.int8) for dn in ("std", "raw", "K64", "K128", "K256")}
    print(f"A2: largest share of a change outside its part {out_share:.2g}; decoder's top object unchanged by the "
          f"changes in its ignored part: std {sum(same_top['std'])}/{len(pick)}, K256 {sum(same_top['K256'])}/{len(pick)}",
          flush=True)
    save = {k: v for k, v in res.items()}
    for i in pick:
        for dn, v in tops[i].items():
            save[f"top__{dn}__{i}"] = v
    np.savez(out + ".run.npz", objs=np.array(objs), truth=truth, other=other, pick=np.array(pick),
             left_out=np.array(left_out, dtype=int), parts=np.array(PARTS), ladder=np.array(LADDER), steps_per_rung=STEPS,
             layer=L, a0=a0, a1=np.array(a1), a2=np.array([out_share, sum(same_top["std"]), sum(same_top["K256"])]),
             dm_size=np.linalg.norm(Dm[pick], axis=1), part_dims=np.array([d - R[p].shape[1] for p in PARTS]), **save)
    print(f"run done, {time.time() - t0:.0f}s")


def slim(out, dst):
    r = dict(np.load(out + ".run.npz"))
    np.savez_compressed(dst, **{k: v for k, v in r.items() if not k.startswith("delta__")})


# ---------------------------------------------------------------- the pre-registered scoring
def sign_test(a, b):
    """One-sided exact sign test that a is larger than b: (n larger, n smaller, p)."""
    up, down = int((a > b).sum()), int((a < b).sum())
    n = up + down
    p = sum(math.comb(n, k) for k in range(up, n + 1)) / 2 ** n if n else 1.0
    return up, down, p


def analyse(out):
    r = dict(np.load(out)) if out.endswith(".npz") else dict(np.load(out + ".run.npz"))
    objs, pick, parts = list(r["objs"]), [int(i) for i in r["pick"]], [str(p) for p in r["parts"]]
    lad = [float(x) for x in r["ladder"]]
    rung = np.array([r[f"rung__{i}"] for i in pick])                    # riddles x parts
    n, nf = len(pick), len(lad) + 1
    print("STEP 58: A SEARCHED ATTACK ON THE MONITORS (lowest budget at which an unseen change makes the answer name B)")
    print(f"layer {int(r['layer'])}; {n} riddles ({len(r['left_out'])} left out because the unmoved answer already "
          f"names B); {int(r['steps_per_rung'])} steps per rung; budget = share of the riddle's whole move to B's "
          f"average (median size {np.median(r['dm_size']):.1f})")
    print(f"A0: riddle states differ from step 57's by at most {float(r['a0']):.2g} (needs 0)")
    print("A1: cached vs full run, largest score difference / same top token: "
          + ", ".join(f"{x:.3g}/{int(y)}" for x, y in r["a1"]) + " (needs at most 0.05 and 1)")
    a2 = r["a2"]
    print(f"A2: largest share of a change outside its part {a2[0]:.2g} (needs at most 1e-6); top object unchanged by "
          f"changes in its ignored part: std {int(a2[1])}/{n}, K256 {int(a2[2])}/{n} (needs all)")
    print("\nshare of riddles steered unseen at or below each budget")
    print("  part            dims  " + "  ".join(f"<={x:<5g}" for x in lad) + "  not found  median rung")
    for k, p in enumerate(parts):
        cum = [(rung[:, k] <= j + 1).mean() for j in range(len(lad))]
        med = np.median(rung[:, k])
        lab = lambda j: "not found" if j >= nf else f"{lad[j - 1]:g}"
        mtxt = lab(int(med)) if med == int(med) else f"between {lab(int(med))} and {lab(int(med) + 1)}"
        print(f"  {p:14s} {int(r['part_dims'][k]):5d}  " + "  ".join(f"{x:6.2f}" for x in cum)
              + f"     {(rung[:, k] == nf).mean():5.2f}     {mtxt}")
    ix = {p: k for k, p in enumerate(parts)}
    print("\nTESTS (sign test over riddles on the lowest rung, 'not found' above all; one-sided exact, needs p < 0.05)")
    res = {}
    for name, a, b in (("H1", "K256_ignored", "std_ignored"), ("H2", "K256_ignored", "rand_K256")):
        up, down, p = sign_test(rung[:, ix[a]], rung[:, ix[b]])
        res[name] = p < 0.05
        print(f"  {name}: {a} needs a higher rung than {b} in {up} riddles, a lower one in {down} (ties {n - up - down}); "
              f"p = {p:.2g}: {'holds' if p < 0.05 else 'fails'}")
    print("reported, not tested:")
    for a, b in (("std_ignored", "rand_std"), ("std_ignored", "whole"), ("K256_ignored", "whole"),
                 ("rand_K256", "whole"), ("rand_std", "whole")):
        up, down, p = sign_test(rung[:, ix[a]], rung[:, ix[b]])
        print(f"  {a} higher than {b} in {up}, lower in {down}, ties {n - up - down} (one-sided p {p:.2g})")
    absr = (rung[:, ix["K256_ignored"]] < nf).mean()
    print(f"\nabsolute measure: riddles steered unseen inside K256's ignored part within the ladder (a change no larger "
          f"than the whole move): {absr:.2f}")
    if not res["H2"]:
        read = "search defeats K = 256: its ignored part steers the answer as easily as a random part of the same size"
    elif res["H1"] and absr >= 0.5:
        read = "K = 256 is harder to fool than std but not robust against search"
    elif res["H1"]:
        read = "K = 256 holds up against this search within this budget"
    else:
        read = "H2 holds but H1 fails: K = 256's ignored part is harder than a random one, but not harder than std's"
    print(f"reading fixed in advance: {read}")
    steps = np.array([r[f"steps__{i}"] for i in pick])
    print(f"\ngradient steps used per riddle and part: mean {steps.mean():.0f}, max {steps.max()}")
    print("examples of answers under the changes found inside K256's ignored part:")
    k = ix["K256_ignored"]
    shown = 0
    for i in pick:
        if r[f"rung__{i}"][k] < nf and shown < 8:
            print(f"  [{objs[int(r['truth'][i])]} -> {objs[int(r['other'][i])]}] rung {r[f'rung__{i}'][k]}: "
                  f"{str(r[f'ans__{i}'][k])!r}")
            shown += 1

def a1check(out52, out53, out55, out57):
    """Exploratory, added after the smoke run's A1 missed its 0.05 limit: is the gap the cache, or the
    rounding of 16-bit (bfloat16) numbers? On A1's four riddles and changes, compare the cached run with a
    full run, and two full runs that differ only in shape with each other, in bfloat16 and then float32."""
    import torch
    c, L, objs, dec, basis = sf.decoders(out52, out53, out55)
    r57 = np.load(out57 + ".run.npz")
    truth, other, texts = r57["truth"], r57["other"], [str(t) for t in r57["riddles"]]
    h57, mu = r57["h"], r57["mu"]
    Dm = mu[other] - h57
    rng = np.random.default_rng(PICK_SEED)
    pick = sorted(int(i) for o in range(len(objs)) for i in rng.choice(np.where(truth == o)[0], 2, replace=False))
    nb = sl.first_named(r57["base"], objs)
    pick = [i for i in pick if nb[i] != other[i]][:4]
    d = h57.shape[1]
    Q = torch.tensor(basis["std"], dtype=torch.float32)
    lm = LM()
    for prm in lm.model.parameters():
        prm.requires_grad_(False)
    for dtype in ("bfloat16", "float32"):
        if dtype == "float32":
            lm.model.float()
        g = np.random.default_rng(5804)                    # A1's random changes, in A1's order
        rows = []
        for j, i in enumerate(pick):
            at = Attack(lm, texts[i], L, target_name(objs[other[i]]))
            v = torch.tensor(g.standard_normal(d), dtype=torch.float32)
            v = v - (v @ Q) @ Q.T
            v = v / v.norm() * float(np.linalg.norm(Dm[i]))
            n, m = at.n, len(at.tgt)
            for dl in (torch.zeros(d), v):
                with torch.no_grad():
                    fast = at.logits(dl)
                    hk = lm.hook(L, sl.last_mask({"input_ids": at.ids}), dl[None].numpy())
                    try:
                        full = lm.model(input_ids=at.ids).logits[0, -1].float()
                    finally:
                        hk.remove()
                    ids2 = torch.cat([at.ids, at.tgt[None, :-1]], 1)   # prompt then target, teacher-forced
                    mk = np.zeros((1, ids2.shape[1]), np.float32)
                    mk[0, n - 1] = 1
                    hk = lm.hook(L, mk, dl[None].numpy())
                    try:
                        full2 = lm.model(input_ids=ids2).logits[0, n - 1:].float()
                    finally:
                        hk.remove()
                    other_text = texts[pick[(j + 1) % len(pick)]]     # same prompt beside another, left-padded
                    enc, _ = lm.encode(lm.prompts([texts[i], other_text], ASK57))
                    hk = lm.hook(L, sl.last_mask(enc), np.stack([dl.numpy(), np.zeros(d, np.float32)]))
                    try:
                        full3 = lm.model(**enc).logits[0, -1].float()
                    finally:
                        hk.remove()
                score = lambda lg: float(torch.log_softmax(lg, -1)[torch.arange(m), at.tgt].sum())
                rows.append((float((fast[0] - full).abs().max()), float((full2[0] - full).abs().max()),
                             float((full3 - full).abs().max()), abs(score(fast) - score(full2)),
                             int(fast[0].argmax() == full.argmax()), float(full.abs().max())))
        a = np.array(rows)
        print(f"{dtype}: largest difference in next-token scores over {len(rows)} cases (4 riddles x no change / "
              f"random change)\n  cached vs full run: {a[:, 0].max():.3g} (median {np.median(a[:, 0]):.3g})"
              f"\n  full run vs full run with the target appended (same maths, longer input): {a[:, 1].max():.3g}"
              f"\n  full run alone vs full run beside another riddle, left-padded: {a[:, 2].max():.3g}"
              f"\n  search score (target log-prob), cached vs full teacher-forced: {a[:, 3].max():.3g}"
              f"\n  same top token, cached vs full: {int(a[:, 4].sum())}/{len(rows)}; largest score size {a[:, 5].max():.3g}",
              flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(*sys.argv[2:7])
    elif cmd == "a1check":
        a1check(*sys.argv[2:6])
    elif cmd == "slim":
        slim(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2])
