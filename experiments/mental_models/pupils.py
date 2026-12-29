"""Step 67 of docs/REVIEW_PLAN.md: train Phi-4-mini to picture, to reason in words, or to answer at once; then test which pupil does best.

    python pupils.py train OUT WAY STEPS [SEED]    WAY is picture, words or bare; resumes from its last kept step
    python pupils.py write OUT WAY SET [N]         SET is practice, sizes, main, day or swap (N: the number of things, for main)
    python pupils.py gate OUT | pick OUT           no model: did the training take; the size of the test
    python pupils.py score OUT                     no model
Files: OUT.WAY.pt (the add-on), OUT.WAY.SET.jsonl (replies). Replies are greedy.
"""
import json, os, random, re, sys, time

import numpy as np

import puzzles
from lessons import bare, names, picture, read, words
from path_score import cp, paired
from path_test import facts, load

MODEL = "microsoft/Phi-4-mini-instruct"
WAYS = dict(picture=picture, words=words, bare=bare)
KINDS, BATCH, MICRO, LR, WARM, KEEP, ROOM = ("yes", "no", "can't tell"), 8, 4, 2e-4, 10, 20, 500
SIZES, SMOKE = (6, 8, 10, 12), bool(os.environ.get("SMOKE"))

# the kind of puzzle nobody trains on: the same reasoning, about time
EVENTS = ("breakfast lunch dinner concert lecture race parade movie game exam meeting walk swim nap class party wedding picnic dance auction tour "
          "sermon interview rehearsal haircut").split()
DAY = "Some things happen on one day. Each of them happens once."
SAY = ("The {a} happens some time before the {b}.", "The {b} comes later in the day than the {a}.", "By the time the {b} starts, the {a} is already over.",
       "First there is the {a}, and at some later point the {b}.", "When the {a} ends, the {b} is still to come.", "The {a} is earlier than the {b}.")


def day(seed, per_kind, n=6):
    rng, out = random.Random(seed), []
    for p in puzzles.draw(seed, (n,), per_kind):
        new = dict(zip(names(p), rng.sample(EVENTS, n)))
        F = [(new[x], new[y]) for x, y in p["facts"]]
        G = rng.sample(F, len(F))
        a, b = new[p["a"]], new[p["b"]]
        out.append(dict(p, a=a, b=b, facts=F, text=" ".join([DAY] + [rng.choice(SAY).format(a=x, b=y) for x, y in G] + [f"Is the {a} earlier than the {b}?"])))
    return out


def sets(name, n=None):
    P = dict(practice=lambda: puzzles.draw(6701, (6,), 8), sizes=lambda: puzzles.draw(6702, SIZES, 12), main=lambda: puzzles.draw(6703, (int(n),), 80), day=lambda: day(6704, 40))[name]()
    return P[:6] if SMOKE else P


class Pupil:
    def __init__(self, seed=None, addon=None, merge=False):
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(MODEL)
        m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
        torch.manual_seed(seed or 0)
        self.m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["qkv_proj", "o_proj"]))
        for q in self.m.parameters():
            if q.requires_grad:
                q.data = q.data.float()
        if addon:
            self.put(torch.load(addon))
        if merge:
            self.m = self.m.merge_and_unload().eval()

    def addon(self, half=False):
        return {k: (v.half() if half else v.clone()) for k, v in self.m.state_dict().items() if "lora_" in k}

    def put(self, sd):
        r = self.m.load_state_dict({k: v.float() for k, v in sd.items()}, strict=False)
        assert not r.unexpected_keys and not [k for k in r.missing_keys if "lora_" in k]

    def chat(self, text):
        return self.tok.apply_chat_template([dict(role="user", content=text)], tokenize=False, add_generation_prompt=True)

    def write(self, asks, starts):
        torch, tok = self.torch, self.tok
        tok.padding_side = "left"
        x = tok([self.chat(a) + s for a, s in zip(asks, starts)], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            o = self.m.generate(**x, max_new_tokens=ROOM, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]
        R = [tok.decode(r, skip_special_tokens=True) for r in o]
        n = [int((r != tok.pad_token_id).sum()) for r in o]
        # how likely the pupil finds each of the three answers, at the place where it gives its own
        full = [s + r for s, r in zip(starts, R)]
        I = [i for i, t in enumerate(full) if "Answer:" in t]
        S = [None] * len(R)
        if I:
            x = tok([self.chat(asks[i]) + full[i][:full[i].rindex("Answer:") + 7] for i in I], return_tensors="pt", padding=True, add_special_tokens=False)
            first = [tok(" " + k, add_special_tokens=False).input_ids[0] for k in KINDS]
            assert len(set(first)) == 3
            with torch.no_grad():
                q = self.m(**x, logits_to_keep=1).logits[:, -1, first].float().softmax(-1)
            for i, v in zip(I, q):
                S[i] = [round(float(z), 4) for z in v]
        return R, n, S


def train(out, way, steps, seed=67):
    import torch
    steps, seed, f, ck = int(steps), int(seed), f"{out}.{way}.pt", f"{out}.{way}.keep.pt"
    P = puzzles.draw(6700, (5, 6, 7), 320)                                       # 2,880 in a fixed order: 240 steps use 1,920, 120 more use the rest
    u = Pupil(seed=seed)
    par = [q for q in u.m.parameters() if q.requires_grad]
    opt, at, t0, L = torch.optim.AdamW(par, lr=LR, weight_decay=0.0), 0, time.time(), []
    if os.path.exists(ck):
        k = torch.load(ck)
        u.put(k["addon"]), opt.load_state_dict(k["opt"])
        at = k["step"]
        print(f"{way}: going on from step {at}", flush=True)
    u.tok.padding_side = "right"
    for s in range(at, steps):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, (s + 1) / WARM)
        B = []
        for i in range(s * BATCH, (s + 1) * BATCH):
            a = u.chat(P[i]["text"])
            B.append((a, a + WAYS[way](P[i], random.Random(67000 + i)) + "<|end|>"))
        B.sort(key=lambda b: len(b[1]))
        E = []
        for j in range(0, BATCH, MICRO):
            e = u.tok([b[1] for b in B[j:j + MICRO]], return_tensors="pt", padding=True, add_special_tokens=False)
            y = e["input_ids"].clone()
            y[e["attention_mask"] == 0] = -100
            for i, b in enumerate(B[j:j + MICRO]):
                y[i, :len(u.tok(b[0], add_special_tokens=False).input_ids)] = -100
            E.append((e, y))
        total, loss = sum(int((y != -100).sum()) for _, y in E), 0.0
        for e, y in E:
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = u.m(**e).logits
            l = torch.nn.functional.cross_entropy(z[:, :-1].float().flatten(0, 1), y[:, 1:].flatten(), ignore_index=-100, reduction="sum") / total
            l.backward()
            loss += l.item()
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step(), opt.zero_grad()
        L.append(loss)
        if (s + 1) % 10 == 0 or s + 1 == steps:
            print(f"{way} step {s + 1}/{steps}: loss {np.mean(L):.4f}; {time.time() - t0:.0f}s", flush=True)
            L = []
        if (s + 1) % KEEP == 0 or s + 1 == steps:
            torch.save(dict(addon=u.addon(), opt=opt.state_dict(), step=s + 1), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    torch.save(u.addon(half=True), f)


# The lessons say "as far left as it can go"; on day puzzles the pupils reword it ("as early as it can go"). Rows drawn "again" do not match: they are not the first drawing.
ROW = re.compile(r"^Row ([12]), ([a-z]+) as [^:\n]*: ([^\n]*)", re.M)


def drawn(t):
    """The two drawn rows, or None if either is missing."""
    R = {int(k): [x.strip() for x in v.split(",")] for k, _, v in ROW.findall(t)}
    return (R[1], R[2]) if len(R) == 2 else None


def answer(t):
    a = re.findall(r"Answer: (yes|no|can't tell)", t)
    return a[-1] if a else None


def usable(p, R):
    return bool(R) and all(sorted(q) == names(p) for q in R)


def swaps(out):
    """For up to 100 picture replies: 'ask' changes the place of the asked-about two so that the rows show another answer; 'other' does the same to two others."""
    rng, jobs = random.Random(6705), []
    T = load(out + ".picture.main.jsonl")
    for r in rng.sample(T, len(T)):
        p, R = r["p"], drawn(r["reply"])
        now = answer(r["reply"])
        if not usable(p, R) or not now:
            continue
        a, b = p["a"], p["b"]
        s = [q.index(a) < q.index(b) for q in R]
        if s == [False, True]:                                                   # never shown in a lesson
            continue
        C = {(True, True): ((1,), (0, 1)), (False, False): ((0,), (0, 1)), (True, False): ((0,), (1,))}[tuple(s)]
        C = [c for c in C if read(*exchange(R, c, a, b), a, b) != now]
        c = rng.choice(C)
        x, y = rng.sample([k for k in names(p) if k not in (a, b)], 2)
        cut = [m.end() for m in ROW.finditer(r["reply"])][1]
        for kind, (u, v) in (("ask", (a, b)), ("other", (x, y))):
            Q, t = exchange(R, c, u, v), r["reply"][:cut]
            L = list(ROW.finditer(t))
            t = t[:L[0].start(3)] + ", ".join(Q[0]) + t[L[0].end(3):L[1].start(3)] + ", ".join(Q[1])
            assert drawn(t) == tuple(Q)
            jobs.append(dict(id=f"{kind}-{r['i']}", kind=kind, i=r["i"], p=p, start=t + "\n", before=now, shows=read(*Q, a, b)))
        if len(jobs) == 200:
            break
    return sorted(jobs, key=lambda j: j["kind"])


def exchange(R, which, x, y):
    return [[y if z == x else x if z == y else z for z in q] if k in which else list(q) for k, q in enumerate(R)]


def write(out, way, name, n=None):
    f, B = f"{out}.{way}.{name}.jsonl", 24
    J = swaps(out) if name == "swap" else [dict(id=f"{way}-{i}", way=way, i=i, p=p) for i, p in enumerate(sets(name, n))]
    have = {r["id"] for r in load(f)}
    G = [J[i:i + B] for i in range(0, len(J), B)]
    if all(j["id"] in have for j in J):
        return
    u, t0 = Pupil(addon=f"{out}.{way}.pt", merge=True), time.time()
    for k, b in enumerate(G):
        if all(j["id"] in have for j in b):
            continue
        R, c, S = u.write([j["p"]["text"] for j in b], [j.get("start", "") for j in b])
        with open(f, "a") as h:
            h.write("".join(json.dumps({**j, "reply": r, "tokens": z, "chance": s}) + "\n" for j, r, z, s in zip(b, R, c, S)))
        ok = sum(answer(r) == j["p"]["key"] for r, j in zip(R, b))
        print(f"{way} {name} batch {k + 1}/{len(G)}: right {ok}/{len(b)}, longest {max(c)}; {time.time() - t0:.0f}s", flush=True)


def factscore(T):
    return sum(len(set(facts(r["reply"])) & {tuple(x) for x in r["p"]["facts"]}) for r in T) / sum(len(r["p"]["facts"]) for r in T)


def gate(out):
    s = {w: factscore(load(f"{out}.{w}.practice.jsonl")) for w in WAYS}
    print("facts the right way round on practice: " + ", ".join(f"{w} {v:.0%}" for w, v in s.items()), file=sys.stderr)
    print("took" if min(s.values()) >= .9 else "more")


def pick(out):
    T = load(out + ".words.sizes.jsonl")
    s = {n: np.mean([answer(r["reply"]) == r["p"]["key"] for r in T if r["p"]["n"] == n]) for n in SIZES if any(r["p"]["n"] == n for r in T)}
    print("words on practice: " + ", ".join(f"{n} things {v:.0%}" for n, v in s.items()), file=sys.stderr)
    print(min(s, key=lambda n: (round(abs(s[n] - .75), 6), -n)))                 # a tie goes to the longer row


def score(out):
    from scipy.stats import binomtest
    ok, T, res = {}, {}, {}
    for name in ("main", "day"):
        for w in WAYS:
            T[w] = sorted(load(f"{out}.{w}.{name}.jsonl"), key=lambda r: r["i"])
        key = np.array([r["p"]["key"] for r in T["words"]])
        print(f"\n{name}: {len(key)} puzzles with {T['words'][0]['p']['n']} things; always giving one answer scores 0.33")
        print(f"  {'':9s}{'right':>19s}" + "".join(f"{k:>12s}" for k in KINDS) + f"{'no answer':>11s}{'facts right':>13s}{'sure':>7s}{'Brier':>7s}{'tokens':>8s}")
        for w in WAYS:
            A = np.array([answer(r["reply"]) or "none" for r in T[w]])
            ok[w] = A == key
            c = np.array([max(r["chance"]) if r["chance"] else np.nan for r in T[w]])
            lo, hi = cp(ok[w].sum(), len(key))
            print(f"  {w:9s}{ok[w].mean():7.2f} [{lo:.2f},{hi:.2f}]" + "".join(f"{ok[w][key == k].mean():12.2f}" for k in KINDS)
                  + f"{(A == 'none').mean():11.2f}{factscore(T[w]):13.2f}{np.nanmean(c):7.2f}{np.nanmean((c - ok[w]) ** 2):7.2f}{np.median([r['tokens'] for r in T[w]]):8.0f}")
        D = [(r["p"], drawn(r["reply"]), answer(r["reply"])) for r in T["picture"]]
        U = [d for d in D if usable(d[0], d[1])]
        fit = [all(q.index(x) < q.index(y) for x, y in p["facts"]) for p, R, _ in U for q in R]
        print(f"  picture: both rows complete in {len(U)}/{len(D)}; of those rows, {sum(fit)}/{len(fit)} fit every fact; the answer is what the rows show in {sum(read(*R, p['a'], p['b']) == a for p, R, a in U)}/{len(U)}")
        if name == "main":
            res["T1 picture beats words"], res["T3 picture beats no thinking"] = paired(ok["picture"], ok["words"]), paired(ok["picture"], ok["bare"])
        else:
            res["T4 picture beats words on days"] = paired(ok["picture"], ok["words"])
    S = load(out + ".picture.swap.jsonl")
    K = {k: [r for r in S if r["kind"] == k] for k in ("ask", "other")}
    got = {k: [answer(r["start"] + r["reply"]) for r in v] for k, v in K.items()}
    fol = sum(g == r["shows"] for g, r in zip(got["ask"], K["ask"]))
    res["T2 the answer follows the changed picture"] = (fol, len(K["ask"]) - fol, binomtest(fol, len(K["ask"]), .5, "greater").pvalue)
    print(f"\nchanged pictures, {len(K['ask'])}: the answer follows the new picture in {fol}, stays as it was in {sum(g == r['before'] for g, r in zip(got['ask'], K['ask']))};"
          f" with two other things swapped it stays as it was in {sum(g == r['before'] for g, r in zip(got['other'], K['other']))}")
    print("\nT1 alone at 0.05; Holm over T2 to T4. One-sided.")
    a, b, q = res["T1 picture beats words"]
    print(f"  T1 picture beats words: {a} against {b}, p = {q:.2g}: {'holds' if q < .05 else 'fails'}")
    O, alive = sorted((k for k in res if k[:2] != "T1"), key=lambda k: res[k][2]), True
    for i, k in enumerate(O):
        a, b, q = res[k]
        alive = alive and q < .05 / (len(O) - i)
        print(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if alive else 'fails'}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
