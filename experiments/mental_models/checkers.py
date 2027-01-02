"""Step 68 of docs/REVIEW_PLAN.md: train Phi-4-mini to check its drawing against the facts and mend it; then test it against the words and picture pupils of step 67.

    python checkers.py train OUT STEPS [SEED]      resumes from its last kept step
    python checkers.py write OUT WAY SET [SEED]    WAY is check, words or picture; SET is practice, main, day or plant (SEED: other puzzles for main, used by the repeat)
    python checkers.py gate OUT                    no model: did the training take
    python checkers.py score OUT                   no model
Files as in pupils.py: OUT.WAY.pt (the add-on), OUT.WAY.SET.jsonl (replies). Replies are greedy.
"""
import json, os, random, re, sys, time

import numpy as np

import puzzles, pupils
from check_lessons import fits, lesson, show, spoil
from lessons import names, read
from path_score import cp, paired
from path_test import load
from pupils import KINDS, LR, WARM, BATCH, KEEP, Pupil, answer, day, factscore

pupils.ROOM = 1200                         # for all three pupils
WAYS, ROOM_TOKENS, WRITE, SMOKE = ("check", "words", "picture"), 800, 16, bool(os.environ.get("SMOKE"))


def sets(name, seed=6801):
    P = dict(practice=lambda: puzzles.draw(6701, (6,), 8), main=lambda: puzzles.draw(int(seed), (12,), 160), day=lambda: day(6802, 40))[name]()
    return P[:4] if SMOKE else P


def own():
    """GB of memory this program holds itself (the weights, read from disk, not counted)."""
    return next(int(l.split()[1]) / 1e6 for l in open("/proc/self/status") if l.startswith("RssAnon"))


def encode(tok, ask, L):
    """Token ids and labels. Tokens that touch the puzzle or a planted wrong row are not learned."""
    t, spans, at = ask, [], len(ask)
    for x, learned in L:
        spans.append((at, at + len(x), learned))
        at += len(x)
        t += x
    t += "<|end|>"
    e = tok(t, add_special_tokens=False, return_offsets_mapping=True)
    y = [-100 if a < len(ask) or any(not k and a < v and b > u for u, v, k in spans) else i for i, (a, b) in zip(e["input_ids"], e["offset_mapping"])]
    return e["input_ids"], y


def train(out, steps, seed=68):
    os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "16"                         # else memory grows with every new lesson length until the machine stalls; losses are the same
    import ctypes, torch
    trim = ctypes.CDLL("libc.so.6").malloc_trim
    steps, seed, f, ck = int(steps), int(seed), f"{out}.check.pt", f"{out}.check.keep.pt"
    P = puzzles.draw(6700, (5, 6, 7), 320)                                       # the training puzzles of step 67, in the same order
    u = Pupil(seed=seed)
    par = [q for q in u.m.parameters() if q.requires_grad]
    opt, at, t0, L = torch.optim.AdamW(par, lr=LR, weight_decay=0.0), 0, time.time(), []
    if os.path.exists(ck):
        k = torch.load(ck)
        u.put(k["addon"]), opt.load_state_dict(k["opt"])
        at = k["step"]
        print(f"check: going on from step {at}", flush=True)
    for s in range(at, steps):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, (s + 1) / WARM)
        B = sorted((encode(u.tok, u.chat(P[i]["text"]), lesson(P[i], random.Random(68000 + i))[0]) for i in range(s * BATCH, (s + 1) * BATCH)), key=lambda b: len(b[0]))
        E = [[]]                                                                 # small groups of lessons of about the same length, to stay within memory
        for b in B:
            if E[-1] and len(b[0]) * (len(E[-1]) + 1) > ROOM_TOKENS:
                E.append([])
            E[-1].append(b)
        total, loss = sum(sum(y != -100 for y in b[1][1:]) for b in B), 0.0
        for g in E:
            n = max(len(b[0]) for b in g)
            pad = lambda v, z: torch.tensor([b + [z] * (n - len(b)) for b in v])
            x, m, y = pad([b[0] for b in g], u.tok.pad_token_id), pad([[1] * len(b[0]) for b in g], 0), pad([b[1] for b in g], -100)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                z = u.m(input_ids=x, attention_mask=m).logits
            l = torch.nn.functional.cross_entropy(z[:, :-1].float().flatten(0, 1), y[:, 1:].flatten(), ignore_index=-100, reduction="sum") / total
            l.backward()
            loss += l.item()
            del z, l
            trim(0)                                                              # hand freed memory back
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step(), opt.zero_grad()
        L.append(loss)
        if (s + 1) % 10 == 0 or s + 1 == steps:
            print(f"check step {s + 1}/{steps}: loss {np.mean(L):.4f}; {time.time() - t0:.0f}s; {own():.1f} GB", flush=True)
            L = []
        if (s + 1) % KEEP == 0 or s + 1 == steps:
            torch.save(dict(addon=u.addon(), opt=opt.state_dict(), step=s + 1), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    torch.save(u.addon(half=True), f)


# "far left" in the lessons; the pupils reword this on day puzzles, so any wording up to the colon counts
ROW = re.compile(r"^Row ([12])( again| one last time)?, ([a-z]+) as [^:\n]*: ([^\n]*)", re.M)
SAYS = re.compile(r"Row ([12]) (fits|is wrong)\.")


def items(s):
    return [re.sub(r"^\d+\s+", "", x.strip()) for x in s.split(",")]


def follow(t):
    """What happened in a reply: for each of the two rows, the list of its drawings and what the pupil said about each (None: not checked)."""
    H = {1: [], 2: []}
    for l in t.split("\n"):
        m = ROW.match(l)
        if m:
            H[int(m[1])].append([items(m[4]), None])
        elif SAYS.match(l):
            for k, v in SAYS.findall(l):
                if H[int(k)] and H[int(k)][-1][1] is None:
                    H[int(k)][-1][1] = v == "fits"
    return H


def first(r):
    """The answer that the first two rows show, or None."""
    H, p = follow(r["reply"]), r["p"]
    if not H[1] or not H[2] or any(x not in H[k][0][0] for k in H for x in (p["a"], p["b"])):
        return None
    return read(H[1][0][0], H[2][0][0], p["a"], p["b"])


def plants(out):
    """Up to 100 replies whose first two rows are true: one of the two, picked by chance, is spoiled as in the lessons, and the reply is cut after the rows."""
    rng, J = random.Random(6803), []
    T = load(out + ".check.main.jsonl")
    for r in rng.sample(T, len(T)):
        p, M = r["p"], [m for m in ROW.finditer(r["reply"])][:2]
        if [m[1] for m in M] != ["1", "2"] or any(not fits(p, items(m[4])) or m[4].strip() != show(items(m[4])) for m in M):
            continue
        k = rng.randrange(2)
        s = r["reply"][:M[k].start(4)] + show(spoil(p, items(M[k][4]), rng)) + r["reply"][M[k].end(4):M[1].end()] if k == 0 else r["reply"][:M[1].start(4)] + show(spoil(p, items(M[1][4]), rng))
        J.append(dict(id=f"plant-{r['i']}", i=r["i"], p=p, start=s + "\n", bad=k + 1))
        if len(J) == 100:
            break
    return J


def write(out, way, name, seed=6801):
    f = f"{out}.{way}.{name}.jsonl"
    J = plants(out) if name == "plant" else [dict(id=f"{way}-{i}", way=way, i=i, p=p) for i, p in enumerate(sets(name, seed))]
    have = {r["id"] for r in load(f)}
    G = [J[i:i + WRITE] for i in range(0, len(J), WRITE)]
    if all(j["id"] in have for j in J):
        return
    u, t0 = Pupil(addon=f"{out}.{way}.pt", merge=True), time.time()
    for k, b in enumerate(G):
        if all(j["id"] in have for j in b):
            continue
        R, c, S = u.write([j["p"]["text"] for j in b], [j.get("start", "") for j in b])
        with open(f, "a") as h:
            h.write("".join(json.dumps({**j, "reply": r, "tokens": z, "chance": s}) + "\n" for j, r, z, s in zip(b, R, c, S)))
        print(f"{way} {name} batch {k + 1}/{len(G)}: right {sum(answer(r) == j['p']['key'] for r, j in zip(R, b))}/{len(b)}, longest {max(c)}; {time.time() - t0:.0f}s", flush=True)


def gate(out):
    v = factscore(load(out + ".check.practice.jsonl"))
    print(f"facts the right way round on practice: check {v:.0%}", file=sys.stderr)
    print("took" if v >= .9 else "more")


def caught(r):
    """It says that the spoiled row is wrong, and that the other one fits."""
    for l in r["reply"].split("\n"):
        v = dict(SAYS.findall(l))
        if v:
            return v.get(str(r["bad"])) == "is wrong" and v.get(str(3 - r["bad"])) == "fits"
    return False


def score(out):
    from scipy.stats import binomtest
    res = {}
    for name in ("main", "day"):
        T = {w: sorted(load(f"{out}.{w}.{name}.jsonl"), key=lambda r: r["i"]) for w in WAYS}
        if not all(T.values()):
            continue
        key = np.array([r["p"]["key"] for r in T["check"]])
        assert all([r["p"]["text"] for r in T[w]] == [r["p"]["text"] for r in T["check"]] for w in WAYS)
        ok = {w: np.array([answer(r["reply"]) == r["p"]["key"] for r in T[w]]) for w in WAYS}
        print(f"\n{name}: {len(key)} puzzles with {T['check'][0]['p']['n']} things; always giving one answer scores 0.33")
        print(f"  {'':9s}{'right':>19s}" + "".join(f"{k:>12s}" for k in KINDS) + f"{'no answer':>11s}{'facts right':>13s}{'sure':>7s}{'tokens':>8s}")
        for w in WAYS:
            lo, hi = cp(ok[w].sum(), len(key))
            print(f"  {w:9s}{ok[w].mean():7.2f} [{lo:.2f},{hi:.2f}]" + "".join(f"{ok[w][key == k].mean():12.2f}" for k in KINDS)
                  + f"{np.mean([answer(r['reply']) is None for r in T[w]]):11.2f}{factscore(T[w]):13.2f}{np.mean([max(r['chance']) for r in T[w] if r['chance']]):7.2f}{np.median([r['tokens'] for r in T[w]]):8.0f}")
        f1 = np.array([first(r) == r["p"]["key"] for r in T["check"]])
        print(f"  check: its first two rows show the right answer in {f1.mean():.2f}, its final answer is right in {ok['check'].mean():.2f}")
        H = [(r["p"], follow(r["reply"])) for r in T["check"]]
        for d in range(3):
            D = [(fits(p, h[k][d][0]), h[k][d][1]) for p, h in H for k in (1, 2) if len(h[k]) > d]
            t, b = [s for v, s in D if v], [s for v, s in D if not v]
            print(f"  drawing {d + 1}: {len(D)} rows, {len(t)} true; called wrong: {sum(s is False for s in t)} true ones and {sum(s is False for s in b)} of the {len(b)} bad ones; not checked: {sum(s is None for _, s in D)}")
        last = [(all(fits(p, h[k][-1][0]) for k in (1, 2)) if h[1] and h[2] else False) for p, h in H]
        clean = np.array([bool(h[1] and h[2]) and all(h[k][-1][1] is True for k in (1, 2)) for p, h in H])
        print(f"  the last two rows are both true in {sum(last)}/{len(last)}; last check clean in {clean.sum()}: right {ok['check'][clean].mean() if clean.any() else float('nan'):.2f}, not clean in {(~clean).sum()}: right {ok['check'][~clean].mean() if (~clean).any() else float('nan'):.2f}")
        if name == "main":
            res["C1 check beats words"] = paired(ok["check"], ok["words"])
            res["C2 the final answer beats the first drawing"] = paired(ok["check"], f1)
            res["C4 check beats picture"] = paired(ok["check"], ok["picture"])
    S = load(out + ".check.plant.jsonl")
    if S:
        c = sum(map(caught, S))
        res["C3 it finds the spoiled row"] = (c, len(S) - c, binomtest(c, len(S), .5, "greater").pvalue)
        print(f"\nspoiled rows, {len(S)}: finds the right one in {c}; final answer right in {sum(answer(r['reply']) == r['p']['key'] for r in S)}")
    print("\nC1 alone at 0.05; Holm over C2 to C4. One-sided.")
    a, b, q = res["C1 check beats words"]
    print(f"  C1 check beats words: {a} against {b}, p = {q:.2g}: {'holds' if q < .05 else 'fails'}")
    O, alive = sorted((k for k in res if k[:2] != "C1"), key=lambda k: res[k][2]), True
    for i, k in enumerate(O):
        a, b, q = res[k]
        alive = alive and q < .05 / (len(O) - i)
        print(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if alive else 'fails'}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
