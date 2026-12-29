"""Step 69 of docs/REVIEW_PLAN.md: can the pupil of step 68 learn to mend its own mistakes?

    python own.py check                  no model: the lessons and the planted mistakes are what they should be
    python own.py draw OUT WAY SET       first drawings of the check pupil of step 68, or the picture pupil of step 67; SET is a (12 things) or b (the lessons)
    python own.py mend OUT               part A: the check pupil goes on from its own, a planted and the picture pupil's wrong row
    python own.py gate OUT               no model: does part A allow part B
    python own.py train OUT WAY STEPS    WAY is own, planted or words; resumes from its last kept step
    python own.py test OUT WAY           300 new puzzles with 12 things
    python own.py score OUT              no model
"""
import json, os, random, re, sys, time
from collections import Counter

import numpy as np

import checkers, puzzles, pupils
from check_lessons import at, fits, good, lesson, mend, show
from checkers import ROOM_TOKENS, ROW, encode, first, follow, items, own as gb
from lessons import before, head, names, pull, read, said, words
from path_score import cp, paired
from path_test import load
from pupils import BATCH, KEEP, KINDS, LR, WARM, Pupil, answer, factscore

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = dict(check=HERE + "/results68/phi.check.pt", picture=HERE + "/results67/phi.picture.pt", words=HERE + "/results67/phi.words.pt")
START, WAYS, WRITE, STEPS, SMOKE = dict(own="check", planted="check", words="words"), ("own", "planted", "words"), 16, 120, bool(os.environ.get("SMOKE"))


def sets(name):
    P = dict(a=lambda: puzzles.draw(6901, (12,), 67)[:200], b=lambda: puzzles.draw(6902, (10, 11), 160), test=lambda: puzzles.draw(6903, (12,), 100))[name]()
    return P[:dict(a=16, b=32, test=4)[name]] if SMOKE else P


def two(p, t):
    """The first two rows, or None if there are not two complete ones."""
    M = [m for m in ROW.finditer(t)][:2]
    if [m[1] for m in M] != ["1", "2"] or any(m[2] for m in M) or t[M[1].end():M[1].end() + 1] != "\n":
        return None
    return [items(m[4]) for m in M]


def size(p, q):
    """Asked-about things missing, other things missing, facts that two present things break."""
    out, ask = set(names(p)) - set(q), {p["a"], p["b"]}
    return len(out & ask), len(out - ask), sum(x in q and y in q and not good(q, x, y) for x, y in p["facts"])


def like(p, bad, x, rng, tries=3000):
    """A planted row of the same size of mistake as the wrong row `bad`: the mended row, spoiled by chance."""
    base, (a, o, b), best = mend(p, bad, x), size(p, bad), None
    ask = [p["a"], p["b"]]
    for _ in range(tries):
        gone = set(rng.sample(ask, a)) | set(rng.sample([y for y in base if y not in ask], o))
        q = [y for y in base if y not in gone]
        for _ in range(rng.randint(1, 5) if b else 0):
            y = q.pop(rng.randrange(len(q)))
            q.insert(rng.randrange(len(q) + 1), y)
        d = abs(size(p, q)[2] - b)
        if q != bad and not fits(p, q) and (best is None or d < best[0]):
            best = d, q
            if d == 0:
                break
    if best is None:                                                             # a row of another size would spoil the comparison, so stop
        raise ValueError(f"no planted row found for {bad}")
    return best[1]


def label(p, k, more=""): return f"\nRow {k + 1}{more}, {(p['a'], p['b'])[k]} as far left as it can go: "


def taught(p, R):
    """The lesson for two given first rows, as (text, learned) pieces: check them, mend the wrong ones by the rule, check again, answer. Wrong rows are shown, not learned."""
    ask, F, R, out, todo, more = (p["a"], p["b"]), said(p), list(R), [(head(p), True)], [0, 1], ""
    while todo:
        for k in todo:
            if more:
                R[k] = mend(p, R[k], ask[k])
            out += [(label(p, k, more), True), (show(R[k]), fits(p, R[k]))]
        out.append(("\nCheck " + " and ".join(f"row {k + 1}" for k in todo) + ":", True))
        for x, y in F:
            out.append((f"\n{x} < {y}: " + ", ".join(f"{at(R[k], x)}<{at(R[k], y)} {'ok' if good(R[k], x, y) else 'no'}" for k in todo), True))
        out.append(("\n" + " ".join(f"Row {k + 1} {'fits' if fits(p, R[k]) else 'is wrong'}." for k in todo), True))
        todo, more = [k for k in todo if not fits(p, R[k])], " again"
    side = lambda q: f"the {ask[0]} is {'left' if q.index(ask[0]) < q.index(ask[1]) else 'right'} of the {ask[1]}"
    assert read(*R, *ask) == p["key"]
    return out + [(f"\nIn row 1 {side(R[0])}. In row 2 {side(R[1])}.\nAnswer: {p['key']}", True)]


def lessons(out, way):
    """(puzzle, pieces) in training order."""
    P = sets("b")
    if way == "words":
        return [(p, [(words(p, random.Random(69000 + i)), True)]) for i, p in enumerate(P)]
    D, L = {r["i"]: r["reply"] for r in load(f"{out}.check.b.jsonl")}, []
    for i, p in enumerate(P):
        rng, ask = random.Random(69000 + i), (p["a"], p["b"])
        R = two(p, D[i]) or [pull(p, x, rng) for x in ask]                       # no two complete rows: true ones, for both pupils
        if read(*(r if fits(p, r) else mend(p, r, x) for r, x in zip(R, ask)), *ask) != p["key"]:
            R = [mend(p, r, x) if fits(p, r) else r for r, x in zip(R, ask)]     # a true row that is not as far left as it can go hides a "can't tell": put it right, for both pupils
        if way == "planted":
            R = [r if fits(p, r) else like(p, r, x, rng) for r, x in zip(R, ask)]
        L.append((p, taught(p, R)))
    return L


def go(u, f, J, room):
    """Greedy replies in fixed batches, so that a resumed run gives the same ones."""
    pupils.ROOM, have, t0, G = room, {r["id"] for r in load(f)}, time.time(), [J[i:i + WRITE] for i in range(0, len(J), WRITE)]
    for k, b in enumerate(G):
        if all(j["id"] in have for j in b):
            continue
        R, c, S = u.write([j["p"]["text"] for j in b], [j.get("start", "") for j in b])
        with open(f, "a") as h:
            h.write("".join(json.dumps({**j, "reply": r, "tokens": z, "chance": s}) + "\n" for j, r, z, s in zip(b, R, c, S)))
        print(f"{os.path.basename(f)} batch {k + 1}/{len(G)}: longest {max(c)}; {time.time() - t0:.0f}s; {gb():.1f} GB", flush=True)


def jobs(P, way): return [dict(id=f"{way}-{i}", i=i, p=p) for i, p in enumerate(P)]


def draw(out, way, name):
    go(Pupil(addon=OLD[way], merge=True), f"{out}.{way}.{name}.jsonl", jobs(sets(name), way), 210)


def cases(out):
    """Part A: up to 100 puzzles where the check pupil drew a wrong row. The other row is true and the same in all three."""
    C, G, J, rng = load(out + ".check.a.jsonl"), {r["i"]: r["reply"] for r in load(out + ".picture.a.jsonl")}, [], random.Random(6904)
    picked = 0
    for r in sorted(C, key=lambda r: r["i"]):
        p, ask, R = r["p"], (r["p"]["a"], r["p"]["b"]), two(r["p"], r["reply"])
        bad = [k for k in (0, 1) if R and not fits(p, R[k])]
        if not bad or picked == 100:
            continue
        picked += 1
        k = rng.choice(bad)
        T, Q = [q if fits(p, q) else mend(p, q, x) for q, x in zip(R, ask)], {1: None, 2: None}
        for m in list(pupils.ROW.finditer(G[r["i"]]))[:2]:
            Q[int(m[1])] = items(m[3])
        O, h = Q[k + 1], r["reply"][:re.search(r"(?:^|\n)Row 1", r["reply"]).start()]
        W = dict(own=R[k], planted=like(p, R[k], ask[k], rng))
        if O and not fits(p, O) and O != R[k]:
            W["other"] = O
        for w, q in W.items():
            Z = [q if j == k else T[j] for j in (0, 1)]
            J.append(dict(id=f"{w}-{r['i']}", i=r["i"], p=p, bad=k + 1, whose=w, start=h + "".join(label(p, j) + show(Z[j]) for j in (0, 1)) + "\n"))
    return J


def mending(out):
    go(Pupil(addon=OLD["check"], merge=True), out + ".mend.jsonl", cases(out), 1000)


def fate(p, D):
    """What happened to a wrong row when it was drawn again: D is its list of drawings from follow()."""
    return "not drawn again" if len(D) < 2 else "mended" if fits(p, D[1][0]) else "copied" if D[1][0] == D[0][0] else "changed, still wrong"


FATES = ("mended", "copied", "changed, still wrong", "not drawn again")


def holm(res):
    ans, alive = {}, True
    for i, k in enumerate(sorted(res, key=lambda k: res[k][2])):
        alive = alive and res[k][2] < .05 / (len(res) - i)
        ans[k] = alive
    return ans


def part_a(out, say=print):
    F = {w: {} for w in ("own", "planted", "other")}
    S, seen = {w: [] for w in F}, Counter()
    for r in load(out + ".mend.jsonl"):
        D = follow(r["start"] + r["reply"])[r["bad"]]
        F[r["whose"]][r["i"]] = fate(r["p"], D)
        seen[r["whose"]] += D[0][1] is False
        S[r["whose"]].append(size(r["p"], D[0][0]))
    say("part A: wrong rows on the same puzzles, drawn again by the pupil of step 68")
    for w in F:
        c, n = Counter(F[w].values()), len(F[w])
        say(f"  {w:8s}{n:4d}: " + ", ".join(f"{k} {c[k]} ({c[k] / max(n, 1):.0%})" for k in FATES) + f"; called wrong {seen[w]}; missing {np.mean([a + o for a, o, b in S[w]] or [0]):.2f}, broken {np.mean([b for *_, b in S[w]] or [0]):.2f} on average")
    res = {}
    for k, w in (("A1 planted mended more than own", "planted"), ("A2 the other pupil's mended more than own", "other")):
        I = sorted(set(F[w]) & set(F["own"]))
        res[k] = paired(*(np.array([F[z][i] == "mended" for i in I]) for z in (w, "own")))
    ok = holm(res)
    for k, (a, b, q) in res.items():
        say(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if ok[k] else 'fails'}")
    return ok


def gate(out):
    print("go" if next(v for k, v in part_a(out, lambda *a: None).items() if k[:2] == "A1") else "stop")


def loss_of(u, x, m, y, total, torch, piece=256):
    """The summed loss divided by total, with its backward pass. The words' scores are worked out in pieces, to save memory; the result is the same."""
    core = u.m.base_model.model
    with torch.autocast("cpu", dtype=torch.bfloat16):
        h = core.model(input_ids=x, attention_mask=m).last_hidden_state
    H, Y, l = h.detach().requires_grad_(), y[:, 1:], 0.0
    I = (Y != -100).nonzero()
    for J in I.split(piece):
        with torch.autocast("cpu", dtype=torch.bfloat16):
            z = core.lm_head(H[J[:, 0], J[:, 1]])
        q = torch.nn.functional.cross_entropy(z.float(), Y[J[:, 0], J[:, 1]], reduction="sum") / total
        q.backward()
        l += q.item()
    h.backward(H.grad)
    return l


def train(out, way, steps=STEPS):
    os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "16"
    import ctypes, torch
    trim, steps, f, ck = ctypes.CDLL("libc.so.6").malloc_trim, int(steps), f"{out}.{way}.pt", f"{out}.{way}.keep.pt"
    T, u = lessons(out, way), Pupil(seed=69, addon=OLD[START[way]])
    assert len(T) >= steps * BATCH
    par = [q for q in u.m.parameters() if q.requires_grad]
    opt, s0, t0, L = torch.optim.AdamW(par, lr=LR, weight_decay=0.0), 0, time.time(), []
    if os.path.exists(ck):
        k = torch.load(ck)
        u.put(k["addon"]), opt.load_state_dict(k["opt"])
        s0 = k["step"]
        print(f"{way}: going on from step {s0}", flush=True)
    for s in range(s0, steps):
        for g in opt.param_groups:
            g["lr"] = LR * min(1, (s + 1) / WARM)
        B = sorted((encode(u.tok, u.chat(p["text"]), l) for p, l in T[s * BATCH:(s + 1) * BATCH]), key=lambda b: len(b[0]))
        E = [[]]
        for b in B:
            if E[-1] and len(b[0]) * (len(E[-1]) + 1) > ROOM_TOKENS:
                E.append([])
            E[-1].append(b)
        total, loss = sum(sum(y != -100 for y in b[1][1:]) for b in B), 0.0
        for g in E:
            n = max(len(b[0]) for b in g)
            pad = lambda v, z: torch.tensor([b + [z] * (n - len(b)) for b in v])
            loss += loss_of(u, pad([b[0] for b in g], u.tok.pad_token_id), pad([[1] * len(b[0]) for b in g], 0), pad([b[1] for b in g], -100), total, torch)
            trim(0)
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step(), opt.zero_grad()
        L.append(loss)
        if (s + 1) % 10 == 0 or s + 1 == steps:
            print(f"{way} step {s + 1}/{steps}: loss {np.mean(L):.4f}; longest lesson {n} tokens; {time.time() - t0:.0f}s; {gb():.1f} GB", flush=True)
            L = []
        if (s + 1) % KEEP == 0 or s + 1 == steps:
            torch.save(dict(addon=u.addon(), opt=opt.state_dict(), step=s + 1), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
    torch.save(u.addon(half=True), f)


def test(out, way):
    go(Pupil(addon=f"{out}.{way}.pt", merge=True), f"{out}.{way}.test.jsonl", jobs(sets("test"), way), 1200)


def swapped(A, B, n=20000):
    """Is the share mended higher for A than for B? A and B hold (wrong first rows, of those mended) per puzzle; the two pupils' results are swapped puzzle by puzzle, by chance. One-sided."""
    rate = lambda X: X[..., 1].sum(-1) / np.maximum(X[..., 0].sum(-1), 1)
    seen, g, c = rate(A) - rate(B), np.random.default_rng(6905), 0
    for _ in range(n // 1000):
        s = g.integers(0, 2, (1000, len(A)))[..., None]
        c += (rate(np.where(s, A, B)) - rate(np.where(s, B, A)) >= seen - 1e-12).sum()
    return rate(A), rate(B), (c + 1) / (n + 1)


def part_b(out):
    T = {w: sorted(load(f"{out}.{w}.test.jsonl"), key=lambda r: r["i"]) for w in WAYS}
    key = np.array([r["p"]["key"] for r in T["own"]])
    assert all([r["p"]["text"] for r in T[w]] == [r["p"]["text"] for r in T["own"]] for w in WAYS)
    ok, M = {w: np.array([answer(r["reply"]) == r["p"]["key"] for r in T[w]]) for w in WAYS}, {}
    print(f"\npart B: {len(key)} puzzles with 12 things; always giving one answer scores 0.33")
    print(f"  {'':9s}{'right':>19s}" + "".join(f"{k:>12s}" for k in KINDS) + f"{'no answer':>11s}{'facts right':>13s}{'sure':>7s}{'tokens':>8s}")
    for w in WAYS:
        lo, hi = cp(ok[w].sum(), len(key))
        print(f"  {w:9s}{ok[w].mean():7.2f} [{lo:.2f},{hi:.2f}]" + "".join(f"{ok[w][key == k].mean():12.2f}" for k in KINDS)
              + f"{np.mean([answer(r['reply']) is None for r in T[w]]):11.2f}{factscore(T[w]):13.2f}{np.mean([max(r['chance']) for r in T[w] if r['chance']]):7.2f}{np.median([r['tokens'] for r in T[w]]):8.0f}")
    for w in ("own", "planted"):
        H = [(r["p"], follow(r["reply"])) for r in T[w]]
        D = [(p, h[k]) for p, h in H for k in (1, 2) if h[k]]
        bad = [(p, d) for p, d in D if not fits(p, d[0][0])]
        c = Counter(fate(p, d) for p, d in bad)
        M[w] = np.array([[sum(bool(h[k]) and not fits(p, h[k][0][0]) for k in (1, 2)), sum(bool(h[k]) and not fits(p, h[k][0][0]) and fate(p, h[k]) == "mended" for k in (1, 2))] for p, h in H])
        clean = np.array([bool(h[1] and h[2]) and all(h[k][-1][1] is True for k in (1, 2)) for p, h in H])
        end = sum(bool(h[1] and h[2]) and all(fits(p, h[k][-1][0]) for k in (1, 2)) for p, h in H)
        print(f"  {w}: first rows {len(D)}, true {len(D) - len(bad)}; called wrong: {sum(d[0][1] is False for p, d in bad)} of {len(bad)} wrong ones, {sum(d[0][1] is False for p, d in D if fits(p, d[0][0]))} true ones")
        print("    its wrong first rows, drawn again: " + ", ".join(f"{k} {c[k]} ({c[k] / max(len(bad), 1):.0%})" for k in FATES) + f"; both rows true at the end in {end}/{len(H)}")
        print(f"    last check clean in {clean.sum()}: right {ok[w][clean].mean() if clean.any() else float('nan'):.2f}; not clean: right {ok[w][~clean].mean() if (~clean).any() else float('nan'):.2f}")
    a, b, q = swapped(M["own"], M["planted"])
    f = [first(r) for r in T["own"]]
    sh, F = np.array([x is not None for x in f]), np.array([x == k for x, k in zip(f, key)])
    print(f"  own: the first two rows show an answer in {sh.sum()}: right in {F[sh].mean():.2f}, the final one in {ok['own'][sh].mean():.2f}; they show none in {(~sh).sum()}: the final one is right in {ok['own'][~sh].mean() if (~sh).any() else float('nan'):.2f}")
    print("\nB1 alone at 0.05; Holm over B2 to B4. One-sided.")
    print(f"  B1 own mends more of its own mistakes than planted does: {a:.0%} against {b:.0%}, p = {q:.2g}: {'holds' if q < .05 else 'fails'}")
    res = {"B2 own beats planted": paired(ok["own"], ok["planted"]), "B3 own beats words": paired(ok["own"], ok["words"]), "B4 the final answer beats the first drawing, where that shows one": paired(ok["own"][sh], F[sh])}
    h = holm(res)
    for k, (a, b, q) in res.items():
        print(f"  {k}: {a} against {b}, p = {q:.2g}: {'holds' if h[k] else 'fails'}")


def score(out):
    part_a(out)
    if all(load(f"{out}.{w}.test.jsonl") for w in WAYS):
        part_b(out)


def check():
    n = same = 0
    for i, p in enumerate(puzzles.draw(6990, (6, 9, 11), 40)):                   # with the same first rows and no second mistake, the lesson is step 68's, word for word
        L, _ = lesson(p, random.Random(i), again=0)
        t = "".join(x for x, _ in L)
        n, same = n + 1, same + (taught(p, two(p, t)) == L)
    print(f"lessons identical to step 68's for the same first rows: {same}/{n}")
    T = load(HERE + "/results68/phi.check.main.jsonl")
    rng, d, m, exact, wrong, k = random.Random(1), Counter(), 0, 0, 0, 0
    for r in T[:240]:
        p, R = r["p"], two(r["p"], r["reply"])
        for q, x in zip(R or [], (p["a"], p["b"])):
            if fits(p, q):
                continue
            k += 1
            z = like(p, q, x, rng)
            wrong += not fits(p, z) and z != q
            exact += size(p, z) == size(p, q)
            m += fits(p, mend(p, z, x)) and fits(p, mend(p, q, x))
    print(f"planted rows for {k} real wrong ones of step 68: wrong and different {wrong}, same size exactly {exact}, both kinds mended by the rule {m}")
    old = {p["text"] for s, z, c in ((6700, (5, 6, 7), 320), (6701, (6,), 8), (6702, (6, 8, 10, 12), 12), (6703, (12,), 80), (6801, (12,), 160), (6999, (8,), 6), (6999, (10,), 6), (6999, (11,), 6)) for p in puzzles.draw(s, z, c)}
    old |= {r["p"]["text"] for f in ("67/phi.words", "68/phi.check") for r in load(f"{HERE}/results{f}.day.jsonl")}
    S = {k: [p["text"] for p in sets(k)] for k in ("a", "b", "test")}
    print("puzzles:", {k: len(v) for k, v in S.items()}, "; seen before or in two sets:", sum(t in old for v in S.values() for t in v) + sum(map(len, S.values())) - len({t for v in S.values() for t in v}))


if __name__ == "__main__":
    dict(globals(), mend=mending)[sys.argv[1]](*sys.argv[2:])
