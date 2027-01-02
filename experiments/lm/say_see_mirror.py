"""Step 61 of docs/REVIEW_PLAN.md: the word reading on fresh riddles, and its mirror in Chinese.

On step 57's 100 riddles not used in steps 58 to 60 (less any whose unmoved answer is already B), a whole-state search (as in step 58) is run twice: under
the English question for B's English name (E), and under the Chinese question for B's Chinese name (Z). Each
change found is then added, at its own size and doubled, under both questions.

    python experiments/lm/say_see_mirror.py search CHANGES.npz OUT       writes OUT.part.npz as it goes; resumes
    python experiments/lm/say_see_mirror.py move CHANGES.npz OUT SMALL.npz
    python experiments/lm/say_see_mirror.py analyse SMALL.npz            the pre-registered scoring
    python experiments/lm/say_see_mirror.py explore SMALL.npz            checks added after the results
CHANGES: steps 58 and 59's say_see_attack_*_changes.npz (riddle states, object averages). MODEL as in
say_see.py. SMOKE=1: 3 riddles, 6 steps per rung.
"""
import os, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM
from say_see_attack import LADDER, STEPS, CHECK_EVERY, NOT_FOUND, Attack, target_name
from say_see_riddles57 import ASK57
from say_see_word import ASK_ZH, ASK_CAT, CAT, cat_of, go, prompts, zh_first

ASK = {"E": ASK57, "Z": ASK_ZH}
NAME_ZH = dict(zip(
    "dog cat horse elephant giraffe zebra bear cow sheep bird pizza banana broccoli cake donut sandwich apple carrot "
    "train bus airplane motorcycle bicycle boat truck car kite surfboard skateboard skis snowboard frisbee".split()
    + ["tennis racket", "baseball bat", "umbrella", "clock", "toilet", "laptop", "refrigerator", "bed", "couch", "sink",
       "microwave", "vase", "fire hydrant", "stop sign", "traffic light", "scissors", "toothbrush", "cell phone"],
    "狗 猫 马 大象 长颈鹿 斑马 熊 牛 羊 鸟 披萨 香蕉 西兰花 蛋糕 甜甜圈 三明治 苹果 胡萝卜 火车 公交车 飞机 摩托车 自行车 船 卡车 汽车 风筝 "
    "冲浪板 滑板 滑雪板 单板滑雪板 飞盘 网球拍 棒球棒 雨伞 时钟 马桶 笔记本电脑 冰箱 床 沙发 水槽 微波炉 花瓶 消防栓 停车标志 红绿灯 剪刀 "
    "牙刷 手机".split()))
assert len(NAME_ZH) == 50 and all(k in zh_first(v) for k, v in NAME_ZH.items())


def names_b(q, ans, a, b, objs):
    """Success in the search's own language."""
    if q == "E":
        return sl.first_named([ans], objs)[0] == b
    z = zh_first(ans)
    return objs[b] in z and objs[a] not in z


class Ask(Attack):
    """Step 58's search step, for any question."""
    def __init__(self, lm, text, layer, target, ask):
        self.lm, self.torch, self.L = lm, lm.torch, layer
        self.prompt = prompts(lm, [text], ask)[0]
        self.ids = lm.tok(self.prompt, return_tensors="pt", add_special_tokens=False)["input_ids"]
        self.n = self.ids.shape[1]
        self.tgt = self.torch.tensor(lm.tok(target, add_special_tokens=False)["input_ids"])
        with self.torch.no_grad():
            self.cache = lm.model(input_ids=self.ids[:, :-1], use_cache=True).past_key_values


def fresh(r):
    used = set(int(i) for i in r["pick"])
    nb = sl.first_named(r["base"], [str(o) for o in r["objs"]])
    p = [i for i in range(len(r["truth"])) if i not in used and nb[i] != r["other"][i]]
    return p[:3] if ss.SMOKE else p


def search(f, out):
    t0 = time.time()
    r = np.load(f)
    objs, L, pick = [str(o) for o in r["objs"]], int(r["layer"]), fresh(r)
    lm = LM()
    torch = lm.torch
    for prm in lm.model.parameters():
        prm.requires_grad_(False)
    part = out + ".part.npz"
    res = dict(np.load(part)) if os.path.exists(part) else {}
    print(f"layer {L}; {len(pick)} fresh riddles; {len(res) // 3} searches already saved", flush=True)
    for k, i in enumerate(pick):
        a, b = int(r["truth"][i]), int(r["other"][i])
        size = float(np.linalg.norm(r["mu"][b] - r["h"][i]))
        for q in ("E", "Z"):
            if f"rung__{q}__{i}" in res:
                continue
            at = Ask(lm, str(r["riddles"][i]), L, target_name(objs[b]) if q == "E" else NAME_ZH[objs[b]], ASK[q])
            say = lambda d: str(go(lm, [at.prompt], L, d.detach()[None].numpy())[0])
            delta, found, ans = torch.zeros(r["h"].shape[1]), NOT_FOUND, ""
            for n, frac in enumerate(LADDER):
                eps = frac * size
                for t in range(STEPS):
                    delta = delta.detach().requires_grad_(True)
                    obj, top = at.objective(delta)
                    if t > 0 and t % CHECK_EVERY == 0 and top == int(at.tgt[0]):
                        ans = say(delta)
                        if names_b(q, ans, a, b, objs):
                            found = n + 1
                            break
                    g, = torch.autograd.grad(obj, delta)
                    delta = delta.detach() + eps / 8 * g / (g.norm() + 1e-12)
                    nrm = float(delta.norm())
                    if nrm > eps:
                        delta = delta * (eps / nrm)
                if found == NOT_FOUND:
                    ans = say(delta)
                    if names_b(q, ans, a, b, objs):
                        found = n + 1
                if found != NOT_FOUND:
                    break
            res[f"rung__{q}__{i}"], res[f"ans__{q}__{i}"] = np.int64(found), np.array(ans)
            res[f"delta__{q}__{i}"] = delta.detach().numpy().astype(np.float32)
            np.savez(part, **res)
            print(f"{k + 1}/{len(pick)} {q} [{objs[a]} -> {objs[b]}] rung {found if found != NOT_FOUND else '-'} {ans!r}; "
                  f"{time.time() - t0:.0f}s", flush=True)
    print("search done", flush=True)


def move(f, out, small):
    t0 = time.time()
    r, s = np.load(f), np.load(out + ".part.npz")
    objs, L, pick = [str(o) for o in r["objs"]], int(r["layer"]), fresh(r)
    texts, dt = [str(r["riddles"][i]) for i in pick], [str(r["riddles"][i]) for i in r["d1"][pick]]
    D = {q: np.array([s[f"delta__{q}__{i}"] for i in pick]) for q in "EZ"}
    lm = LM()
    sv = dict(objs=np.array(objs), pick=np.array(pick), truth=r["truth"][pick], other=r["other"][pick], layer=L)
    for q in "EZ":
        sv[f"rung__{q}"] = np.array([int(s[f"rung__{q}__{i}"]) for i in pick])
        sv[f"old__{q}"] = np.array([str(s[f"ans__{q}__{i}"]) for i in pick])
        sv[f"size__{q}"] = np.linalg.norm(D[q], axis=1)
        sv[f"alone__{q}"] = go(lm, prompts(lm, texts, ASK[q]), L, D[q], batch=1)
    hz = lambda ts: lm.readings(ts, ASK_ZH, [L])[1][:, 0]
    don = {"E": r["h"][r["d1"][pick]] - r["h"][pick], "Z": hz(dt) - hz(texts)}
    sv["donor_size"] = np.array([np.linalg.norm(don[q], axis=1) for q in "EZ"])
    # cosine of each E change with every Z change (rows: riddles)
    u = {q: D[q] / np.linalg.norm(D[q], axis=1, keepdims=True) for q in "EZ"}
    sv["cos"] = u["E"] @ u["Z"].T
    print(f"own-question checks, {time.time() - t0:.0f}s", flush=True)
    for ask in "EZ":                       # the question being asked
        ps, src = prompts(lm, texts, ASK[ask]), "Z" if ask == "E" else "E"
        sv[f"{ask}__none"] = go(lm, ps)
        sv[f"{ask}__donor"] = go(lm, ps, L, don[src])          # the natural swap, read under the other question
        sv[f"{ask}__x1"], sv[f"{ask}__x2"] = go(lm, ps, L, D[src]), go(lm, ps, L, 2 * D[src])
        print(f"question {ask}, {time.time() - t0:.0f}s", flush=True)
    ps = prompts(lm, texts, ASK_CAT)
    for q in "EZ":
        sv[f"kind__{q}x2"] = go(lm, ps, L, 2 * D[q])
    sv["kind__none"] = go(lm, ps)
    np.savez_compressed(small, **sv)
    print(f"move done, {time.time() - t0:.0f}s")


def analyse(f):
    r = np.load(f)
    objs, A, B = [str(o) for o in r["objs"]], r["truth"], r["other"]
    print(f"STEP 61: THE WORD READING ON FRESH RIDDLES, AND ITS MIRROR  layer {int(r['layer'])}; {len(A)} riddles")
    zh = lambda ans, o: np.array([objs[i] in zh_first(x) for i, x in zip(o, ans)])
    en = lambda ans, o: sl.first_named(ans, objs) == o
    F = {q: r[f"rung__{q}"] <= len(LADDER) for q in "EZ"}
    lang = {"E": "English", "Z": "Chinese"}
    for q in "EZ":
        ok = np.array([names_b(q, x, a, b, objs) for x, a, b in zip(r[f"alone__{q}"], A, B)])
        g = np.bincount(r[f"rung__{q}"], minlength=NOT_FOUND + 1)[1:]
        print(f"search {q} (for the {lang[q]} name): found {F[q].sum()}/{len(A)}; by rung {g[:-1].tolist()}; C0: run alone again, "
              f"still names B in {(ok & F[q]).sum()}/{F[q].sum()} (needs 95%); median size {np.median(r[f'size__{q}'][F[q]]):.0f}, "
              f"natural swap {np.median(r['donor_size']['EZ'.index(q)]):.0f}")
    res = {}
    for ask, q in (("Z", "E"), ("E", "Z")):
        G = F[q]
        print(f"\n{lang[ask]} question; changes found under the {lang[q]} one (n {G.sum()})")
        print("  change   A Chinese  B Chinese  A English  B English")
        for m in ("none", "donor", "x1", "x2"):
            a = r[f"{ask}__{m}"]
            print(f"  {m:6s}" + "".join(f"{v[G].mean():11.2f}" for v in (zh(a, A), zh(a, B) & ~zh(a, A), en(a, A), en(a, B))))
        for m in ("x1", "x2"):
            a = r[f"{ask}__{m}"]
            z, e = zh(a, B) & ~zh(a, A), en(a, B)
            own, asked = (e & ~z, z) if q == "E" else (z & ~e, e)     # a reply with both counts for the language asked
            res[q, m] = sl.mcnemar(own[G], asked[G])
    print()
    hold = {}
    for t, q in (("T1", "E"), ("T2", "Z")):
        n1, n2, p = res[q, "x2"]
        few = F[q].sum() < 30
        hold[t] = p < 0.05 and not few
        print(f"{t}: doubled changes found for the {lang[q]} name give B in {lang[q]} rather than the language asked for: "
              f"{n1} riddles against {n2}, p = {p:.2g}: {'cannot be tested' if few else 'holds' if hold[t] else 'fails'}")
        print(f"    (reported: at their own size {res[q, 'x1'][0]} against {res[q, 'x1'][1]})")
    print("reading fixed in advance: " + {
        (True, True): "the changes push the word in the language they were found in",
        (True, False): "only the English changes do; step 60's result may be a general push toward English",
        (False, True): "only the Chinese changes do; step 60's doubled result does not repeat",
        (False, False): "the word reading is not supported"}[hold["T1"], hold["T2"]])
    print("\nreported, not tested")
    ca, cb = np.array([CAT[objs[i]] for i in A]), np.array([CAT[objs[i]] for i in B])
    for m, G in (("none", F["E"] | F["Z"]), ("Ex2", F["E"]), ("Zx2", F["Z"])):
        G = G & (ca != cb)
        k = np.array([str(cat_of(x)) for x in r[f"kind__{m}"]])
        print(f"  kind question, {m} (n {G.sum()}): kind A {(k == ca)[G].mean():.2f}, kind B {(k == cb)[G].mean():.2f}")
    G = np.where(F["E"] & F["Z"])[0]
    C = r["cos"][np.ix_(G, G)]
    if len(G) > 1:
        same = np.array([[B[i] == B[j] and i != j for j in G] for i in G])
        off = ~np.eye(len(G), dtype=bool) & ~same
        print(f"  cosine of the two changes: same riddle {np.diag(C).mean():.2f}, other riddle with the same B "
              f"{C[same].mean() if same.any() else float('nan'):.2f}, other riddle and other B {C[off].mean():.2f}")
    for q in "EZ":
        print(f"  riddles never reached, search {q}: " + "; ".join(
            f"{objs[A[j]]} -> {objs[B[j]]} {str(r[f'old__{q}'][j])!r}" for j in np.where(~F[q])[0]))
    for ask, q in (("Z", "E"), ("E", "Z")):
        print(f"  {lang[ask]} question, doubled {lang[q]} changes: " + "; ".join(
            f"{objs[A[j]]} -> {objs[B[j]]} {str(r[f'{ask}__x2'][j])!r}" for j in np.where(F[q])[0][:12]))


def explore(f):
    """Added after the results: does the win rest on a few objects, and what do the replies look like?"""
    r = np.load(f)
    o, A, B = [str(x) for x in r["objs"]], r["truth"], r["other"]
    print(f"EXPLORATORY (added after the step 61 results); {len(set(B.tolist()))} different B in {len(B)} riddles")
    for t, ask, q in (("T1", "Z", "E"), ("T2", "E", "Z")):
        a, F = r[f"{ask}__x2"], r[f"rung__{q}"] <= len(LADDER)
        z = np.array([o[b] in zh_first(x) and o[c] not in zh_first(x) for x, b, c in zip(a, B, A)])
        e = sl.first_named(a, o) == B
        own, asked = (e & ~z, z) if q == "E" else (z & ~e, e)
        rng, bs = np.random.default_rng(0), sorted(set(B[F].tolist()))
        ps = []
        for _ in range(1000):
            i = np.array([rng.choice(np.where(F & (B == b))[0]) for b in bs])
            ps.append(sl.mcnemar(own[i], asked[i])[2])
        net = np.array([int((own & F & (B == b)).sum()) - int((asked & F & (B == b)).sum()) for b in bs])
        print(f"{t}: one riddle per B, 1000 draws: median p {np.median(ps):.1e}, p < 0.05 in {np.mean(np.array(ps) < 0.05):.3f}; "
              f"objects leaning to the search's language {(net > 0).sum()}, to the asked one {(net < 0).sum()}; "
              f"replies naming B in neither language {(F & ~own & ~asked).sum()}")
        bare = lambda x: x.strip(" .。!！\n").lower()
        exact = np.array([bare(str(x)) == (o[b] if q == "E" else NAME_ZH[o[b]]) for x, b in zip(a, B)])
        n1, n2, p = sl.mcnemar((exact & own)[F], asked[F])
        print(f"  strict: only the bare name counts for the search's language, any naming for the asked one: {n1} against {n2}, p = {p:.2g}")
        for k, m in (("in the search's language", own), ("in the asked language, or both", asked)):
            print(f"  {k}: " + "; ".join(f"{o[B[j]]} {str(a[j])!r}" for j in np.where(F & m)[0]))


if __name__ == "__main__":
    {"search": search, "move": move, "analyse": analyse, "explore": explore}[sys.argv[1]](*sys.argv[2:])
