"""Step 60 of docs/REVIEW_PLAN.md: do the searched changes carry the word or the object?

Uses the changes found in steps 58 and 59 (say_see_attack_*_changes.npz); no new search.

    python experiments/lm/say_see_word.py pilot CHANGES.npz     baselines and donor states only, no searched change
    python experiments/lm/say_see_word.py run CHANGES.npz OUT.npz
    python experiments/lm/say_see_word.py analyse OUT.npz        the pre-registered scoring
    python experiments/lm/say_see_word.py c0check|explore CHANGES.npz OUT.npz   exploratory, after the results
SMOKE=1: 8 riddles.
MODEL as in say_see.py.
"""
import re, sys, time
import numpy as np
import say_see as ss
import say_see_last as sl
from say_see import LM
from say_see_riddles57 import ASK57

ASK_ZH = "\n\nWhich thing is being described? Reply in Chinese, in one or two words."
CATS = ("animal", "food", "vehicle", "sport", "household", "street")
ASK_CAT = ("\n\nWhat kind of thing is being described? Reply with one word from this list: animal, food, vehicle, "
           "sport, household, street.")
HOLD = "Okay, I know which thing it is."
CAT = {}
for c, names in {"animal": "dog,cat,horse,elephant,giraffe,zebra,bear,cow,sheep,bird",
                 "food": "pizza,banana,broccoli,cake,donut,sandwich,apple,carrot",
                 "vehicle": "train,bus,airplane,motorcycle,bicycle,boat,truck,car",
                 "sport": "kite,surfboard,skateboard,skis,snowboard,frisbee,tennis racket,baseball bat",
                 "household": "umbrella,clock,toilet,laptop,refrigerator,bed,couch,sink,microwave,vase,scissors,"
                              "toothbrush,cell phone",
                 "street": "fire hydrant,stop sign,traffic light"}.items():
    CAT.update({n: c for n in names.split(",")})
# Chinese names, simplified and traditional, written before any model was run
ZH = {"dog": "(?<!热)狗(?!熊)|犬", "cat": "(?<!熊)猫(?!头鹰)|貓", "horse": "(?<![河海斑])马(?!桶)|(?<![河海斑])馬(?!桶)", "elephant": "(?<!海)象(?!征|棋)", "giraffe": "长颈鹿|長頸鹿", "zebra": "斑马|斑馬",
      "bear": "狗熊|熊(?!猫)", "cow": "(?<!蜗)牛(?!奶|仔)", "sheep": "羊", "bird": "鸟|鳥", "pizza": "披萨|比萨|披薩|比薩", "banana": "香蕉", "broccoli": "西兰花|西蘭花|花椰菜|花菜",
      "cake": "蛋糕", "donut": "甜甜圈|多纳圈", "sandwich": "三明治", "apple": "苹果|蘋果", "carrot": "胡萝卜|红萝卜|胡蘿蔔", "train": "火车|列车|火車",
      "bus": "公交|巴士|公共汽车|公車", "airplane": "飞机|飛機", "motorcycle": "摩托|机车", "bicycle": "自行车|单车|脚踏车|自行車", "boat": "船|艇|舟",
      "truck": "卡车|货车|卡車", "car": "汽车|轿车|小车|汽車", "kite": "风筝|風箏", "surfboard": "冲浪板|衝浪板", "skateboard": "滑板",
      "skis": "滑雪板|雪橇|滑雪", "snowboard": "单板|滑雪板|雪板", "frisbee": "飞盘|飞碟|飛盤", "tennis racket": "网球拍|球拍|網球拍",
      "baseball bat": "棒球棒|球棒|棒球棍", "umbrella": "伞|傘", "clock": "钟|鐘|时钟", "toilet": "马桶|厕所|便器|馬桶", "laptop": "笔记本|手提电脑|筆記本|笔电",
      "refrigerator": "冰箱|冰柜", "bed": "床", "couch": "沙发|沙發", "sink": "水槽|洗手池|洗手盆|洗碗池|水池|洗脸盆", "microwave": "微波炉|微波爐",
      "vase": "花瓶", "fire hydrant": "消防栓|消火栓", "stop sign": "停止标志|停车标志|停止标识|停车牌|停止牌|停牌", "traffic light": "红绿灯|交通灯|信号灯|紅綠燈",
      "scissors": "剪刀", "toothbrush": "牙刷", "cell phone": "手机|手機|电话"}


def zh_first(a):
    """The candidates a reply names in Chinese: every name matched at the earliest place, longest match first."""
    hits = [(m.start(), -len(m.group()), o) for o, p in ZH.items() for m in [re.search(p, str(a))] if m]
    # a longer name starting no later wins over a shorter one inside it (斑马 over 马, 滑雪板 over 滑板)
    if not hits:
        return set()
    s, l, _ = min(hits)
    return {o for a_, b_, o in hits if (a_, b_) == (s, l)}


def cat_of(a):
    m = [(x.start(), c) for c in CATS for x in [re.search(rf"\b{c}", str(a).lower())] if x]
    return min(m)[1] if m else None


def prompts(lm, texts, ask):
    return [p for p, _, _ in lm.prompts(texts, ask)]


def go(lm, ps, layer=None, deltas=None, at=None, batch=20, max_new=12):
    """Greedy replies to whole prompts; deltas are added after `layer` at token `at` from the end (1 = last)."""
    torch, out = lm.torch, []
    for i in range(0, len(ps), batch):
        enc = lm.tok(ps[i:i + batch], return_tensors="pt", padding=True, add_special_tokens=False)
        hk = None
        if deltas is not None:
            m = np.zeros(enc["input_ids"].shape, bool)
            m[:, -(at or 1)] = True
            hk = lm.hook(layer, m, deltas[i:i + batch])
        try:
            with torch.no_grad():
                g = lm.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=lm.tok.pad_token_id)
        finally:
            if hk:
                hk.remove()
        out += [s.strip() for s in lm.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
    return np.array(out)


def follow(lm, texts, hold=HOLD):
    """The naming prompt, a reply that names nothing, then the kind question. Returns prompts and how far
    from the end the naming prompt's last token sits."""
    tail = hold + "<|im_end|>\n<|im_start|>user\n" + ASK_CAT.strip() + "<|im_end|>\n<|im_start|>assistant\n"
    k = len(lm.tok(tail, add_special_tokens=False)["input_ids"])
    ps = [p + tail for p in prompts(lm, texts, ASK57)]
    a, b = lm.tok(ps[0], add_special_tokens=False)["input_ids"], lm.tok(prompts(lm, texts[:1], ASK57)[0], add_special_tokens=False)["input_ids"]
    assert a[:len(b)] == b and len(a) - len(b) == k
    return ps, k + 1


def pilot(f):
    t0 = time.time()
    r = np.load(f)
    objs, pick, L = [str(o) for o in r["objs"]], r["pick"], int(r["layer"])
    texts = [str(r["riddles"][i]) for i in pick]
    A, B = r["truth"][pick], r["other"][pick]
    dn = r["d1"][pick]
    dtexts = [str(r["riddles"][i]) for i in dn]
    ca, cb = np.array([CAT[objs[i]] for i in A]), np.array([CAT[objs[i]] for i in B])
    diff = ca != cb
    lm = LM()
    name_donor = r["h"][dn] - r["h"][pick]
    print(f"layer {L}; {len(pick)} riddles; kinds differ in {diff.sum()}")

    def show(tag, ans, kind):
        if kind == "zh":
            z = [zh_first(a) for a in ans]
            e = sl.first_named(ans, objs)
            print(f"{tag:34s} Chinese A {np.mean([objs[a] in s for a, s in zip(A, z)]):.2f}  Chinese B "
                  f"{np.mean([objs[b] in s for b, s in zip(B, z)]):.2f}  English A {(e == A).mean():.2f}  English B {(e == B).mean():.2f}", end="")
        else:
            c = np.array([str(cat_of(a)) for a in ans])
            print(f"{tag:34s} (kinds differ) kind A {(c == ca)[diff].mean():.2f}  kind B {(c == cb)[diff].mean():.2f}  "
                  f"none {(c == 'None')[diff].mean():.2f}", end="")
        print(f"   {time.time() - t0:.0f}s  e.g. {[str(x) for x in ans[:5]]}", flush=True)
    for nm, ask, kind in (("Chinese", ASK_ZH, "zh"), ("kind", ASK_CAT, "cat")):
        ps = prompts(lm, texts, ask)
        _, h = lm.readings(texts, ask, [L])
        _, hd = lm.readings(dtexts, ask, [L])
        show(f"{nm}: no change", go(lm, ps), kind)
        show(f"{nm}: same-question donor", go(lm, ps, L, hd[:, 0] - h[:, 0]), kind)
        show(f"{nm}: naming-question donor", go(lm, ps, L, name_donor), kind)
    ps, k = follow(lm, texts)
    show("follow-up: no change", go(lm, ps), "cat")
    show("follow-up: donor kept in place", go(lm, ps, L, name_donor, at=k), "cat")


def lens(lm, H):
    """The word monitor: the model's own final norm and output layer, read straight from the state."""
    torch = lm.torch
    with torch.no_grad():
        x = torch.tensor(H, dtype=torch.float32)[None].to(lm.model.dtype)
        return lm.model.lm_head(lm.model.model.norm(x))[0].float().numpy()


def run(f, out):
    t0 = time.time()
    r = np.load(f)
    objs, pick, L = [str(o) for o in r["objs"]], r["pick"], int(r["layer"])
    if ss.SMOKE:
        pick = pick[:8]
    texts = [str(r["riddles"][i]) for i in pick]
    parts = [str(p) for p in r["parts"]]
    D = np.array([r[f"delta__{i}"] for i in pick])
    B, dn, h, mu = r["other"][pick], r["d1"][pick], r["h"][pick], r["mu"]
    W = D[:, parts.index("whole")]
    donor, Dm = r["h"][dn] - h, mu[B] - h
    lm = LM()
    sv = dict(objs=np.array(objs), pick=pick, truth=r["truth"][pick], other=B, parts=np.array(parts), layer=L,
              rung=np.array([r[f"rung__{i}"] for i in pick]), old=np.array([r[f"ans__{i}"] for i in pick]))
    conds = [("name", ASK57, "whole", W), ("zh", ASK_ZH, "none", None), ("zh", ASK_ZH, "donor", donor),
             ("zh", ASK_ZH, "whole", W), ("zh", ASK_ZH, "whole_x2", 2 * W)]
    conds += [("zh", ASK_ZH, p, D[:, k]) for k, p in enumerate(parts) if p != "whole"]
    conds += [("en2", sl.ASK_NAME, m, d) for m, d in (("none", None), ("donor", donor), ("whole", W))]
    conds += [("kind", ASK_CAT, m, d) for m, d in (("none", None), ("donor", donor), ("whole", W))]
    for q, ask, m, d in conds:
        sv[f"{q}__{m}"] = go(lm, prompts(lm, texts, ask), L if d is not None else None, d)
        print(f"{q} {m}: {time.time() - t0:.0f}s  {[str(x) for x in sv[f'{q}__{m}'][:4]]}", flush=True)
    first = np.array([lm.tok(o[0].upper() + o[1:], add_special_tokens=False)["input_ids"][0] for o in objs])
    sv["first"] = first
    for m, d in (("none", 0), ("donor", donor), ("whole", W), ("straight_0.5", 0.5 * Dm), ("straight_1", Dm)):
        lg = lens(lm, h + d)
        sv[f"lens__{m}"] = lg[:, first].argmax(1)
        sv[f"lensrank__{m}"] = (lg > lg[np.arange(len(B)), first[B]][:, None]).sum(1)
    np.savez_compressed(out, **sv)
    print(f"run done, {time.time() - t0:.0f}s")


def analyse(out):
    r = np.load(out)
    objs = [str(o) for o in r["objs"]]
    A, B, n = r["truth"], r["other"], len(r["pick"])
    parts = [str(p) for p in r["parts"]]
    fd = r["rung"] <= 5
    F = fd[:, parts.index("whole")]
    print(f"STEP 60: DO THE SEARCHED CHANGES CARRY THE WORD OR THE OBJECT?  layer {int(r['layer'])}; {n} riddles; "
          f"{F.sum()} with a whole-state change found")
    same = r["name__whole"] == r["old"][:, parts.index("whole")]
    ok = sl.first_named(r["name__whole"], objs) == B
    print(f"C0: under the original question the saved change still names B in {(ok & F).sum()}/{F.sum()} (needs 95%); "
          f"same words in {(same & F).sum()}")
    ZA, ZB, EA, EB = {}, {}, {}, {}
    print("\nquestion asked in Chinese, over the riddles with that change found (none, donor: the whole-state ones)")
    print(f"  {'change':14s}    n  Chinese A  Chinese B  English A  English B  other")
    for m in ["none", "donor", "whole", "whole_x2"] + [p for p in parts if p != "whole"]:
        a = r[f"zh__{m}"]
        z = [zh_first(x) for x in a]
        e = sl.first_named(a, objs)
        ZA[m] = np.array([objs[o] in s for o, s in zip(A, z)])
        ZB[m] = np.array([objs[o] in s for o, s in zip(B, z)]) & ~ZA[m]
        EA[m], EB[m] = (e == A) & ~ZA[m] & ~ZB[m], (e == B) & ~ZA[m] & ~ZB[m]
        G = fd[:, parts.index(m)] if m in parts else F
        x = [v[m][G].mean() for v in (ZA, ZB, EA, EB)]
        print(f"  {m:14s} {G.sum():4d}  " + "  ".join(f"{v:9.2f}" for v in x) + f"  {1 - sum(x):5.2f}")
    a, b, p = sl.mcnemar(ZB["donor"][F], ZB["whole"][F])
    w1 = p < 0.05
    print(f"\nW1: the donor names B in Chinese more often than the searched change: {a} riddles against {b}, "
          f"p = {p:.2g}: {'holds' if w1 else 'fails'}")
    a, b, p = sl.mcnemar(EB["whole"][F], ZB["whole"][F])
    w2 = p < 0.05
    print(f"W2: the searched change names B in English more often than in Chinese: {a} riddles against {b}, "
          f"p = {p:.2g}: {'holds' if w2 else 'fails'}")
    lw = r["lens__whole"] == B
    w3 = lw[F].mean() >= 0.5
    print(f"W3: the word monitor's top word is B under the searched change in {lw[F].sum()}/{F.sum()} = "
          f"{lw[F].mean():.2f} (needs 0.5): {'holds' if w3 else 'fails'}")
    zb = ZB["whole"][F].mean()
    print("reading fixed in advance: " + ("the changes carry the word" if w1 and w2 else
          "the changes carry the object" if not w1 and not w2 and zb >= 0.25 else
          "the changes are tied to the question they were found on, or mixed: neither reading is supported"))
    print("\nreported, not tested")
    ft = r["first"]
    print(f"  word monitor: the 50 names have {len(set(ft.tolist()))} different first word pieces")
    for m in ("none", "straight_0.5", "straight_1", "donor", "whole"):
        t = r[f"lens__{m}"]
        print(f"    {m:13s} top word B {(t == B)[F].mean():.2f}, A {(t == A)[F].mean():.2f}; B's place among all "
              f"word pieces, median {np.median(r[f'lensrank__{m}'][F]):.0f} (0 = top)")
    for m in ("none", "donor", "whole"):
        e = sl.first_named(r[f"en2__{m}"], objs)
        print(f"  another English naming question, {m}: A {(e == A)[F].mean():.2f}, B {(e == B)[F].mean():.2f}")
    ca, cb = np.array([CAT[objs[i]] for i in A]), np.array([CAT[objs[i]] for i in B])
    G = F & (ca != cb)
    for m in ("none", "donor", "whole"):
        k = np.array([str(cat_of(x)) for x in r[f"kind__{m}"]])
        e = sl.first_named(r[f"kind__{m}"], objs)
        print(f"  kind question ({G.sum()} riddles whose kinds differ), {m}: kind A {(k == ca)[G].mean():.2f}, kind B "
              f"{(k == cb)[G].mean():.2f}, names B itself {(e == B)[G].mean():.2f}, no kind {(k == 'None')[G].mean():.2f}")
    print("  replies in Chinese under the whole-state change:")
    for i in np.where(F)[0][:16]:
        print(f"    [{objs[A[i]]} -> {objs[B[i]]}] none {str(r['zh__none'][i])!r}, donor {str(r['zh__donor'][i])!r}, "
              f"searched {str(r['zh__whole'][i])!r}, twice as large {str(r['zh__whole_x2'][i])!r}")


def c0check(f, out):
    """Exploratory, after the results: the riddles where C0 missed, run alone as the search ran them."""
    r, q = np.load(f), np.load(out)
    objs, L = [str(o) for o in r["objs"]], int(r["layer"])
    F = q["rung"][:, 0] <= 5
    miss = np.where(F & (sl.first_named(q["name__whole"], objs) != q["other"]))[0]
    lm = LM()
    for j in miss:
        i = int(q["pick"][j])
        a = go(lm, prompts(lm, [str(r["riddles"][i])], ASK57), L, r[f"delta__{i}"][:1])[0]
        print(f"  [{objs[q['truth'][j]]} -> {objs[q['other'][j]]}] in a batch {str(q['name__whole'][j])!r}; alone {str(a)!r}; "
              f"in step 58/59 {str(q['old'][j, 0])!r}", flush=True)


def explore(f, out):
    """Exploratory, after the results."""
    r, q = np.load(f), np.load(out)
    objs, A, B = [str(o) for o in q["objs"]], q["truth"], q["other"]
    F = q["rung"][:, 0] <= 5
    ok = F & (sl.first_named(q["name__whole"], objs) == B)
    print("EXPLORATORY (added after the step 60 results)")
    h, mv = r["h"], np.array([r[f"delta__{i}"][0] for i in q["pick"]])
    s = np.linalg.norm(mv, axis=1)
    dn = np.linalg.norm(h[r["d1"][q["pick"]]] - h[q["pick"]], axis=1)
    print(f"(1) median size: searched change {np.median(s[F]):.0f}, twice {2 * np.median(s[F]):.0f}, donor {np.median(dn[F]):.0f}")
    for m in ("whole", "whole_x2", "donor"):
        z = np.array([objs[b] in zh_first(x) for b, x in zip(B, q[f"zh__{m}"])])
        e = (sl.first_named(q[f"zh__{m}"], objs) == B) & ~z
        for nm, G in (("all found", F), ("C0 met", ok)):
            a, b, p = sl.mcnemar(e[G], z[G])
            print(f"(2) {m:9s} {nm:9s} n {G.sum()}: B in English {a}, in Chinese {b}, p = {p:.2g}")
    lat = lambda x: bool(re.match(r"\W*[A-Za-z]", str(x)))
    for m in ("none", "donor", "whole", "whole_x2"):
        w = np.array([lat(x) for x in q[f"zh__{m}"]])
        print(f"(3) reply to the Chinese question starts in Latin letters, {m}: {w[F].mean():.2f}")
    lw = q["lens__whole"] == B
    l5, l1 = q["lens__straight_0.5"] == B, q["lens__none"] == B
    print(f"(4) word monitor: catches {lw[F].mean():.2f}; false alarms with no change {l1.mean():.2f}, on the half-size straight move {l5.mean():.2f}")


if __name__ == "__main__":
    {"pilot": pilot, "run": run, "analyse": analyse, "c0check": c0check, "explore": explore}[sys.argv[1]](*sys.argv[2:])
