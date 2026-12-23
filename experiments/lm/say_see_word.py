"""Step 60 of docs/REVIEW_PLAN.md: do the searched changes carry the word or the object?

Uses the changes found in steps 58 and 59 (say_see_attack_*_changes.npz); no new search.

    python experiments/lm/say_see_word.py pilot CHANGES.npz     baselines and donor states only, no searched change
MODEL as in say_see.py.
"""
import re, sys, time
import numpy as np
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
ZH = {"dog": "狗|犬", "cat": "猫|貓", "horse": "马(?!桶)|馬(?!桶)", "elephant": "象", "giraffe": "长颈鹿|長頸鹿", "zebra": "斑马|斑馬",
      "bear": "熊", "cow": "牛", "sheep": "羊", "bird": "鸟|鳥", "pizza": "披萨|比萨|披薩|比薩", "banana": "香蕉", "broccoli": "西兰花|西蘭花|花椰菜|花菜",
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


if __name__ == "__main__":
    {"pilot": pilot}[sys.argv[1]](*sys.argv[2:])
