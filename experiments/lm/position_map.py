"""Step 19 of docs/REVIEW_PLAN.md: where does the language model keep a person's position?

Name-swap pairs. A base puzzle and a source puzzle show the same premises in the same order, except
that two people, x and z, at ranks a and b (|a - b| >= 2), trade places. Every name used is a single
token both at the start of a line and after a space, so the two prompts have the same tokens except
where x or z is named in the premises. The question is about x and is the same in both:
  report     "Is x in position k?", k = a or b at random
  behaviour  "Is x to the left of y?", y ranked strictly between a and b
so the right answer differs between base and source. Both questions start "Question: Is x", so
everything up to and including x's token in the question is the same for the two.

Patch the residual stream (the output of decoder layer L) from the source run into the base run, at
one group of positions:
  premises  every token of the four premise lines
  x         x's token in the question
  last      the final token, which predicts the answer
The share of the base-to-source difference the patch carries:
  F = mean over pairs of s * (l_patched - l_base) / mean over pairs of s * (l_source - l_base)
with l = log P(yes) - log P(no) and s = +1 if the source's answer is yes, -1 if no. F = 1: the patch
carries the whole difference; F = 0: none. 95% intervals from resampling pairs.

    python experiments/lm/position_map.py run PAIRS OUT.npz
    python experiments/lm/position_map.py check          (all positions patched must give the source)
    python experiments/lm/position_map.py analyse OUT.npz
MODEL as in rowtask.py; the default here is Phi-4-mini-instruct.
"""

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MODEL", "microsoft/Phi-4-mini-instruct")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rowtask as T  # noqa: E402

GROUPS = ["premises", "x", "last"]
KINDS = ["report", "behaviour"]
BATCH = 8


def single_token_names(tok):
    return [n for n in T.NAMES if len(tok.encode(n, add_special_tokens=False)) == 1
            and len(tok.encode(" " + n, add_special_tokens=False)) == 1]


def make_pairs(rng, n, names):
    out = []
    while len(out) < n:
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(i) for i in rng.permutation(T.N - 1)]
        a, b = (int(v) for v in rng.choice(T.N, 2, replace=False))
        if abs(a - b) < 2:
            continue
        x, z = order[a], order[b]
        src = list(order)
        src[a], src[b] = z, x
        kind = KINDS[len(out) % 2]
        if kind == "report":
            k = int(rng.choice([a, b]))
            q, ans_b, ans_s = T.report_q(x, k), int(a == k), int(b == k)
        else:
            c = int(rng.integers(min(a, b) + 1, max(a, b)))
            q, ans_b, ans_s = T.behaviour_q(x, order[c]), int(a < c), int(b < c)
        out.append(dict(kind=kind, base=T.text(T.Puzzle(order, shown), q),
                        src=T.text(T.Puzzle(src, shown), q), x=x, a=a, b=b, ans_b=ans_b, ans_s=ans_s))
    return out


def chat(tok, content):
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                   add_generation_prompt=True)


def sites(tok, content, x):
    """Token ids and the positions of each group, for one prompt (no padding)."""
    text = chat(tok, content)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    off, c0 = enc["offset_mapping"], text.index(content)
    lines = content.split("\n")
    start = c0 + len(lines[0]) + 1
    end = start + sum(len(s) + 1 for s in lines[1:T.N]) - 1
    q = c0 + content.index("Question: Is ") + len("Question: Is ")
    assert content[q - c0:q - c0 + len(x)] == x
    pos = {"premises": [i for i, (s, e) in enumerate(off) if s < end and e > start],
           "x": [i for i, (s, e) in enumerate(off) if s < q + len(x) and e > q],
           "last": [len(off) - 1]}
    assert len(pos["x"]) == 1, pos["x"]
    return enc["input_ids"], pos


class Patcher:
    def __init__(self, m):
        self.m, self.torch = m, m.torch
        self.layers = m.model.model.layers
        n = len(self.layers)
        self.which = sorted(set(range(0, n, 4)) | {n - 1})

    def score(self, logits):
        lp = self.torch.log_softmax(logits.float(), -1)
        ly = self.torch.logsumexp(lp[:, self.m.yes], -1)
        ln = self.torch.logsumexp(lp[:, self.m.no], -1)
        return (ly - ln).numpy()

    def forward(self, enc, hooks=()):
        handles = [self.layers[L].register_forward_hook(f) for L, f in hooks]
        try:
            with self.torch.no_grad():
                return self.score(self.m.model(**enc, logits_to_keep=1).logits[:, -1])
        finally:
            for h in handles:
                h.remove()

    def record(self, enc):
        store = {}

        def rec(L):
            def f(mod, inp, out):
                store[L] = (out[0] if isinstance(out, tuple) else out).detach().clone()
            return f
        score = self.forward(enc, [(L, rec(L)) for L in self.which])
        return score, store

    @staticmethod
    def patch(store, L, rows, cols):
        def f(mod, inp, out):
            h = (out[0] if isinstance(out, tuple) else out).clone()
            h[rows, cols] = store[L][rows, cols].to(h.dtype)
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return f

    def batch(self, items, groups=GROUPS):
        tok, torch = self.m.tok, self.torch
        base, src = [sites(tok, it["base"], it["x"]) for it in items], [sites(tok, it["src"], it["x"]) for it in items]
        for (ib, pb), (is_, ps) in zip(base, src):
            assert len(ib) == len(is_) and pb == ps
            diff = [i for i, (u, v) in enumerate(zip(ib, is_)) if u != v]
            assert diff and set(diff) <= set(pb["premises"]), diff
        width = max(len(ib) for ib, _ in base)
        enc_b = tok([chat(tok, it["base"]) for it in items], return_tensors="pt", padding=True,
                    add_special_tokens=False)
        enc_s = tok([chat(tok, it["src"]) for it in items], return_tensors="pt", padding=True,
                    add_special_tokens=False)
        assert enc_b["input_ids"].shape[1] == width == enc_s["input_ids"].shape[1]
        l_s, store = self.record(enc_s)
        l_b = self.forward(enc_b)
        out = np.zeros((len(self.which), len(groups), len(items)))
        for gi, g in enumerate(groups):
            rows, cols = [], []
            for r, (ib, pb) in enumerate(base):
                pad = width - len(ib)
                ps_ = range(len(ib)) if g == "all" else pb[g]
                rows += [r] * len(ps_)
                cols += [pad + p for p in ps_]
            rows, cols = torch.tensor(rows), torch.tensor(cols)
            for li, L in enumerate(self.which):
                out[li, gi] = self.forward(enc_b, [(L, self.patch(store, L, rows, cols))])
        return l_b, l_s, out


def run(n, path):
    m = T.Model()
    P = Patcher(m)
    names = single_token_names(m.tok)
    items = make_pairs(np.random.default_rng(19), n, names)
    lb, ls, lp, t0 = [], [], [], time.time()
    ck = path + ".ck.npz"  # checkpoint after every batch; pairs are seeded, so a resumed run is the same
    if os.path.exists(ck):
        c = np.load(ck)
        lb, ls, lp = [c["lb"]], [c["ls"]], [c["lp"]]
        print(f"resuming from {len(c['lb'])} pairs", flush=True)
    for i in range(sum(len(b) for b in lb), n, BATCH):
        b, s, p = P.batch(items[i:i + BATCH])
        lb.append(b), ls.append(s), lp.append(p)
        tmp = path + ".ck.tmp.npz"
        np.savez(tmp, lb=np.concatenate(lb), ls=np.concatenate(ls), lp=np.concatenate(lp, axis=-1))
        os.replace(tmp, ck)
        print(f"{i + len(b)} of {n} pairs, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, model=T.MODEL, names=np.array(names), layers=np.array(P.which), groups=np.array(GROUPS),
             kind=np.array([it["kind"] for it in items]), a=np.array([it["a"] for it in items]),
             b=np.array([it["b"] for it in items]), ans_b=np.array([it["ans_b"] for it in items]),
             ans_s=np.array([it["ans_s"] for it in items]), l_base=np.concatenate(lb),
             l_src=np.concatenate(ls), l_patched=np.concatenate(lp, axis=-1))


def check():
    """Patching every position at a layer must give the source's score; prints time per batch."""
    m = T.Model()
    P = Patcher(m)
    items = make_pairs(np.random.default_rng(1919), BATCH, single_token_names(m.tok))
    t0 = time.time()
    lb, ls, lp = P.batch(items, groups=["all"])
    print(f"one batch of {BATCH} pairs, {len(P.which)} layers, one group: {time.time() - t0:.0f}s")
    print("max |patched(all) - source| per layer:", np.abs(lp[:, 0] - ls[None]).max(-1).round(3))
    print("max |source - base|:", np.abs(ls - lb).max().round(3))


def share(num, den, rng, draws=2000):
    idx = rng.integers(0, len(num), (draws, len(num)))
    boot = num[idx].mean(1) / den[idx].mean(1)
    return num.mean() / den.mean(), np.percentile(boot, [2.5, 97.5])


def analyse(path):
    f = np.load(path, allow_pickle=True)
    layers, groups = list(f["layers"]), list(f["groups"])
    sgn = np.where(f["ans_s"] == 1, 1.0, -1.0)
    rng = np.random.default_rng(0)
    print(f"model {f['model']}, {len(sgn)} pairs, names {list(f['names'])}")
    for k in KINDS:
        m = f["kind"] == k
        tot = sgn[m] * (f["l_src"][m] - f["l_base"][m])
        idx = rng.integers(0, m.sum(), (2000, m.sum()))
        lo, hi = np.percentile(tot[idx].mean(1), [2.5, 97.5])
        print(f"\n=== {k} ({m.sum()} pairs): source minus base, signed: mean {tot.mean():.2f} "
              f"[{lo:.2f}, {hi:.2f}]; positive on {(tot > 0).mean():.2f}; "
              f"base right {((f['l_base'][m] > 0) == (f['ans_b'][m] == 1)).mean():.2f}, "
              f"source right {((f['l_src'][m] > 0) == (f['ans_s'][m] == 1)).mean():.2f}")
        print("  layer " + "".join(f"{g:>22}" for g in groups))
        for li, L in enumerate(layers):
            cells = []
            for gi in range(len(groups)):
                num = sgn[m] * (f["l_patched"][li, gi][m] - f["l_base"][m])
                v, (lo, hi) = share(num, tot, rng)
                cells.append(f"{v:6.2f} [{lo:5.2f}, {hi:5.2f}]")
            print(f"  {L:>5} " + "".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3])
    elif sys.argv[1] == "check":
        check()
    else:
        analyse(sys.argv[2])
