"""Stage 1: does the detector fire on a net that must imagine and stay quiet on one that cannot?

    python -m hyperphantasia.detect.stage1 --seeds 1 2 3 4 5

For every seed, two networks that differ only in an attention mask are trained
on yes/no answers and examined with the same measurements (see ``reader.py``):

1. behaviour       held-out accuracy, including questions three steps apart
2. representation  each letter's rank, decoded from the encoder output at that
                   letter's own tokens, before any question exists
3. causation       exchange the decoded ranks of two letters and ask questions.
                   Do the answers describe the edited order? Are the answers
                   that the edit should leave alone left alone?

The thresholds are those already fixed in ``verdict.py``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from . import mastery, probes, reader
from . import verdict as V
from . import world as W

N = 6
# A net is "trained enough" once it scores what can be scored without combining premises. Below that it
# has not yet learned what needs no imagination, so nothing can be concluded about imagination.
CEILING_SLACK = 0.05
SHUFFLES = 200            # H1 used a single shuffle, which is why it failed; see PREREGISTRATION.md, H1b


def _worlds(seed, count, train_split=False):
    rng = np.random.default_rng(seed)
    o, t, _ = mastery.sample_arrays(rng, count, N, not train_split)
    return rng, o, t


def _mentions(o, t):
    """Mask [B, N, P]: where each letter of the world occurs in the premises."""
    return t[:, None, :reader.P] == o[:, :, None]


def one_premise_ceiling(seed: int = 0, count: int = 200000) -> float:
    """Best possible accuracy on six-letter worlds when each letter is known from one premise only.

    Exact up to sampling: the Bayes rule over everything the last premise of x and the last premise of y
    can say (which side each is on, whether it is the same premise, whether they share a partner)."""
    rng = np.random.default_rng(seed)
    _, t, y = mastery.sample_arrays(rng, count, N, True)
    prem, R, idx = t[:, :reader.P], np.arange(count), np.arange(1, reader.P + 1)

    def look(letter):
        at = ((prem == letter[:, None]) * idx).argmax(1)
        first = (at - 1) % 3 == 0
        op = np.where(first, prem[R, np.minimum(at + 1, reader.P - 1)], prem[R, at - 1])
        partner = np.where(first, prem[R, np.minimum(at + 2, reader.P - 1)], prem[R, np.maximum(at - 2, 0)])
        return (first == (op == W.LT)).astype(int), partner, (at - 1) // 3

    (sx, ax, kx), (sy, ay, ky) = look(t[:, -3]), look(t[:, -2])
    code = (((sx * 2 + sy) * 3 + np.sign(kx - ky) + 1) * 2 + ((ax == t[:, -2]) | (ay == t[:, -3]))) * 2 + (ax == ay)
    n, k = np.bincount(code), np.bincount(code, y)
    return float(np.maximum(k, n - k).sum() / count)


def _letter_features(ctx, men):
    """The one vector the net keeps for each letter: its output at the letter's last mention. [B, N, d]"""
    last = (men * np.arange(1, reader.P + 1)).argmax(-1)
    return np.take_along_axis(ctx, last[..., None], axis=1)


def _surface(o, t):
    """What can be known about a letter without combining premises: its sides, mentions and order."""
    men = _mentions(o, t)
    prem = t[:, :reader.P]
    idx = np.arange(reader.P)
    first = (idx - 1) % 3 == 0
    op = np.where(first, np.roll(prem, -1, 1), np.roll(prem, 1, 1))
    small = (first & (op == W.LT)) | (~first & (op == W.GT))
    s, b = (men & small[:, None]).sum(-1), (men & ~small[:, None]).sum(-1)
    return np.stack([s, b, s - b, s * b, np.where(men, idx, 99).min(-1), np.where(men, idx, 0).max(-1)], -1).astype(float)


def representation(params, cfg, seed, count=4000, shuffles=SHUFFLES):
    _, o, t = _worlds(seed, count)
    men, y = _mentions(o, t), np.tile(np.arange(N), (count, 1))
    untrained = reader.init(cfg, seed + 99)
    split = np.random.default_rng(seed).permutation(count)
    tr, te = split[: count * 3 // 4], split[count * 3 // 4:]   # split by world, never by letter
    out = {}
    feats = {"trained": _letter_features(np.asarray(reader.forward(params, jnp.asarray(t), cfg)[1]), men),
             "untrained": _letter_features(np.asarray(reader.forward(untrained, jnp.asarray(t), cfg)[1]), men),
             "surface": _surface(o, t)}
    rng = np.random.default_rng(seed + 1)
    for name, f in feats.items():
        Xa, Xb, ya, yb = (v.reshape(-1, f.shape[-1]) if v.ndim == 3 else v.ravel() for v in (f[tr], f[te], y[tr], y[te]))
        preds = [probes.fit(Xa, ya, N, seed).predict(Xb), probes.fit_centroids(Xa, ya, N)(Xb)]
        # reading it as a picture: one direction, fitted to rank; line the six letters up along it
        mu = Xa.mean(0)
        w = np.linalg.solve((Xa - mu).T @ (Xa - mu) + 1e-3 * len(Xa) * np.eye(len(mu)), (Xa - mu).T @ (ya - ya.mean()))
        score = ((f[te] - mu) @ w) + 1e-6 * rng.standard_normal(f[te].shape[:2])       # ties broken at random
        preds.append(np.argsort(np.argsort(score, 1), 1).ravel())
        out[name] = float(max((q == yb).mean() for q in preds))      # every contender gets its best reading
        out[name + " by reading"] = [float((q == yb).mean()) for q in preds]
    f = feats["trained"]
    sub = {"rank": probes.fit(f[tr].reshape(-1, f.shape[-1]), y[tr].ravel(), N, seed).subspace()}
    means = f[tr].mean(0)                                      # [N, d] mean vector at each rank
    # many independent shuffles: with two numbers per letter a single one can line up with the real axis by luck
    means_shuffled = np.stack([f[tr][np.arange(len(tr))[:, None], np.argsort(rng.random((len(tr), N)), axis=1)].mean(0)
                               for _ in range(shuffles)])       # [shuffles, N, d]
    return out, sub, means, means_shuffled


def causation(params, cfg, sub, means, means_shuffled, seed, count=1500):
    """Exchange the rank component of two letters at all their tokens, then question the net."""
    rng, o, t = _worlds(seed, count)
    ctx = np.asarray(reader.forward(params, jnp.asarray(t), cfg)[1])
    men = _mentions(o, t)
    i = rng.integers(N, size=count)
    j = np.array([rng.choice([k for k in range(N) if abs(k - a) >= 2]) for a in i])
    B = np.arange(count)
    res = {}
    q, _ = mastery.questions(rng, o, 12)
    at = (q[:, :, 1:3, None] == o[:, None, None, :]).argmax(-1)          # positions of x and y in the order
    swap = lambda p: np.where(p == i[:, None, None], j[:, None, None], np.where(p == j[:, None, None], i[:, None, None], p))
    sw = swap(at)
    before, after = at[..., 0] < at[..., 1], sw[..., 0] < sw[..., 1]
    flips = before != after
    vec = _letter_features(ctx, men)                                     # [B, N, d]: all the net keeps
    diff = (means[j] - means[i]) @ (sub["rank"] @ sub["rank"].T)         # i's rank component becomes j's, and back
    norm = np.linalg.norm(diff, axis=1, keepdims=True)
    unit = lambda d: d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    k = rng.integers(len(means_shuffled), size=count)                    # every world draws its own shuffle
    shuf = means_shuffled[k, j] - means_shuffled[k, i]
    deltas = {"rank": diff, "shuffled": unit(shuf) * norm, "random": unit(rng.normal(size=diff.shape)) * norm,
              "none": 0 * diff}                                          # every control has the edit's own length
    for name, d in deltas.items():
        v = vec.copy()
        v[B, i] += d
        v[B, j] -= d
        r = B[:, None]
        pred = np.asarray(reader.compare(params, jnp.asarray(v[r, at[..., 0]]), jnp.asarray(v[r, at[..., 1]]))).argmax(-1)
        res[name] = {"follows_edit": float((pred == after)[flips].mean()),
                     "spares_rest": float((pred == after)[~flips].mean())}
    return res


def examine(params, cfg, info, seed) -> dict:
    beh = mastery.evaluate(params, cfg, seed=seed + 5000)
    rep, sub, means, ms = representation(params, cfg, seed + 6000, shuffles=SHUFFLES)
    cau = causation(params, cfg, sub, means, ms, seed + 7000)
    out = {"behaviour": beh, "representation": rep, "causation": cau, "steps": info["steps"],
           "ceiling_without_composition": one_premise_ceiling()}
    out["verdict"] = judge(out)
    return out


def judge(r) -> str:
    """The detector's verdict, from the thresholds in ``verdict.py``."""
    b, p, c = r["behaviour"], r["representation"], r["causation"]
    decodable = p["trained"] >= V.DECODE_ABS and p["trained"] - max(p["untrained"], p["surface"]) >= V.DECODE_MARGIN
    causal = (c["rank"]["follows_edit"] >= V.SUBSPACE_OK and
              c["rank"]["follows_edit"] - max(c["random"]["follows_edit"], c["shuffled"]["follows_edit"]) >= V.SUBSPACE_MARGIN)
    if b["deep6"] < V.COMPOSE_OK:
        trained = b["all6"] >= r["ceiling_without_composition"] - CEILING_SLACK
        return "no imagination" if trained and not (decodable and causal) else "undertrained"
    if decodable:
        return "standing scene" if causal else "epiphenomenal"
    return "something else"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--cache", default=".cache/stage1")
    ap.add_argument("--out", default="results/stage1")
    ap.add_argument("--shuffles", type=int, default=SHUFFLES, help="1 reproduces the failed H1 run")
    a = ap.parse_args(argv)
    global SHUFFLES
    SHUFFLES = a.shuffles
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        res = {}
        clock = None
        for arm in ("full", "isolated", "early"):
            cfg = reader.ReaderConfig(mask="isolated" if arm == "isolated" else "full")
            path = Path(a.cache) / f"{arm}_{seed}.pkl"
            if path.exists():
                cfg, params, info = reader.load(path)
            else:
                kw = {"clock": clock} if arm == "isolated" else {"max_steps": 250} if arm == "early" else {}
                params, info = mastery.train(cfg, seed, **kw)
                reader.save(path, cfg, params, info)
            if arm == "full":
                clock = info["schedule"]
            res[arm] = examine(params, cfg, info, seed)
            print(seed, arm, json.dumps(res[arm]), flush=True)
        Path(a.out, f"seed{seed}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
