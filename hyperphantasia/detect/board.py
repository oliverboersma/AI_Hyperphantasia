"""A network that must imagine, and the same network with the one connection cut that imagining needs (JAX, CPU).

Every letter has a tile. The tiles are filled from the premises before any question exists. The answer to "is x left of y?" is then
computed from two things only: x's tile and y's tile. No premise can be looked up again, so a tile has to say where its letter stands.
Nothing tells the network so: it is trained on yes/no answers only. Half of the lessons ask "is x left of y?", half "do at least k letters
stand between x and y?". The second kind never asks for a place, but it cannot be answered from a line that stretches. (Without it the
tiles hold the right order with uneven spacing; RESULTS.md.) The detector asks only the first kind.

``joined=True``   while the tiles are filled, a premise sees all premises and a tile sees all premises: facts can be chained.
``joined=False``  the same weights, sizes and lessons, but a premise sees only itself and a tile sees only the premises that name its
                  letter. So a tile is a function of those one or two facts, and nothing can be chained (tests/test_board.py).
In both, a tile sees itself and not the other tiles.
"""
from __future__ import annotations

import pickle
import time
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from . import world as W
from .subjects import Subject

P = W.MAX_N - 1  # premise slots


@dataclass(frozen=True)
class BoardConfig:
    joined: bool = True
    d: int = 64
    heads: int = 4
    layers: int = 4
    tile: int = 16
    hidden: int = 128


def encode(problems, seed=0):
    """[B, P, 3]: each premise in a slot of its own, the way it was written (letter, sign, letter); PAD if empty. The slots carry no number."""
    rng, out = np.random.default_rng(seed), np.full((len(problems), P, 3), W.PAD, dtype=np.int32)
    for i, p in enumerate(problems):
        for s, prem in zip(rng.permutation(P), p.premises):
            out[i, s] = prem
    return out


def init(cfg, seed=0):
    r = np.random.default_rng(seed)
    n = lambda *s, k=1.0: jnp.asarray(r.normal(size=s) * k / np.sqrt(s[0]), dtype=jnp.float32)
    d = cfg.d
    layer = lambda: dict(q=n(d, d), k=n(d, d), v=n(d, d), o=n(d, d, k=.3), a=n(d, 4 * d), b=n(4 * d, d, k=.3), n1=jnp.ones(d), n2=jnp.ones(d))
    return dict(word=jnp.asarray(r.normal(size=(W.BASE_VOCAB, d)) * .5, dtype=jnp.float32), fact=n(3 * d, d),
                own=jnp.asarray(r.normal(size=(W.LETTERS, d)) * .5, dtype=jnp.float32), layers=[layer() for _ in range(cfg.layers)], n=jnp.ones(d), down=n(d, cfg.tile),
                h1=n(2 * cfg.tile, cfg.hidden), b1=jnp.zeros((W.MAX_N - 1, cfg.hidden)), h2=n(cfg.hidden, cfg.hidden), b2=jnp.zeros(cfg.hidden), out=n(cfg.hidden, 1, k=.1))


def _mul(x, w):
    """x @ w with the leading axes flattened: on the CPU the backward pass is several times faster this way."""
    return (x.reshape(-1, x.shape[-1]) @ w).reshape(*x.shape[:-1], w.shape[-1])


def _norm(x, g):
    return g * x / jnp.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)


def mask(cfg, tokens, letters):
    """[B, T, T]: who may look at whom. The only difference between the two networks."""
    b, tiles = len(tokens), letters.shape[1]
    here = (tokens[:, :, 0] != W.PAD)[:, None]
    facts = here if cfg.joined else here & jnp.eye(P, dtype=bool)
    named = here if cfg.joined else here & ((tokens[:, None, :, 0] == letters[..., None]) | (tokens[:, None, :, 2] == letters[..., None]))
    top = jnp.concatenate([jnp.broadcast_to(facts | jnp.eye(P, dtype=bool), (b, P, P)), jnp.zeros((b, P, tiles), bool)], 2)
    low = jnp.concatenate([jnp.broadcast_to(named, (b, tiles, P)), jnp.broadcast_to(jnp.eye(tiles, dtype=bool), (b, tiles, tiles))], 2)
    return jnp.concatenate([top, low], 1)


def board(p, tokens, cfg, letters=None):
    """[B, 26, tile]: what is known about every letter, before any question. With ``letters`` [B, L], only those tiles."""
    b = len(tokens)
    letters = jnp.broadcast_to(jnp.arange(W.LETTERS), (b, W.LETTERS)) if letters is None else letters
    x = _mul(p["word"][tokens].reshape(b, P, 3 * cfg.d), p["fact"])                       # each premise is one unit: left word, sign, right word
    x = jnp.concatenate([x, p["own"][letters]], 1)
    m = mask(cfg, tokens, letters)
    split = lambda z: z.reshape(b, -1, cfg.heads, cfg.d // cfg.heads).transpose(0, 2, 1, 3)
    for l in p["layers"]:
        h = _norm(x, l["n1"])
        q, k, v = split(_mul(h, l["q"])), split(_mul(h, l["k"])), split(_mul(h, l["v"]))
        a = jnp.where(m[:, None], jnp.einsum("bhid,bhjd->bhij", q, k) / np.sqrt(cfg.d // cfg.heads), -1e9)
        x = x + _mul(jnp.einsum("bhij,bhjd->bhid", jax.nn.softmax(a, -1), v).transpose(0, 2, 1, 3).reshape(b, -1, cfg.d), l["o"])
        x = x + _mul(jax.nn.gelu(_mul(_norm(x, l["n2"]), l["a"])), l["b"])
    return _mul(_norm(x[:, P:], p["n"]), p["down"])


def answer(p, tx, ty, kind=0):
    """Log-odds of yes. kind 0: is x left of y? kind k: do at least k letters stand between them?"""
    h = jax.nn.gelu(_mul(jnp.concatenate([tx, ty], -1), p["h1"]) + p["b1"][kind])
    return _mul(jax.nn.gelu(_mul(h, p["h2"]) + p["b2"]), p["out"])[..., 0]


def train(cfg, steps, seed, sizes=(3, 4, 5, 6, 7), size=256, lr=1e-3, say=print):
    """All questions about each world are asked, so one world gives many answers. Judged on worlds of seven letters and chains of three facts or more, as version 4 of the detector does."""
    p = init(cfg, seed)
    m = v = jax.tree_util.tree_map(jnp.zeros_like, p)
    rng, t0, log = np.random.default_rng(1000 + seed), time.time(), []

    def loss(p, tokens, letters, qx, qy, kind, y):
        t = board(p, tokens, cfg, letters)
        i = jnp.arange(len(t))[:, None]
        z = answer(p, t[i, qx], t[i, qy], kind)
        return (jnp.logaddexp(0, z) - y * z).mean()

    @jax.jit
    def step(p, m, v, k, *b):
        l, g = jax.value_and_grad(loss)(p, *b)
        gn = jnp.sqrt(sum((a ** 2).sum() for a in jax.tree_util.tree_leaves(g)))
        g = jax.tree_util.tree_map(lambda a: a * jnp.minimum(1, 1 / gn), g)
        m = jax.tree_util.tree_map(lambda a, b: .9 * a + .1 * b, m, g)
        v = jax.tree_util.tree_map(lambda a, b: .99 * a + .01 * b * b, v, g)
        r = lr * jnp.minimum(1, k / 200) * jnp.minimum(1, (steps - k) / (.3 * steps) + .02)
        p = jax.tree_util.tree_map(lambda a, b, c: a - r * (b / (1 - .9 ** k)) / (jnp.sqrt(c / (1 - .99 ** k)) + 1e-8), p, m, v)
        return p, m, v, l

    pairs = 21
    for k in range(1, steps + 1):
        B = W.batch(rng, size, sizes)
        L = np.array([p_.order + p_.order[:1] * (W.MAX_N - p_.n) for p_ in B])              # its own letters, from left to right; the order is used for the labels only
        n = np.array([p_.n for p_ in B])[:, None]
        x = rng.integers(0, n, (size, pairs))
        y = (x + rng.integers(1, n, (size, pairs))) % n
        kind = np.where(rng.random((size, pairs)) < .5, 0, rng.integers(1, np.maximum(n - 1, 2), (size, pairs)))
        p, m, v, l = step(p, m, v, k, encode(B, int(rng.integers(2 ** 31))), L, x, y, kind, np.where(kind == 0, x < y, abs(x - y) > kind).astype(np.float32))
        if k % 500 == 0 or k == steps:
            b = held_out(cfg, p)
            log.append(dict(step=k, loss=float(l), **b))
            say(f"  step {k:6d} loss {float(l):.4f} " + " ".join(f"{a} {c:.3f}" for a, c in b.items()) + f"; {time.time() - t0:.0f}s", flush=True)
    return p, log


def held_out(cfg, params, count=2000, seed=77, n=7):
    rng = np.random.default_rng(seed)
    B = [W.sample(rng, n) for _ in range(count)]
    ok = BoardSubject(cfg, params, "").run(B)[0] == W.labels(B)
    c, s = np.array([p.needs_composition() and p.chain() >= 3 for p in B]), np.array([p.adjacent() for p in B])
    return dict(right=float(ok.mean()), stated=float(ok[s].mean()), composed=float(ok[c].mean()))


class BoardSubject(Subject):
    """Sites: layer 0 "scene" is the whole board (before any question); layer 1 "X" and "Y" are the two tiles the question picks up."""

    layers = [0, 1]

    def __init__(self, cfg, params, name):
        self.cfg, self.params, self.name = cfg, params, name
        self._board, self._answer = jax.jit(partial(board, cfg=cfg)), jax.jit(answer)

    def run(self, problems, patch=None, chunk=1000):
        t = np.concatenate([np.asarray(self._board(self.params, encode(problems[i:i + chunk], i))) for i in range(0, len(problems), chunk)])
        q, i = np.array([p.query for p in problems]), np.arange(len(problems))
        put = lambda site, role: site if patch is None or patch.role != role else patch.values.reshape(site.shape) if patch.proj is None else \
            (site + (patch.values.reshape(site.shape) - site) @ patch.proj).astype(np.float32)
        t = put(t, "scene")
        tx, ty = put(t[i, q[:, 0]][:, None], "X"), put(t[i, q[:, 1]][:, None], "Y")
        self.logodds = np.asarray(self._answer(self.params, tx[:, 0], ty[:, 0]))
        return (self.logodds > 0).astype(np.int64), {(0, "scene"): t, (1, "X"): tx, (1, "Y"): ty}


def save(path, cfg, params, log):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(dict(cfg=cfg.__dict__, params=jax.tree_util.tree_map(np.asarray, params), log=log), f)


def load(path):
    with open(path, "rb") as f:
        b = pickle.load(f)
    return BoardConfig(**b["cfg"]), jax.tree_util.tree_map(jnp.asarray, b["params"]), b["log"]
