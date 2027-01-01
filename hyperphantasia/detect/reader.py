"""A network that must imagine, and a twin that cannot.

An encoder reads the premises and then commits to one vector per letter: its
output at the last place that letter occurs. No question exists yet.
The answer to "is x left of y?" is computed by a small comparator from x's
vector and y's vector and nothing else. Whatever the net knows about the order
has to be in those vectors before it is asked.

* ``mask="full"``      premises may see each other, so the encoder can put them
                       together.
* ``mask="isolated"``  the same network, data, schedule and number of steps,
                       but no premise can see another. A letter's vector then
                       depends only on the premises that mention it. For two
                       interior letters three or more steps apart those premises
                       are disjoint and say nothing about which comes first, so
                       accuracy there cannot exceed chance however long it is
                       trained.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import nets
from . import world as W

P = 1 + W.MAX_PREMISE_TOKENS


@dataclass(frozen=True)
class ReaderConfig:
    mask: str = "full"
    d: int = 64
    heads: int = 4
    enc_layers: int = 4
    coords: int = 2          # how many numbers the net may keep per letter


def init(cfg: ReaderConfig, seed: int):
    k = jax.random.split(jax.random.PRNGKey(seed), 6)
    ln = lambda: (jnp.ones(cfg.d), jnp.zeros(cfg.d))
    return {"tok": jax.random.normal(k[0], (W.BASE_VOCAB, cfg.d)) * 0.5,
            "pos": jax.random.normal(k[1], (P, cfg.d)) * 0.5,
            "enc": [nets._block_params(x, cfg.d) for x in jax.random.split(k[2], cfg.enc_layers)],
            "lnp": ln(), "proj": nets._dense(k[5], cfg.d, cfg.coords), "c1": nets._dense(k[3], 2 * cfg.coords, 2 * cfg.d), "cb": jnp.zeros(2 * cfg.d),
            "c2": nets._dense(k[4], 2 * cfg.d, 2)}


def _enc_bias(cfg, ok):
    eye = np.eye(P, dtype=bool)
    if cfg.mask == "full":
        allow = np.ones((P, P), dtype=bool)
    else:
        g = np.concatenate([[-1], np.arange(P - 1) // 3])
        allow = g[:, None] == g[None, :]
    return jnp.where((jnp.asarray(allow)[None] & ok[:, None, :]) | jnp.asarray(eye)[None], 0.0, -1e9)


def encode(params, prem, cfg):
    h = params["tok"][prem] + params["pos"][None]
    bias = _enc_bias(cfg, prem != W.PAD)
    for bp in params["enc"]:
        h = nets._block(bp, h, bias, cfg.heads)
    return h


def letter_vectors(ctx, prem, letters):
    """[B, Q, d]: the encoder output at the last place each asked-about letter occurs."""
    m = prem[:, None, :] == letters[:, :, None]
    last = jnp.argmax(m * jnp.arange(1, P + 1), axis=-1)
    return jnp.take_along_axis(ctx, last[..., None], axis=1)


def place(params, ctx):
    """Squeeze encoder outputs to the few coordinates that survive until the question."""
    h = nets._ln(ctx, params["lnp"]) @ params["proj"]
    return h / jnp.sqrt((h ** 2).mean(-1, keepdims=True) + 1)          # bounded, so precision is limited too


def compare(params, vx, vy):
    return jax.nn.gelu(jnp.concatenate([vx, vy], -1) @ params["c1"] + params["cb"]) @ params["c2"]


@partial(jax.jit, static_argnames=("cfg",))
def forward(params, tokens, cfg):
    """tokens [B, P + 4] ending in "? x y =" -> (logits, encoder output)."""
    prem = tokens[:, :P]
    ctx = place(params, encode(params, prem, cfg))
    v = letter_vectors(ctx, prem, tokens[:, P + 1:P + 3])
    return compare(params, v[:, 0], v[:, 1]), ctx


def _loss(params, prem, q, y, cfg):
    ctx = place(params, encode(params, prem, cfg))
    logits = compare(params, letter_vectors(ctx, prem, q[..., 1]), letter_vectors(ctx, prem, q[..., 2]))
    return -jnp.take_along_axis(jax.nn.log_softmax(logits), y[..., None], axis=-1).mean()


@partial(jax.jit, static_argnames=("cfg",))
def step(params, opt, prem, q, y, lr, cfg):
    loss, g = jax.value_and_grad(_loss)(params, prem, q, y, cfg)
    params, opt = nets.adam(params, opt, g, lr)
    return params, opt, loss


def save(path, cfg, params, info):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"cfg": cfg.__dict__, "params": jax.tree_util.tree_map(np.asarray, params), "info": info}, f)


def load(path):
    with open(path, "rb") as f:
        b = pickle.load(f)
    return ReaderConfig(**b["cfg"]), jax.tree_util.tree_map(jnp.asarray, b["params"]), b["info"]
