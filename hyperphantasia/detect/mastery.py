"""Mastery curriculum: add a letter only once the current size has been mastered.

The original schedule (``nets.train``) raised the world size on a clock. This
one raises it when held-out accuracy on unstated pairs of the current size
passes ``ADVANCE``. Only yes/no answers are trained; the order is never
supervised.

Worlds are split by a hash of their order: one order in ten is never trained
on, and every accuracy reported here is measured on those.
"""

from __future__ import annotations

import time

import jax
import jax.numpy as jnp
import numpy as np

from . import nets, reader
from . import world as W

# 0.95 was tried first and trapped a net at five letters: looking for a shared neighbour plus spotting
# the two ends already scores about 0.91 there, so nothing pushed it to compose. Six letters does.
ADVANCE = 0.90
# Only 650 two-letter worlds exist, so a net memorises the training ones and stalls near 0.92 on the
# rest. That size is there to teach look-up, so it only has to be mostly right.
ADVANCE_2 = 0.88
_P = np.array([1, 31, 961, 29791, 923521, 28629151, 887503681], dtype=np.int64)
L = 1 + W.MAX_PREMISE_TOKENS + 4


def held_out(orders: np.ndarray) -> np.ndarray:
    """[B, n] letter orders -> True for the 10% of worlds reserved for evaluation."""
    h = ((orders + 1) * _P[: orders.shape[1]]).sum(1)
    return (h * 2654435761 % 4294967296) % 10 == 0


def sample_arrays(rng, size: int, n: int, heldout: bool, min_gap: int = 1, interior: bool = False,
                  max_gap: int = 99):
    """Vectorised worlds: (orders [B,n], tokens [B,L], labels [B])."""
    want, parts = size, []
    while want > 0:
        o = np.argsort(rng.random((want * (12 if heldout else 2) + 16, W.LETTERS)), axis=1)[:, :n]
        parts.append(o[held_out(o) == heldout][:want])
        want -= len(parts[-1])
    o = np.concatenate(parts)
    lo, hi = (1, n - 1) if interior else (0, n)
    pairs = [(i, j) for i in range(lo, hi) for j in range(lo, hi) if min_gap <= abs(i - j) <= max_gap]
    q = np.array(pairs)[rng.integers(len(pairs), size=size)]
    B = np.arange(size)
    perm = np.argsort(rng.random((size, n - 1)), axis=1)
    a, b = o[B[:, None], perm], o[B[:, None], perm + 1]
    flip = rng.random((size, n - 1)) < 0.5
    prem = np.stack([np.where(flip, b, a), np.where(flip, W.GT, W.LT), np.where(flip, a, b)], -1).reshape(size, -1)
    t = np.full((size, L), W.PAD, dtype=np.int32)
    t[:, L - 4 - prem.shape[1]:L - 4] = prem
    t[:, L - 5 - prem.shape[1]] = W.BOS
    t[:, L - 4], t[:, L - 1] = W.QMARK, W.ANS
    t[:, L - 3], t[:, L - 2] = o[B, q[:, 0]], o[B, q[:, 1]]
    return o, t, (q[:, 0] < q[:, 1]).astype(np.int32)


def questions(rng, orders: np.ndarray, Q: int, hard: float = 0.0):
    """Q random questions about each world: tokens [B, Q, 4] and labels [B, Q].

    A share ``hard`` of them asks about two interior letters that no premise
    states, which are the questions that shortcuts do not reach."""
    B, n = orders.shape
    i = rng.integers(n, size=(B, Q))
    j = (i + rng.integers(1, n, size=(B, Q))) % n
    if hard and n >= 5:
        pairs = np.array([(a, b) for a in range(1, n - 1) for b in range(1, n - 1) if abs(a - b) >= 2])
        pick, use = pairs[rng.integers(len(pairs), size=(B, Q))], rng.random((B, Q)) < hard
        i, j = np.where(use, pick[..., 0], i), np.where(use, pick[..., 1], j)
    r = np.arange(B)[:, None]
    q = np.stack([np.full((B, Q), W.QMARK), orders[r, i], orders[r, j], np.full((B, Q), W.ANS)], -1)
    return q.astype(np.int32), (i < j).astype(np.int32)


def _acc(params, cfg, t, y):
    f = reader.forward if isinstance(cfg, reader.ReaderConfig) else nets.forward
    return float((np.asarray(f(params, jnp.asarray(t), cfg)[0]).argmax(-1) == y).mean())


def evaluate(params, cfg, seed: int = 777, count: int = 4000) -> dict:
    """Accuracy on held-out worlds.

    ``comp5`` is this repository's original composition metric: 5 letters, both
    interior, not stated. Those two letters always share a neighbour, so a single
    look-up each can settle it. ``deep6`` needs a chain of three and has no
    surface cue at all; it is the strict metric."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, n, gap, interior, mx in (("comp5", 5, 2, True, 99), ("deep6", 6, 3, True, 99), ("all5", 5, 1, False, 99),
                                       ("all6", 6, 1, False, 99), ("stated6", 6, 1, False, 1), ("longer7", 7, 2, False, 99)):
        _, t, y = sample_arrays(rng, count, n, True, gap, interior, mx)
        out[name] = _acc(params, cfg, t, y)
    return out


def train(cfg, seed: int, max_steps: int = 20000, batch: int = 192, Q: int = 16, lr: float = 1e-3, max_n: int = 6,
          check: int = 50, stop: float = 0.97, polish: int = 1500, verbose: bool = True, clock: dict | None = None):
    """``clock`` replays another run's size schedule instead of advancing on mastery, so a control that
    never masters anything still gets exactly the same diet as the net it is compared with."""
    is_reader = isinstance(cfg, reader.ReaderConfig)
    rng = np.random.default_rng(seed)
    params = (reader if is_reader else nets).init(cfg, seed)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    opt = (0, zeros, zeros)
    n, log, schedule, done_at, t0 = 2, [], {"0": 2}, None, time.time()
    for s in range(1, max_steps + 1):
        if clock is not None and str(s) in clock:
            n = clock[str(s)]
        # half the batch at the current size, half at a size already mastered
        new = batch // 2 if n > 2 else batch
        sizes = [(new, n)] + ([(batch - new, int(rng.integers(2, n)))] if n > 2 else [])
        drawn = [sample_arrays(rng, c, k, False) for c, k in sizes]
        cur = lr * min(1.0, s / 300)
        if done_at is not None:
            cur *= 0.5 * (1 + np.cos(np.pi * (s - done_at) / polish)) * 0.95 + 0.05
        tokens = np.concatenate([d[1] for d in drawn])
        if is_reader:
            qs, ys = zip(*[questions(rng, d[0], Q, 0.5) for d in drawn])
            params, opt, loss = reader.step(params, opt, jnp.asarray(tokens[:, :reader.P]),
                                            jnp.asarray(np.concatenate(qs)), jnp.asarray(np.concatenate(ys)), cur, cfg)
        else:
            params, opt, loss = nets._step(params, opt, jnp.asarray(tokens),
                                           jnp.asarray(np.concatenate([d[2] for d in drawn])), cur, cfg)
        if s % check == 0:
            _, t, y = sample_arrays(np.random.default_rng(10 ** 6 + s), 1500, n, True, min(2, n - 1))
            a = _acc(params, cfg, t, y)
            log.append((s, n, float(loss), a))
            if verbose and s % (check * 10) == 0:
                print(f"  seed {seed} {getattr(cfg, 'mask', 'plain')} step {s:>6} size {n} loss {float(loss):.3f} "
                      f"held-out unstated {a:.3f} [{time.time() - t0:.0f}s]", flush=True)
            if clock is None and done_at is None and a >= (ADVANCE_2 if n == 2 else ADVANCE):
                if n < max_n:
                    n += 1
                    schedule[str(s + 1)] = n
                elif a >= stop:
                    schedule["done"] = done_at = s
            if clock is not None and s == clock.get("done"):
                done_at = s
        if done_at is not None and s >= done_at + polish:
            break
    return params, {"log": log, "schedule": schedule if clock is None else clock, "steps": s,
                    "mastered": done_at is not None, "seconds": time.time() - t0}
