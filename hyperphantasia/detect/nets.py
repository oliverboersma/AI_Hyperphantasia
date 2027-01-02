"""Small transformers whose internals can be read and edited (JAX, CPU).

Two architectures:

* ``plain``  -- a decoder-only transformer over the whole sequence. If it has
  an imagination, the training process had to invent one in its mechanisms.
* ``slots``  -- "Phantasm Slots": an encoder writes the premises into K slot
  vectors, and the question is answered by a decoder that can only see those
  slots. Any scene must pass through the slots, so the architecture supplies
  a place for imagination; the detector checks whether it is actually used.

Both expose every residual-stream vector and accept a patch: replace (part
of) the activation at one layer and some positions, then continue the run.
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from . import world as W


@dataclass(frozen=True)
class NetConfig:
    kind: str = "plain"      # "plain" | "slots"
    d: int = 64
    heads: int = 4
    layers: int = 4          # plain: total blocks; slots: decoder blocks
    enc_layers: int = 3      # slots only
    k_slots: int = 8         # slots only
    seq_len: int = 1 + W.MAX_PREMISE_TOKENS + 4
    prem_len: int = 1 + W.MAX_PREMISE_TOKENS
    # "slotted" (default): learned absolute positions over a fixed grid of premise slots; each
    #   premise sits in a randomly chosen slot and empty slots are masked, so no slot is special
    #   and position-bound shortcuts cannot work, while a premise's own tokens stay adjacent.
    # "absolute": premises packed against the question (a positional shortcut is available).
    # "ids": random per-puzzle premise ids plus role tags, no positions (learned too slowly here).
    encoding: str = "slotted"
    # Training only ever supervises answers. Each training sequence asks ``train_queries``
    # questions about the same premises (more answer bits per pass); evaluation asks one,
    # and causal attention means later questions cannot affect the first answer.
    train_queries: int = 4
    max_train_n: int = 5
    # slots only: let the encoder attend in both directions (premises and slots see each
    # other). The question side stays causal and still sees the premises only via the slots.
    enc_bidirectional: bool = True
    # slots only: "free" = K slot tokens after all premises; "anchored" = one slot token right
    # after each premise slot (K = number of premise slots). Either way the question side sees
    # the premises only through the slot vectors.
    slot_layout: str = "free"
    slot_iters: int = 3      # slots with slot_layout="attention": rounds of competition
    # slot_layout="attention" only: also write each token's raw letter embedding into the slots,
    # so the question's letter and the slot contents start out in the same space.
    slot_raw_values: bool = False
    # slot_layout="attention" only: a gated "side door". The encoded premises sit in the decoder
    # sequence between the slots and the question, and attention to them is scaled by a gate.
    # Fully open, the decoder is the no-bottleneck control plus slots; shut, the premises are
    # invisible and only the slots carry them. Training closes it; evaluation runs it shut.
    slot_side_door: bool = False
    # Fraction of training questions that ask "is x at position k?" instead of "is x left of y?".
    # Position questions need x's place in the whole line. Adds 8 tokens (a marker, digits 0-6).
    position_questions: float = 0.0
    # Fraction of training "is x left of y?" questions replaced, where the world allows it, by
    # composed questions about two middle letters: neither at an end, at least two places apart, so
    # no premise states the answer and no end shortcut gives it. Evaluation is unaffected.
    middle_questions: float = 0.0
    # Train only on the answers to position questions; left-of questions stay in the sequence as
    # context but carry no loss (reader C, step 8b in docs/REVIEW_PLAN.md).
    report_only: bool = False
    # Fraction of training sequences whose second question block is a cue, "CUE x k": a statement
    # that x is at position k, never scored. The third block then asks a position question about
    # the same x. The cue states x's true rank with probability cue_reliability, and otherwise a
    # uniformly random wrong rank (step 10 in docs/REVIEW_PLAN.md). Adds one token.
    cue_rate: float = 0.0
    cue_reliability: float = 1.0
    # Fraction of cue sequences whose third block asks "is x left of y?" (x the cued letter, y
    # another, in either order) instead of a position question, so the behaviour can learn to use
    # the cue too (step 13b in docs/REVIEW_PLAN.md).
    cue_shared: float = 0.0
    # With cue_shared: the cued letter and the other letter in those left-of questions are both
    # interior and at least two apart, where the cue can change the answer (step 13d).
    cue_shared_middle: bool = False
    # The cue is trusted only where it names an end (step 17). When x is at an end, the cue states
    # its true rank with probability cue_reliability and otherwise the other end, and the position
    # answer follows the cue, not the world: the report is trained to say what the context says.
    # When x is inside (ranks 1 to n-2), the cue states a random inside rank and the answer
    # follows the world, so an inside cue says only that x is not at an end.
    cue_ends: bool = False

    @property
    def vocab(self) -> int:
        extra = 8 if getattr(self, "position_questions", 0.0) > 0 else 0
        extra += 1 if getattr(self, "cue_rate", 0.0) > 0 else 0
        return W.BASE_VOCAB + (self.k_slots if self.kind == "slots" else 0) + extra

    def position_tokens(self) -> tuple[int, int]:
        """(marker id, id of digit 0) for position questions."""
        base = W.BASE_VOCAB + (self.k_slots if self.kind == "slots" else 0)
        return base, base + 1

    def cue_token(self) -> int:
        return self.position_tokens()[1] + W.MAX_N


# ------------------------------------------------------------------- blocks
def _dense(key, fan_in, fan_out):
    return jax.random.normal(key, (fan_in, fan_out)) / math.sqrt(fan_in)


def _block_params(key, d):
    k = jax.random.split(key, 4)
    return {"ln1": (jnp.ones(d), jnp.zeros(d)), "wqkv": _dense(k[0], d, 3 * d), "wo": _dense(k[1], d, d) * 0.5,
            "ln2": (jnp.ones(d), jnp.zeros(d)), "w1": _dense(k[2], d, 4 * d), "b1": jnp.zeros(4 * d),
            "w2": _dense(k[3], 4 * d, d) * 0.5, "b2": jnp.zeros(d)}


def _ln(x, gb):
    g, b = gb
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5) * g + b


def _block(p, h, bias, heads):
    B, L, d = h.shape
    x = _ln(h, p["ln1"])
    q, k, v = jnp.split(x @ p["wqkv"], 3, axis=-1)
    split = lambda t: t.reshape(B, L, heads, d // heads).transpose(0, 2, 1, 3)
    q, k, v = split(q), split(k), split(v)
    att = jax.nn.softmax(q @ k.transpose(0, 1, 3, 2) / math.sqrt(d // heads) + bias[:, None], axis=-1)
    o = (att @ v).transpose(0, 2, 1, 3).reshape(B, L, d)
    h = h + o @ p["wo"]
    x = _ln(h, p["ln2"])
    return h + jax.nn.gelu(x @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]


def _bias(key_ok):
    """Causal mask that also hides padding keys."""
    L = key_ok.shape[1]
    causal = jnp.tril(jnp.ones((L, L), dtype=bool))
    ok = causal[None] & key_ok[:, None, :]
    return jnp.where(ok, 0.0, -1e9)


def _bias_full(key_ok):
    """Bidirectional attention that hides padding keys."""
    return jnp.where(jnp.broadcast_to(key_ok[:, None, :], key_ok.shape[:1] + key_ok.shape[1:] * 2), 0.0, -1e9)


def _patch(h, pos, vals, proj):
    cur = h[:, pos]
    return h.at[:, pos].set(cur + (vals - cur) @ proj)


# ---------------------------------------------------------------- networks
N_ROLES, N_PIDS = 10, 9  # roles: pad, BOS, left, sign, right, ?, x, y, =, slot; ids: none + 8


def init(cfg: NetConfig, seed: int = 0):
    key = jax.random.PRNGKey(seed)
    ks = jax.random.split(key, 10)
    p = {"tok": jax.random.normal(ks[0], (cfg.vocab, cfg.d)) * 0.5,
         "lnf": (jnp.ones(cfg.d), jnp.zeros(cfg.d)), "head": _dense(ks[1], cfg.d, 2)}
    ids = getattr(cfg, "encoding", "absolute") == "ids"
    if ids:
        p["role"] = jax.random.normal(ks[6], (N_ROLES, cfg.d)) * 0.5
        p["pid"] = jax.random.normal(ks[7], (N_PIDS, cfg.d)) * 0.5
    if cfg.kind == "plain":
        if not ids:
            extra = 4 * (cfg.train_queries - 1) if cfg.encoding == "slotted" else 0
            p["pos"] = jax.random.normal(ks[2], (cfg.seq_len + extra, cfg.d)) * 0.5
        p["blocks"] = [_block_params(k, cfg.d) for k in jax.random.split(ks[3], cfg.layers)]
    else:
        if not ids:
            n_enc = cfg.prem_len + (0 if getattr(cfg, "slot_layout", "free") == "anchored" else cfg.k_slots)
            p["pos_enc"] = jax.random.normal(ks[2], (n_enc, cfg.d)) * 0.5
        dec = cfg.k_slots + (0 if ids else 4 * (cfg.train_queries if cfg.encoding == "slotted" else 1))
        if getattr(cfg, "slot_side_door", False):
            dec += cfg.prem_len
        p["pos_dec"] = jax.random.normal(ks[4], (dec, cfg.d)) * 0.5
        p["enc"] = [_block_params(k, cfg.d) for k in jax.random.split(ks[3], cfg.enc_layers)]
        if getattr(cfg, "slot_layout", "free") == "attention":
            p["sa"] = _slot_attention_params(ks[8], cfg.d)
            p["slots0"] = jax.random.normal(ks[9], (cfg.k_slots, cfg.d)) * 0.5
        p["blocks"] = [_block_params(k, cfg.d) for k in jax.random.split(ks[5], cfg.layers)]
    return p


def _trunk(params, tokens, cfg: NetConfig, patch_layer: int = -1, patch_pos=None, patch_vals=None, proj=None,
           side=0.0):
    ids = getattr(cfg, "encoding", "absolute") == "ids"
    embed = (lambda t: params["tok"][t[..., 0]] + params["role"][t[..., 1]] + params["pid"][t[..., 2]]) \
        if ids else (lambda t: params["tok"][t])
    word = (lambda t: t[..., 0]) if ids else (lambda t: t)
    if cfg.kind == "plain":
        h = embed(tokens) + (0.0 if ids else params["pos"][None, :tokens.shape[1]])
        bias = _bias(word(tokens) != W.PAD)
    else:
        prem, query = tokens[:, :cfg.prem_len], tokens[:, cfg.prem_len:]
        anchored = getattr(cfg, "slot_layout", "free") == "anchored"
        competing = getattr(cfg, "slot_layout", "free") == "attention"
        if competing:  # Slot Attention over the encoded premise tokens
            e = embed(prem) + params["pos_enc"][None, :cfg.prem_len]
            keys = word(prem) != W.PAD
            ebias = _bias_full(keys) if getattr(cfg, "enc_bidirectional", False) else _bias(keys)
            for bp in params["enc"]:
                e = _block(bp, e, ebias, cfg.heads)
            raw = params["tok"][word(prem)] if getattr(cfg, "slot_raw_values", False) else None
            slots = _slot_attention(params["sa"], e, keys, params["slots0"], cfg.slot_iters, raw)
        elif anchored:  # slot tokens are already in the premise sequence, one after each premise slot
            e = embed(prem) + params["pos_enc"][None]
            keys = word(prem) != W.PAD
        else:
            slot_ids = jnp.broadcast_to(jnp.arange(W.BASE_VOCAB, cfg.vocab), (tokens.shape[0], cfg.k_slots))
            slot_emb = params["tok"][slot_ids] + (params["role"][N_ROLES - 1] if ids else 0.0)
            e = jnp.concatenate([embed(prem), slot_emb], axis=1) + (0.0 if ids else params["pos_enc"][None])
            keys = jnp.concatenate([word(prem) != W.PAD, jnp.ones_like(slot_ids, dtype=bool)], axis=1)
        if not competing:
            ebias = _bias_full(keys) if getattr(cfg, "enc_bidirectional", False) else _bias(keys)
            for bp in params["enc"]:
                e = _block(bp, e, ebias, cfg.heads)
            slots = e[:, jnp.asarray(_anchors(cfg))] if anchored else e[:, cfg.prem_len:]
        door = competing and getattr(cfg, "slot_side_door", False)
        if door:  # [slots, encoded premises (gated), questions]
            h = jnp.concatenate([slots, e, embed(query)], axis=1)
            h = h + params["pos_dec"][None, :h.shape[1]]
            K, P = cfg.k_slots, cfg.prem_len
            ok = jnp.concatenate([jnp.ones(slots.shape[:2], bool), keys, jnp.ones(query.shape[:2], bool)], axis=1)
            gate = jnp.where(side > 0, jnp.log(jnp.maximum(side, 1e-30)), -1e9)  # shut => weight exactly 0
            is_prem = jnp.zeros(h.shape[1]).at[K:K + P].set(1.0)
            bias = _bias(ok) + gate * is_prem[None, None, :]
        elif ids:  # slots carry their own position; question tokens carry role tags
            h = jnp.concatenate([slots + params["pos_dec"][None], embed(query)], axis=1)
            bias = _bias(jnp.ones(h.shape[:2], dtype=bool))
        else:
            h = jnp.concatenate([slots, embed(query)], axis=1)
            h = h + params["pos_dec"][None, :h.shape[1]]
            bias = _bias(jnp.ones(h.shape[:2], dtype=bool))
    if patch_layer == 0:
        h = _patch(h, patch_pos, patch_vals, proj)
    resid = [h]
    for i, bp in enumerate(params["blocks"]):
        h = _block(bp, h, bias, cfg.heads)
        if patch_layer == i + 1:
            h = _patch(h, patch_pos, patch_vals, proj)
        resid.append(h)
    return h, resid


@partial(jax.jit, static_argnames=("cfg", "patch_layer"))
def forward(params, tokens, cfg: NetConfig, patch_layer: int = -1, patch_pos=None, patch_vals=None, proj=None,
            side=0.0):
    """Returns (logits [B,2] at the last position, residuals: list over layers of [B, L, d]).

    For ``plain`` the residual positions are the sequence positions. For
    ``slots`` they are the decoder positions: K slot vectors, then ? x y =.
    """
    h, resid = _trunk(params, tokens, cfg, patch_layer, patch_pos, patch_vals, proj, side)
    return _ln(h[:, -1], params["lnf"]) @ params["head"], resid


def _ids(problems, length: int, premises: bool, query: bool, extra=None) -> np.ndarray:
    out = np.zeros((len(problems), length, 3), dtype=np.int32)
    out[..., 0] = W.PAD
    for i, p in enumerate(problems):
        rows = []
        if premises:
            rng = np.random.default_rng(abs(hash(p.premises)) % 2 ** 32)  # deterministic per puzzle
            pids = rng.permutation(np.arange(1, N_PIDS))
            rows.append((W.BOS, 1, 0))
            for k, (a, op, b) in enumerate(p.premises):
                rows += [(a, 2, pids[k]), (op, 3, pids[k]), (b, 4, pids[k])]
        if query:
            for x, y in [p.query] + list(extra[i] if extra else []):
                rows += [(W.QMARK, 5, 0), (x, 6, 0), (y, 7, 0), (W.ANS, 8, 0)]
        out[i, length - len(rows):] = rows
    return out


def position_accuracy(params, cfg, problems, side: float = 0.0) -> float:
    """Accuracy on balanced "is x at position k?" questions (networks trained with them).

    As in training, the position question is the second question in the sequence; the logits at the
    last position are its answer.
    """
    rng = np.random.default_rng(7)
    qs, labels = [], []
    for p in problems:
        x = int(rng.choice(p.order))
        k = p.rank[x] if rng.random() < 0.5 else int(rng.choice([r for r in range(p.n) if r != p.rank[x]]))
        qs.append([p.query, ("pos", x, k)])  # training only puts position questions after the first
        labels.append(int(p.rank[x] == k))
    if cfg.kind == "plain":
        toks = _slotted(problems, cfg, True, qs)
    else:
        toks = np.concatenate([_slotted(problems, cfg, True, [[] for _ in problems]),
                               _slotted(problems, cfg, False, qs)], axis=1)
    logits, _ = forward(params, jnp.asarray(toks), cfg, side=side)
    return float((np.asarray(logits).argmax(-1) == np.array(labels)).mean())


def side_door_config(**kw) -> NetConfig:
    """Slot Attention network trained with a side door that is closed by the end of training."""
    return NetConfig(kind="slots", slot_layout="attention", k_slots=W.MAX_N - 1, slot_side_door=True, **kw)


def _slot_attention_params(key, d):
    k = jax.random.split(key, 12)
    gru = {n: _dense(kk, d, d) for n, kk in zip(("wz", "uz", "wr", "ur", "wn", "un"), k[:6])}
    gru.update(bz=jnp.zeros(d), br=jnp.zeros(d), bn=jnp.zeros(d))
    return {"ln_in": (jnp.ones(d), jnp.zeros(d)), "ln_s": (jnp.ones(d), jnp.zeros(d)),
            "ln_m": (jnp.ones(d), jnp.zeros(d)), "wq": _dense(k[6], d, d), "wk": _dense(k[7], d, d),
            "wv": _dense(k[8], d, d), "gru": gru,
            "w1": _dense(k[9], d, 2 * d), "b1": jnp.zeros(2 * d), "w2": _dense(k[10], 2 * d, d) * 0.5,
            "b2": jnp.zeros(d)}


def _slot_attention(p, inputs, mask, slots0, iters, raw=None):
    """Slot Attention (Locatello et al., 2020) with learned initial slots.

    Each input token's attention is normalised over the slots, so slots compete to explain
    tokens; each slot then takes the attention-weighted mean of the tokens it won.
    """
    d = inputs.shape[-1]
    x = _ln(inputs, p["ln_in"])
    k, v = x @ p["wk"], x @ p["wv"]
    if raw is not None:
        v = v + raw
    slots = jnp.broadcast_to(slots0, (inputs.shape[0],) + slots0.shape)
    m = mask.astype(inputs.dtype)[..., None]                       # [B, N, 1]
    g = p["gru"]
    for _ in range(iters):
        prev = slots
        q = _ln(slots, p["ln_s"]) @ p["wq"]                        # [B, K, d]
        attn = jax.nn.softmax(jnp.einsum("bnd,bkd->bnk", k, q) / math.sqrt(d), axis=-1)
        attn = attn * m + 1e-8                                     # padding contributes nothing
        attn = attn / attn.sum(axis=1, keepdims=True)              # weighted mean over tokens
        u = jnp.einsum("bnk,bnd->bkd", attn, v)
        z = jax.nn.sigmoid(u @ g["wz"] + prev @ g["uz"] + g["bz"])
        r = jax.nn.sigmoid(u @ g["wr"] + prev @ g["ur"] + g["br"])
        n = jnp.tanh(u @ g["wn"] + r * (prev @ g["un"]) + g["bn"])
        slots = (1 - z) * n + z * prev
        h = _ln(slots, p["ln_m"])
        slots = slots + jax.nn.gelu(h @ p["w1"] + p["b1"]) @ p["w2"] + p["b2"]
    return slots


def slot_attention_config(raw_values: bool = False, **kw) -> NetConfig:
    """Phantasm Slots whose slots compete for premise tokens (Slot Attention)."""
    return NetConfig(kind="slots", slot_layout="attention", k_slots=W.MAX_N - 1,
                     slot_raw_values=raw_values, **kw)


def anchored_config(**kw) -> NetConfig:
    """Phantasm Slots with one slot vector anchored after each of the 6 premise slots."""
    n = W.MAX_N - 1
    return NetConfig(kind="slots", slot_layout="anchored", k_slots=n, prem_len=1 + 4 * n, **kw)


def _anchors(cfg: NetConfig) -> list[int]:
    return [4 + 4 * k for k in range(cfg.k_slots)]


def _slotted(problems, cfg: NetConfig, premises: bool, queries) -> np.ndarray:
    """[BOS, 6 premise slots x 3 tokens, then question blocks]; empty slots are PAD (masked).

    With anchored slots each premise slot is followed by its slot token: [a op b SLOT_k].
    """
    n_slots = W.MAX_N - 1
    anchored = premises and cfg.kind == "slots" and getattr(cfg, "slot_layout", "free") == "anchored"
    stride = 4 if anchored else 3
    width = (1 + stride * n_slots if premises else 0) + 4 * len(queries[0])
    out = np.full((len(problems), width), W.PAD, dtype=np.int32)
    for i, p in enumerate(problems):
        k = 0
        if premises:
            out[i, 0] = W.BOS
            rng = np.random.default_rng(abs(hash(p.premises)) % 2 ** 32)  # deterministic per puzzle
            where = rng.choice(n_slots, size=len(p.premises), replace=False)
            for slot, prem in zip(where, p.premises):
                out[i, 1 + stride * slot: 4 + stride * slot] = prem
            if anchored:
                out[i, [4 + 4 * k for k in range(n_slots)]] = W.BASE_VOCAB + np.arange(n_slots)
            k = 1 + stride * n_slots
        for q in queries[i]:
            if q[0] == "cue":  # ("cue", x, k): a statement that x is at position k
                out[i, k:k + 4] = (cfg.cue_token(), q[1], cfg.position_tokens()[1] + q[2], W.ANS)
            elif q[0] == "pos":  # ("pos", x, k[, answer]): is x at position k?
                marker, digit0 = cfg.position_tokens()
                out[i, k:k + 4] = (marker, q[1], digit0 + q[2], W.ANS)
            else:
                out[i, k:k + 4] = (W.QMARK, q[0], q[1], W.ANS)
            k += 4
    return out


def encode_train(cfg: NetConfig, problems, rng):
    """Training sequences with several questions; returns (tokens, labels, mask) per position."""
    q = cfg.train_queries
    extra = []
    for p in problems:
        pairs = [tuple(int(v) for v in rng.choice(p.order, size=2, replace=False)) for _ in range(q - 1)]
        extra.append(pairs)
    if cfg.encoding == "slotted":
        mix = getattr(cfg, "position_questions", 0.0)
        if mix > 0:  # replace some questions with balanced "is x at position k?" questions
            for i, p in enumerate(problems):
                for j in range(len(extra[i])):
                    if rng.random() < mix:
                        x = int(rng.choice(p.order))
                        k = p.rank[x] if rng.random() < 0.5 else int(rng.choice(
                            [r for r in range(p.n) if r != p.rank[x]]))
                        extra[i][j] = ("pos", x, k)
        qs = [[p.query] + e for p, e in zip(problems, extra)]
        mid = getattr(cfg, "middle_questions", 0.0)
        if mid > 0:
            for i, p in enumerate(problems):
                inner = [(a, b) for a in range(1, p.n - 1) for b in range(1, p.n - 1) if abs(a - b) >= 2]
                if not inner:
                    continue
                for j, question in enumerate(qs[i]):
                    if len(question) == 2 and rng.random() < mid:
                        a, b = inner[rng.integers(len(inner))]
                        qs[i][j] = (p.order[a], p.order[b])
        cue = getattr(cfg, "cue_rate", 0.0)
        if cue > 0:
            for i, p in enumerate(problems):
                if rng.random() < cue:
                    x = int(rng.choice(p.order))
                    r = int(p.rank[x])
                    wrong = [v for v in range(p.n) if v != r]
                    c = r if rng.random() < cfg.cue_reliability else int(rng.choice(wrong))
                    k = r if rng.random() < 0.5 else int(rng.choice(wrong))
                    qs[i][1], qs[i][2] = ("cue", x, c), ("pos", x, k)
                    if getattr(cfg, "cue_ends", False):  # step 17; replaces c and k drawn above
                        if r in (0, p.n - 1):
                            c = r if rng.random() < cfg.cue_reliability else p.n - 1 - r
                            k = c if rng.random() < 0.5 else int(rng.choice([v for v in range(p.n) if v != c]))
                            qs[i][1], qs[i][2] = ("cue", x, c), ("pos", x, k, int(c == k))
                        else:
                            qs[i][1] = ("cue", x, int(rng.integers(1, p.n - 1)))
                    shared = getattr(cfg, "cue_shared", 0.0)
                    if shared > 0 and rng.random() < shared:
                        if getattr(cfg, "cue_shared_middle", False):
                            inner = [(a, b) for a in range(1, p.n - 1) for b in range(1, p.n - 1)
                                     if abs(a - b) >= 2]
                            if inner:
                                a, b = inner[rng.integers(len(inner))]
                                x, y = int(p.order[a]), int(p.order[b])
                                c = a if rng.random() < cfg.cue_reliability else int(rng.choice(
                                    [v for v in range(p.n) if v != a]))
                                qs[i][1] = ("cue", x, c)
                                qs[i][2] = (x, y) if rng.random() < 0.5 else (y, x)
                        else:
                            y = int(rng.choice([v for v in p.order if v != x]))
                            qs[i][2] = (x, y) if rng.random() < 0.5 else (y, x)
        if cfg.kind == "plain":
            toks, offset = _slotted(problems, cfg, True, qs), 0
        else:
            toks = np.concatenate([_slotted(problems, cfg, True, [[] for _ in problems]),
                                   _slotted(problems, cfg, False, qs)], axis=1)
            offset = cfg.prem_len - cfg.k_slots
            if getattr(cfg, "slot_side_door", False):
                offset -= cfg.prem_len  # the encoded premises are decoder positions too
        L = toks.shape[1] - offset
        y = np.zeros((len(problems), L), dtype=np.int32)
        mask = np.zeros((len(problems), L), dtype=np.float32)
        start = L - 4 * q
        for i, p in enumerate(problems):
            r = p.rank
            for j, q in enumerate(qs[i]):
                if q[0] == "pos":  # a fourth entry, where present, is the answer to train on (step 17)
                    ans = q[3] if len(q) == 4 else int(r[q[1]] == q[2])
                else:
                    ans = int(r[q[1]] == q[2]) if len(q) == 3 else int(r[q[0]] < r[q[1]])
                scored = (q[0] == "pos" or not getattr(cfg, "report_only", False)) and q[0] != "cue"
                y[i, start + 4 * j + 3], mask[i, start + 4 * j + 3] = ans, float(scored)
        return toks, y, mask
    if cfg.kind == "plain":  # no positions are used, so the shortest padding will do
        toks = _ids(problems, 1 + 3 * (cfg.max_train_n - 1) + 4 * q, True, True, extra)
        offset = 0
    else:
        prem_len = cfg.prem_len  # the network splits premises from questions here
        toks = np.concatenate([_ids(problems, prem_len, True, False),
                               _ids(problems, 4 * q, False, True, extra)], axis=1)
        offset = prem_len - cfg.k_slots  # decoder positions = K slots, then the questions
    L = toks.shape[1] - offset
    y = np.zeros((len(problems), L), dtype=np.int32)
    mask = np.zeros((len(problems), L), dtype=np.float32)
    for i, p in enumerate(problems):
        r = p.rank
        for j, (a, b) in enumerate([p.query] + extra[i]):
            pos = L - 1 - 4 * (q - 1 - j)
            y[i, pos], mask[i, pos] = int(r[a] < r[b]), 1.0
    return toks, y, mask


def encode(cfg: NetConfig, problems) -> np.ndarray:
    if cfg.encoding == "slotted":
        qs = [[p.query] for p in problems]
        if cfg.kind == "plain":
            return _slotted(problems, cfg, True, qs)
        return np.concatenate([_slotted(problems, cfg, True, [[] for _ in problems]),
                               _slotted(problems, cfg, False, qs)], axis=1)
    if getattr(cfg, "encoding", "absolute") == "ids":
        if cfg.kind == "plain":
            return _ids(problems, cfg.seq_len, True, True)
        return np.concatenate([_ids(problems, cfg.prem_len, True, False), _ids(problems, 4, False, True)], axis=1)
    if cfg.kind == "plain":
        return W.encode_sequence(problems, cfg.seq_len)
    q = np.array([[W.QMARK, p.query[0], p.query[1], W.ANS] for p in problems], dtype=np.int32)
    return np.concatenate([W.encode_premises(problems, cfg.prem_len), q], axis=1)


def roles(cfg: NetConfig) -> dict[str, list[int]]:
    """Residual positions that play each role in the question block."""
    if cfg.kind == "plain":
        L = cfg.seq_len
        return {"scene": [L - 4], "X": [L - 3], "Y": [L - 2], "ANS": [L - 1]}
    K = cfg.k_slots
    if getattr(cfg, "slot_side_door", False):
        K += cfg.prem_len  # questions come after the slots and the (gated) encoded premises
        return {"scene": list(range(cfg.k_slots)), "X": [K + 1], "Y": [K + 2], "ANS": [K + 3]}
    return {"scene": list(range(K)), "X": [K + 1], "Y": [K + 2], "ANS": [K + 3]}


# ----------------------------------------------------------------- training
@dataclass
class TrainLog:
    steps: list[int] = field(default_factory=list)
    loss: list[float] = field(default_factory=list)
    acc: list[float] = field(default_factory=list)
    mastered: dict[int, int] = field(default_factory=dict)  # curriculum="mastery": world size -> step
    by_size: dict = field(default_factory=dict)             # at the end: size -> right overall / stated / composed


def _loss(params, tokens, y, mask, cfg, side=0.0):
    h, _ = _trunk(params, tokens, cfg, side=side)
    logp = jax.nn.log_softmax(_ln(h, params["lnf"]) @ params["head"])  # [B, L, 2]
    nll = -jnp.take_along_axis(logp, y[..., None], axis=-1)[..., 0]
    return (nll * mask).sum() / mask.sum()


@partial(jax.jit, static_argnames=("cfg",))
def _step(params, opt, tokens, y, mask, lr, cfg, side=0.0):
    loss, g = jax.value_and_grad(_loss)(params, tokens, y, mask, cfg, side)
    t, m, v = opt
    t = t + 1
    m = jax.tree_util.tree_map(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = jax.tree_util.tree_map(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    mhat = 1 - 0.9 ** t
    vhat = 1 - 0.999 ** t
    params = jax.tree_util.tree_map(lambda p, a, b: p - lr * (a / mhat) / (jnp.sqrt(b / vhat) + 1e-8),
                                    params, m, v)
    return params, (t, m, v), loss


def accuracy(params, cfg, problems, side: float = 0.0) -> float:
    logits, _ = forward(params, jnp.asarray(encode(cfg, problems)), cfg, side=side)
    return float((np.asarray(logits).argmax(-1) == W.labels(problems)).mean())


MASTERED = 0.98       # curriculum="mastery": share right on fresh worlds of the current size before a letter is added
MASTERY_EVERY = 100
COMPOSED = 0.95       # judge="composed": share right on questions that need composing, before a letter is added or training stops early


def by_size(params, cfg, seed: int, count: int = 2000, sizes=range(2, W.MAX_N + 1)) -> dict:
    """Share of right answers per world size: overall, on stated pairs, and on questions that need
    composing. Worlds of 2 to 4 letters have no question that needs composing."""
    out = {}
    for n in sizes:
        rng = np.random.default_rng((seed, n))
        P = [W.sample(rng, n) for _ in range(count)]
        logits, _ = forward(params, jnp.asarray(encode(cfg, P)), cfg)
        ok = np.asarray(logits).argmax(-1) == W.labels(P)
        kinds = {"all": np.ones(count, bool), "stated": np.array([p.adjacent() for p in P]),
                 "composed": np.array([p.needs_composition() for p in P])}
        out[n] = {k: float(ok[m].mean()) if m.any() else None for k, m in kinds.items()}
    return out


def _door(s: int, steps: int) -> float:
    """Side-door gate: open for the first 40% of training, closing linearly until 80%, then shut."""
    return float(min(1.0, max(0.0, (0.8 - s / steps) / 0.4)))


def train(cfg: NetConfig, steps: int = 8000, batch: int = 256, lr: float = 2e-3, seed: int = 0,
          log_every: int = 500, target: float = 0.995, verbose: bool = True,
          checkpoint: Path | None = None, curriculum: bool | str = False, init_params=None,
          force_side: float | None = None, after_step=None, judge: str = "all"):
    """Train on answers only. With ``checkpoint``, progress is saved and resumed.

    ``after_step(params) -> params`` runs after every update, e.g. to hold some weights fixed
    while fine-tuning the rest.

    By default every batch mixes worlds of 2 to ``max_train_n`` letters.
    ``curriculum=True`` starts with tiny worlds and grows them. With premises
    packed against the question ("absolute") that taught the plain transformer
    a position-bound shortcut; with randomly slotted premises it cannot.
    ``curriculum="mastery"`` starts at 3 letters too, but adds one only when a check on fresh worlds of
    the current largest size reaches ``MASTERED``, instead of at fixed steps.

    ``judge="composed"``: from 5 letters on, mastery and stopping early need ``COMPOSED`` right on the
    questions that need composing. They are a small part of all questions, so by default a network can
    stop at ``target`` while it still gets many of them wrong.
    """
    if judge not in ("all", "composed"):
        raise ValueError(f"judge must be 'all' or 'composed', not {judge!r}")

    def composes(n: int, s: int) -> bool:
        return by_size(params, cfg, seed + 5000 + s, 6000, (n,))[n]["composed"] >= COMPOSED  # about 600 such questions at 5 letters

    rng = np.random.default_rng(seed)
    params = init(cfg, seed) if init_params is None else init_params  # init_params: continue training
    zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
    opt = (0, zeros, zeros)
    val = W.batch(np.random.default_rng(seed + 1000), 2000, ns=tuple(range(3, cfg.max_train_n + 1)))
    log = TrainLog()
    first = 1
    if checkpoint and Path(checkpoint).exists():
        with open(checkpoint, "rb") as f:
            ck = pickle.load(f)
        if _fill_defaults(ck["cfg"]) != cfg or ck.get("curriculum") != curriculum \
                or ck.get("judge", "all") != judge:
            raise ValueError(f"{checkpoint} was saved for a different network; delete it to start over")
        params = jax.tree_util.tree_map(jnp.asarray, ck["params"])
        opt = (ck["opt"][0], *(jax.tree_util.tree_map(jnp.asarray, x) for x in ck["opt"][1:]))
        rng, log, first = ck["rng"], ck["log"], ck["step"] + 1
        if verbose:
            print(f"  [{cfg.kind}] resumed at step {first}", flush=True)
    mastery = curriculum == "mastery"
    for s in range(first, steps + 1):
        # Only the yes/no answer is ever trained; nothing about the scene is supervised.
        top = cfg.max_train_n
        if mastery:
            max_n = min(top, 3 + len(log.mastered))
        else:
            max_n = min(top, 3 + int((top - 2) * s / (0.6 * steps))) if curriculum else top
        probs = W.batch(rng, batch, ns=tuple(range(2, max_n + 1)))
        cur_lr = lr * min(1.0, s / 200) * (0.5 * (1 + math.cos(math.pi * s / steps)) * 0.9 + 0.1)
        toks, y, mask = encode_train(cfg, probs, rng) if cfg.encoding in ("ids", "slotted") else \
            (encode(cfg, probs), None, None)
        if y is None:  # older absolute-position networks: one question per sequence
            y = np.zeros(toks.shape[:2], dtype=np.int32); y[:, -1] = W.labels(probs)
            mask = np.zeros(toks.shape[:2], dtype=np.float32); mask[:, -1] = 1.0
            if cfg.kind == "slots":
                y, mask = y[:, cfg.prem_len - cfg.k_slots:], mask[:, cfg.prem_len - cfg.k_slots:]
        side = _door(s, steps) if getattr(cfg, "slot_side_door", False) else 0.0
        if force_side is not None:  # e.g. 0.0 to keep the side door shut throughout
            side = force_side
        params, opt, loss = _step(params, opt, jnp.asarray(toks), jnp.asarray(y), jnp.asarray(mask),
                                  cur_lr, cfg, side)
        if after_step is not None:
            params = after_step(params)
        if mastery and s % MASTERY_EVERY == 0 and max_n not in log.mastered:
            if composes(max_n, s) if judge == "composed" and max_n >= 5 else \
                    by_size(params, cfg, seed + 5000 + s, 1000, (max_n,))[max_n]["all"] >= MASTERED:
                log.mastered[max_n] = s
                if verbose:
                    print(f"  [{cfg.kind}] step {s:>5}  mastered {max_n} letters", flush=True)
        if s % log_every == 0 or s == steps:
            acc = accuracy(params, cfg, val)
            log.steps.append(s); log.loss.append(float(loss)); log.acc.append(acc)
            if verbose:
                extra = (f"  side door {side:.2f} (val acc with door at that opening "
                         f"{accuracy(params, cfg, val, side):.3f})") if getattr(cfg, "slot_side_door", False) else ""
                if getattr(cfg, "position_questions", 0.0) > 0:
                    extra += f"  position-question acc {position_accuracy(params, cfg, val[:1000]):.3f}"
                print(f"  [{cfg.kind}] step {s:>5}  loss {float(loss):.4f}  val acc {acc:.3f}{extra}", flush=True)
            if checkpoint:
                Path(checkpoint).parent.mkdir(parents=True, exist_ok=True)
                with open(checkpoint, "wb") as f:
                    pickle.dump({"cfg": cfg, "curriculum": curriculum, "judge": judge,
                                 "params": jax.tree_util.tree_map(np.asarray, params), "step": s,
                                 "opt": (int(opt[0]), *(jax.tree_util.tree_map(np.asarray, x) for x in opt[1:])),
                                 "rng": rng, "log": log}, f)
            if acc >= target and s >= 1000 and not (getattr(cfg, "slot_side_door", False) and side > 0) \
                    and (judge == "all" or top < 5 or composes(top, s)):
                break
    if cfg.encoding == "slotted":
        log.by_size = by_size(params, cfg, seed + 9000)
    return params, log


def save(path: Path, cfg: NetConfig, params, log: TrainLog) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"cfg": cfg, "params": jax.tree_util.tree_map(np.asarray, params), "log": log}, f)


def _fill_defaults(cfg: NetConfig) -> NetConfig:
    """Give a config saved before some options existed their default values."""
    if "encoding" not in cfg.__dict__:  # saved before these options existed
        object.__setattr__(cfg, "encoding", "absolute")
        object.__setattr__(cfg, "train_queries", 1)
        object.__setattr__(cfg, "max_train_n", 6)
    for name, default in (("train_queries", 1), ("max_train_n", 6), ("enc_bidirectional", False),
                          ("slot_layout", "free"), ("slot_iters", 3), ("slot_raw_values", False),
                          ("slot_side_door", False), ("position_questions", 0.0),
                          ("middle_questions", 0.0), ("report_only", False), ("cue_rate", 0.0),
                          ("cue_reliability", 1.0), ("cue_shared", 0.0),
                          ("cue_shared_middle", False), ("cue_ends", False)):
        if name not in cfg.__dict__:
            object.__setattr__(cfg, name, default)
    return cfg


def load(path: Path):
    with open(path, "rb") as f:
        blob = pickle.load(f)
    cfg = _fill_defaults(blob["cfg"])
    return cfg, jax.tree_util.tree_map(jnp.asarray, blob["params"]), blob["log"]
