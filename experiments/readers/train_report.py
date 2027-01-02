"""Reader C: train a self-report into plain7 after the fact (docs/REVIEW_PLAN.md, step 8).

plain7 learned only "is x left of y?". This fine-tunes it to also answer "is x at position k?",
with left-of questions kept in the mix (position_questions=0.5, as for reader B). The vocabulary
grows by 8 tokens: a marker, then the digits 0-6. The marker starts as a copy of the question
mark's embedding, and the digits start random.

Variants:
  head  Held fixed: blocks 0 and 1, the position table, every old token's embedding, and the marker.
        So x's site up to layer 2 is exactly what it was in plain7, in both kinds of question (the
        digit comes after x and cannot reach it). Blocks 2 and 3 and the readout train: the report
        must be built from the features the left-of answer already uses.
  full  Everything trains.

Step 8b: is the added report faithful because it reuses the circuit that already carries x's
coordinate to the answer? These variants hold the same part fixed as "head", but re-initialise
blocks 2 and 3, so there is no circuit to reuse. They train at the from-scratch learning rate.
  fresh        Trained on position questions only (left-of questions stay as context, unscored;
               every extra question is a position question).
  fresh-mixed  Trained on both kinds of question, so a new left-of answer and a new report grow
               together on the fixed features.

Step 10: the "head" set-up, plus a cue (one more token, CUE) in the second question block of half
the training sequences: "CUE x k", a statement that x is at position k. The variant sets how often
the cue states x's true rank; otherwise it states a random wrong rank.
  cue1    always true
  cue0.7  true 70% of the time
  cue0    a uniformly random rank (no information; the control)

Step 13b: as cue1, but in half the cue sequences the third block asks "is x left of y?" about the
cued letter instead of a position question, so the behaviour can learn to use the cue as well.
  cue1-shared
Step 13d: as cue1-shared, but those left-of questions are about two interior letters at least two
apart, one of them cued, so the cue can change the answer.
  cue1-shared-mid
Step 17: a cue trusted only where it names an end. When x is at an end, the cue states its rank
80% of the time and otherwise the other end, and the report is trained on what the cue says, not
on the world. When x is inside, the cue states a random inside rank and the report is trained on
the world. So at the ends, where the network's own coordinate is already sharp, the report is
pushed to take its answer from the context instead.
  cue-ends

    python experiments/readers/train_report.py VARIANT [STEPS]

BASE=CHECKPOINT starts from another plain 7-letter network instead of plain7 (step 12); the output
name then carries the base's seed.
"""

import dataclasses
import os
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hyperphantasia.detect import nets, world as W  # noqa: E402

SOURCE = Path(os.environ.get("BASE", ROOT / ".cache/detect/plain7_seed0_steps12000_curriculum.pkl"))
FROZEN_BLOCKS = 2  # resid[2], "layer 2", is the output of blocks 0 and 1


def extended(cfg0, p0, **changes):
    cfg = dataclasses.replace(cfg0, **{"position_questions": 0.5, **changes})
    marker, digit0 = cfg.position_tokens()
    n_new = 9 if cfg.cue_rate > 0 else 8  # marker, digits 0-6, and CUE
    assert marker == cfg0.vocab and cfg.vocab == cfg0.vocab + n_new
    tok = np.asarray(p0["tok"])
    new = np.random.default_rng(0).normal(size=(n_new, cfg.d)).astype(tok.dtype) * 0.5
    new[0] = tok[W.QMARK]
    params = jax.tree_util.tree_map(jnp.asarray, dict(p0))
    params["tok"] = jnp.asarray(np.concatenate([tok, new]))
    return cfg, params


def holder(params, n_fixed_tokens):
    fixed_tok = params["tok"][:n_fixed_tokens]
    fixed_blocks = list(params["blocks"][:FROZEN_BLOCKS])
    fixed_pos = params["pos"]

    def hold(p):
        p = dict(p)
        p["tok"] = p["tok"].at[:n_fixed_tokens].set(fixed_tok)
        p["blocks"] = fixed_blocks + list(p["blocks"][FROZEN_BLOCKS:])
        p["pos"] = fixed_pos
        return p

    return hold


if __name__ == "__main__":
    variant = sys.argv[1]
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    cfg0, p0, _ = nets.load(SOURCE)
    cues = {"cue1": 1.0, "cue0.7": 0.7, "cue0": 1 / 7}
    changes = {"fresh": {"position_questions": 1.0, "report_only": True}}.get(variant, {})
    if variant in cues:
        changes = {"cue_rate": 0.5, "cue_reliability": cues[variant]}
    if variant == "cue1-shared":
        changes = {"cue_rate": 0.5, "cue_reliability": 1.0, "cue_shared": 0.5}
    if variant == "cue1-shared-mid":
        changes = {"cue_rate": 0.5, "cue_reliability": 1.0, "cue_shared": 0.5, "cue_shared_middle": True}
    if variant == "cue-ends":
        changes = {"cue_rate": 0.5, "cue_reliability": 0.8, "cue_ends": True}
    cfg, params = extended(cfg0, p0, **changes)
    lr = 1e-3
    if variant.startswith("fresh"):
        params["blocks"] = list(params["blocks"][:FROZEN_BLOCKS]) + list(nets.init(cfg, 21)["blocks"][FROZEN_BLOCKS:])
        lr = 2e-3
    hold = holder(params, cfg0.vocab + 1) if variant in ("head", "fresh", "fresh-mixed", "cue1-shared", "cue1-shared-mid", "cue-ends", *cues) else None
    stem = "plain7" if "BASE" not in os.environ else SOURCE.stem.split("_steps")[0]
    out = ROOT / f".cache/readers/{stem}_report_{variant}_steps{steps}.pkl"
    print(f"reader C ({variant}): fine-tuning {SOURCE.name} for {steps} steps -> {out.name}", flush=True)
    params, log = nets.train(cfg, steps=steps, lr=lr, seed=11, curriculum=False, log_every=500,
                             init_params=params, checkpoint=out.with_suffix(".ckpt"), after_step=hold,
                             target=1.01)
    if hold is not None:  # check that the fixed part really stayed fixed
        assert all(np.allclose(np.asarray(a), np.asarray(b)) for a, b in zip(
            jax.tree_util.tree_leaves(params["blocks"][:FROZEN_BLOCKS]),
            jax.tree_util.tree_leaves(p0["blocks"][:FROZEN_BLOCKS])))
    nets.save(out, cfg, params, log)
    print(f"saved {out}", flush=True)
