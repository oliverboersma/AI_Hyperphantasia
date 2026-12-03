# Exercises: probes, patching and readers

You write the code; I review it. Each exercise builds one tool the plan in
`docs/PROBES_AND_SELF_REPORT.md` needs, in the order they depend on each other. Each has an answer
key from results already in the repository, so you can tell when you have it right. Put your code
in `experiments/yours/`, one file per exercise, and push it or paste it for review.

The scripts in `experiments/detector_followups/` are worked solutions. Attempt each exercise before
opening them.

## What you can use

From `hyperphantasia.detect`:

* `nets.load(path)` returns `(cfg, params, log)`.
* `nets.encode(cfg, problems)` returns token ids, one row per problem.
* `nets.forward(params, tokens, cfg)` returns `(logits, resid)`:
  * `logits` is `[B, 2]`, and argmax 1 means "yes, x is left of y";
  * `resid[l]` is the residual stream after layer `l`, `[B, L, d]`, for `l = 0 .. cfg.layers`.
* `nets.forward(params, tokens, cfg, layer, positions, values, proj)` patches before running on.
  At `layer`, each listed position becomes `cur + (values - cur) @ proj`:
  * `proj = jnp.eye(d)` replaces the vectors;
  * `proj = U @ U.T`, with orthonormal columns `U`, replaces only that subspace.
* `nets.roles(cfg)` gives the positions of the question tokens: `"X"`, `"Y"`, `"ANS"`, and
  `"scene"` (the last position before the question).
* `world.sample(rng, n)` returns one puzzle with `n` letters. It has `.order`, `.premises`,
  `.query = (x, y)`, `.rank` (letter to position) and `.answer`.
* `world.rank_counterfactual(p, rng)` gives the same puzzle with only x moved, past y, so the
  answer flips. It returns `None` when that is impossible.
* `world.labels(problems)` and `world.surface_features(p)` (what can be known about each letter
  without composing).
* `probes.fit(X, y, classes)` is a ridge-regularised linear probe that reports held-out accuracy.
  Write your own first (exercise 2), then compare.

Networks (`.cache/detect/`, 800 KB each; I can put copies in the repository if you work elsewhere):

* `plain7_seed0_steps12000_curriculum.pkl`: plain transformer, 4 layers, worlds of up to 7 letters.
* `plain7mid50_seed0_steps12000_curriculum.pkl`: the same, trained with middle questions rewarded.
* `plain-pos_seed0_steps8000_curriculum.pkl`: 5-letter worlds, trained to answer "is x at
  position k?" as well. This is reader B.

## 1. Behaviour by question type

On 20,000 fresh 7-letter puzzles, measure `plain7`'s accuracy on three kinds of question:

* **stated pair:** x and y adjacent;
* **composed, a letter at an end;**
* **composed, both letters in the middle.**

Then split the last kind by the pair of ranks.

*Answer key:* 0.998, 1.000 and 0.739. Ranks 2 and 4: 0.484. Ranks 1 and 5: 0.894.

*What it teaches:* most questions in this test bed can be answered without composing. Know what
your benchmark can be passed by.

## 2. A linear probe, and its controls

At x's site (`roles(cfg)["X"]`), for each layer, fit a linear classifier from the residual vector
to x's rank. Write it yourself: least squares or logistic regression, with held-out data. Report
held-out accuracy next to two controls:

* the same probe on an untrained network (`nets.init(cfg, 99)`);
* a probe on surface features alone.

*Answer key (5-letter worlds, from `results/plain7/imagination_report.md`):* layer 2 about 0.82,
untrained copy about 0.20, surface counts about 0.59.

*What it teaches:* an accurate probe says the information is there, and nothing about whether it
is used.

## 3. Activation patching, layer by layer

Make "move only x" pairs with `rank_counterfactual` on 7-letter worlds. Keep the pairs `plain7`
answers correctly in both worlds. For each layer, run the base puzzle with x's site replaced by
its value from the source puzzle, and report how often the answer follows the source.

*Answer key:* layers 0 to 4 give 0.000, 0.033, 0.715, 0.000, 0.000. The middle-weighted network
gives 0.899 at layer 2.

*What it teaches:* where the deciding information sits, and when it moves on. Ask yourself why
layer 3 gives zero.

## 4. Patch only what the probe reads

Take your layer-2 rank probe's weight vectors and orthonormalise them (QR) into `U`. Patch only
that subspace (`proj = U @ U.T`). Compare with a random subspace of the same size.

*Answer key (5-letter worlds):* the probe's subspace about 0.01 to 0.02, a random subspace about
0.03 to 0.04, and the whole site 0.69 (`plain7`) or 0.96 (middle-weighted).

*What it teaches:* the core dissociation. The probe is accurate, and what it reads is not what the
answer uses.

## 5. Find what is used: alignment search

Learn a one-dimensional subspace `U` (one unit vector, `d × 1`) at x's site, layer 2. Patching only
`U` from the source should make the answer follow the source. Parametrise `U` as the normalised
free vector, take the loss as cross-entropy against the source answer, and train with Adam. Test
on held-out pairs whose answers differ.

*Answer key:* about 0.65 for `plain7` and 0.82 for the middle-weighted network. A random
direction gives about 0.11 to 0.16. Two directions give about 0.71 and 0.86.

*What it teaches:* what a causal variable looks like when you search for it directly.

## 6. First new measurement: how much of the used direction can the probe see?

For the direction `u` from exercise 5 and the probe subspace `U_p` from exercise 4, compute
`|U_p.T @ u|²`: the share of `u` that lies inside what the probe reads. Compare with random
directions. Then explain the result:

* Is `u` itself a good rank predictor (check the rank correlation of `H @ u`)?
* If it is, why did a 0.82-accurate probe not weight it?

*Answer key:* none yet. This is the first number of the new project. If the share is small,
"accurate but decoupled" is shown at the level of geometry, not just behaviour.

## 7. Reader B: a self-report that shares the code

On `plain-pos`, find the alignment-search direction from left-of questions (exercise 5's code),
and the one from position questions. Measure their overlap. Then set the left-of direction to its
mean value at rank 0, and check what the network reports when asked "is x at position 0?".

*Answer key (`das_plain_pos.out.txt`):* overlap 0.89 to 0.93. Setting the direction makes the
network report position 0 at 0.98 for one direction and 1.00 for two.

## 8. Reader C: train a self-report into a network that never had one

This is the open experiment. Take `plain7` (left-of questions only). Fine-tune it to also answer
"is x at position k?" (the `position_questions` option in `nets.NetConfig`). Measure the new
report's coupling to the old direction `u` and its leakage, as defined in the plan, under three
variants:

* all weights trainable;
* only the last layers trainable;
* report questions positioned so that they cannot see x's site.

The vocabulary grows by 8 tokens (a marker and the digits), so the embedding table needs new rows
before fine-tuning. We will design the details together once exercises 1 to 6 work. Predictions get written down
before it runs.

## Review

For each exercise, send:

* the code;
* the numbers next to the answer key;
* one sentence on anything that did not match.

I will look for:

* leakage between training and test data;
* missing controls;
* scoring on the wrong subset (for example, pairs whose answer cannot change);
* claims the numbers do not support.
