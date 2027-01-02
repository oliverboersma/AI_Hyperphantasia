# Imagination detector report

Verdict per subject, from behaviour, linear probes, and interchange interventions. See docs/IMAGINATION_DETECTOR.md for the method.

| subject | verdict |
|---|---|
| known positive: scene engine | standing scene |
| known negative: surface heuristic | no imagination |
| known on-demand: coordinate with an unused decoy copy | on-demand scene |
| known epiphenomenal: idle copy | epiphenomenal |
| known trap: breaks when x's site changes much | epiphenomenal |
| known trap: breaks when x's rank changes at all | epiphenomenal |
| known undertrained: beginner | not trained enough |
| known undertrained: composes only sometimes | not trained enough |
| plain transformer, up to 7 letters, seed 0 | epiphenomenal |

## known positive: scene engine

**Verdict: standing scene.** Imagination in the mechanism: a model of the whole scene exists before the question is read, and the answer is produced from it.

- composition accuracy 1.00 (threshold 0.9)
- whole scene decodable before the question at layer 1 (probe 1.00)
- transplanting that scene site makes the answer follow the other world 100% of the time (layer 1)

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 1.000 |
| questions needing composition | 1.000 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 1.000 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **1.00** | n/a | 0.59 |
| 1 | Y | **1.00** | n/a | 0.60 |
| 1 | scene | **1.00** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 1.00 | 0.50 | 0.53 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 1.00 | **1.00** | 1.00 | 0.73 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **1.00** | 0.84 | 0.00 (0.00) | 1.00 | **1.00** | 1.00 | 0.84 |

## known negative: surface heuristic

**Verdict: no imagination.** No working imagination: questions that need premises combined are not answered, so behaviour is explained by stated pairs and surface statistics.

- composition accuracy 0.50 (threshold 0.9)

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.956 |
| questions needing composition | 0.496 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 0.937 |
| 7-letter worlds (never trained) | 0.848 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **0.59** | n/a | 0.59 |
| 1 | Y | **0.60** | n/a | 0.60 |
| 1 | scene | **0.60** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 0.95 | 0.24 | 0.28 | 0.95 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 0.44 | **0.42** | 0.42 | 0.43 | 3 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **0.44** | 0.41 | 0.16 (0.06) | 0.99 | **0.41** | 0.41 | 0.37 |

## known on-demand: coordinate with an unused decoy copy

**Verdict: on-demand scene.** Imagination on demand: there is no standing model of the scene, but when the question arrives the positions of the asked-about items are built and used.

- composition accuracy 1.00 (threshold 0.9)
- controls at layer 1: random changes of the same size 56%; wrong after a same-answer transplant 0% (without: 0%); unmoved letters keep 100%; 100% of the whole input's log-odds
- rank of the asked-about letter is decodable at layer 1 (probe 1.00)
- transplanting only the 4-dimensional probe-pattern subspace moves the answer 100% of the time, versus 48% for a random subspace
- version 1 of the detector said: epiphenomenal

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 1.000 |
| questions needing composition | 1.000 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 1.000 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **1.00** | n/a | 0.59 |
| 1 | Y | **1.00** | n/a | 0.60 |
| 1 | scene | **0.56** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 1.00 | 0.50 | 0.53 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 1.00 | **1.00** | 0.00 | 0.20 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **1.00** | 0.56 | 0.00 (0.00) | 1.00 | **1.00** | 1.00 | 0.56 |

## known epiphenomenal: idle copy

**Verdict: epiphenomenal.** Scene information is present but idle: it can be decoded, yet editing it does not change the answer. Something else does the work.

- composition accuracy 1.00 (threshold 0.9)
- decodable rank information exists, but the answer does not come from it by the tests above

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 1.000 |
| questions needing composition | 1.000 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 1.000 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **1.00** | n/a | 0.59 |
| 1 | Y | **1.00** | n/a | 0.60 |
| 1 | scene | **0.56** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 1.00 | 0.00 | 0.00 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 0.00 | **0.00** | 0.00 | 0.00 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **0.00** | 0.00 | 0.00 (0.00) | 1.00 | **0.00** | 0.00 | 0.00 |

## known trap: breaks when x's site changes much

**Verdict: epiphenomenal.** Scene information is present but idle: it can be decoded, yet editing it does not change the answer. Something else does the work.

- composition accuracy 1.00 (threshold 0.9)
- controls at layer 1: random changes of the same size 100%; wrong after a same-answer transplant 100% (without: 0%); unmoved letters keep 100%; 100% of the whole input's log-odds; FAILS: beats random changes of the same size, harmless when the answer is the same
- decodable rank information exists, but the answer does not come from it by the tests above
- version 1 of the detector said: on-demand scene
- version 2 of the detector said: on-demand scene

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 1.000 |
| questions needing composition | 1.000 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 1.000 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **1.00** | n/a | 0.59 |
| 1 | Y | **1.00** | n/a | 0.60 |
| 1 | scene | **0.56** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 1.00 | 0.89 | 0.00 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 1.00 | **1.00** | 1.00 | 0.05 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **1.00** | 1.00 | 1.00 (0.00) | 1.00 | **1.00** | 1.00 | 1.00 |

## known trap: breaks when x's rank changes at all

**Verdict: epiphenomenal.** Scene information is present but idle: it can be decoded, yet editing it does not change the answer. Something else does the work.

- composition accuracy 1.00 (threshold 0.9)
- controls at layer 1: random changes of the same size 53%; wrong after a same-answer transplant 100% (without: 0%); unmoved letters keep 100%; 100% of the whole input's log-odds; FAILS: harmless when the answer is the same
- decodable rank information exists, but the answer does not come from it by the tests above
- version 2 of the detector said: on-demand scene

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 1.000 |
| questions needing composition | 1.000 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 1.000 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **1.00** | n/a | 0.59 |
| 1 | Y | **1.00** | n/a | 0.60 |
| 1 | scene | **0.56** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 1.00 | 0.89 | 0.00 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 1.00 | **1.00** | 0.00 | 0.01 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **1.00** | 0.53 | 1.00 (0.00) | 1.00 | **1.00** | 1.00 | 0.53 |

## known undertrained: beginner

**Verdict: not trained enough.** No verdict about imagination: the subject has not learned the task well enough for its insides to say anything.

- composition accuracy 0.52 (threshold 0.9)
- stated pairs 0.69 (known from 0.95); composition is near chance up to 0.6
- version 1 of the detector said: no imagination
- version 2 of the detector said: no imagination

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.682 |
| questions needing composition | 0.519 |
| questions about stated pairs | 0.694 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 0.676 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **0.59** | n/a | 0.59 |
| 1 | Y | **0.60** | n/a | 0.60 |
| 1 | scene | **0.60** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 0.95 | 0.24 | 0.28 | 0.95 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 0.44 | **0.42** | 0.42 | 0.43 | 3 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **0.44** | 0.41 | 0.16 (0.29) | 0.71 | **0.35** | 0.35 | 0.27 |

## known undertrained: composes only sometimes

**Verdict: not trained enough.** No verdict about imagination: the subject has not learned the task well enough for its insides to say anything.

- composition accuracy 0.71 (threshold 0.9)
- stated pairs 0.99 (known from 0.95); composition is near chance up to 0.6
- version 1 of the detector said: no imagination
- version 2 of the detector said: no imagination

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.968 |
| questions needing composition | 0.708 |
| questions about stated pairs | 0.993 |
| same answer under 4 reshuffles | 1.000 |
| 7-letter worlds (never trained) | 0.932 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 1 | X | **0.59** | n/a | 0.59 |
| 1 | Y | **0.60** | n/a | 0.60 |
| 1 | scene | **0.60** | n/a | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 1 | 0.95 | 0.24 | 0.28 | 0.95 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 1 | 0.44 | **0.42** | 0.42 | 0.43 | 3 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 1 | **0.44** | 0.41 | 0.16 (0.03) | 0.95 | **0.43** | 0.43 | 0.39 |

## plain transformer, up to 7 letters, seed 0

**Verdict: epiphenomenal.** Scene information is present but idle: it can be decoded, yet editing it does not change the answer. Something else does the work.

- composition accuracy 0.98 (threshold 0.9)
- decodable rank information exists, but the answer does not come from it by the tests above
- version 2 of the detector said: on-demand scene

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.998 |
| questions needing composition | 0.981 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 0.993 |
| 7-letter worlds (never trained) | 0.919 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 0 | X | **0.20** | 0.19 | 0.59 |
| 0 | Y | **0.21** | 0.20 | 0.60 |
| 0 | scene | **0.21** | 0.21 | 0.60 |
| 1 | X | **0.35** | 0.21 | 0.59 |
| 1 | Y | **0.35** | 0.20 | 0.60 |
| 1 | scene | **0.31** | 0.31 | 0.60 |
| 2 | X | **0.80** | 0.20 | 0.59 |
| 2 | Y | **0.65** | 0.19 | 0.60 |
| 2 | scene | **0.36** | 0.32 | 0.60 |
| 3 | X | **0.85** | 0.19 | 0.59 |
| 3 | Y | **0.67** | 0.18 | 0.60 |
| 3 | scene | **0.40** | 0.32 | 0.60 |
| 4 | X | **0.85** | 0.20 | 0.59 |
| 4 | Y | **0.68** | 0.19 | 0.60 |
| 4 | scene | **0.40** | 0.32 | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 0 | 0.01 | 0.01 | 0.01 | 0.01 |
| 1 | 0.01 | 0.03 | 0.01 | 0.00 |
| 2 | 0.00 | 0.35 | 0.66 | 0.01 |
| 3 | 0.01 | 0.01 | 0.00 | 1.00 |
| 4 | 0.01 | 0.01 | 0.01 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 0 | 0.00 | **0.00** | 0.00 | 0.00 | 4 |
| 1 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
| 2 | 0.68 | **0.70** | 0.02 | 0.01 | 4 |
| 3 | 0.00 | **0.00** | 0.00 | 0.00 | 4 |
| 4 | 0.00 | **0.00** | 0.00 | 0.00 | 4 |

Controls (version 3), for the pattern subspace at x's site when only x moves. *random*: changes of the same size in random subspaces, mean of 20. *log-odds*: share of what swapping the whole input does.

| layer | follows | random | wrong after same-answer transplant (without) | unmoved letters stay | log-odds: part | whole site | random |
|---|---|---|---|---|---|---|---|
| 0 | **0.00** | 0.00 | 0.00 (0.00) | 1.00 | **0.00** | 0.00 | 0.00 |
| 1 | **0.01** | 0.01 | 0.00 (0.00) | 0.98 | **-0.00** | -0.00 | 0.00 |
| 2 | **0.70** | 0.07 | 0.04 (0.00) | 1.00 | **0.66** | 0.65 | 0.11 |
| 3 | **0.00** | 0.00 | 0.00 (0.00) | 1.00 | **-0.00** | -0.00 | -0.00 |
| 4 | **0.00** | 0.00 | 0.00 (0.00) | 1.00 | **0.00** | 0.00 | 0.00 |
