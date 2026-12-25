# Imagination detector report

Verdict per subject, from behaviour, linear probes, and interchange interventions. See docs/IMAGINATION_DETECTOR.md for the method.

| subject | verdict |
|---|---|
| known positive: scene engine | standing scene |
| known negative: surface heuristic | no imagination |
| known on-demand: coordinate with an unused decoy copy | on-demand scene |
| known epiphenomenal: idle copy | epiphenomenal |
| plain transformer, trained on up to 7 letters | on-demand scene |
| plain transformer, up to 7 letters, middle questions rewarded | on-demand scene |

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

## known on-demand: coordinate with an unused decoy copy

**Verdict: on-demand scene.** Imagination on demand: there is no standing model of the scene, but when the question arrives the positions of the asked-about items are built and used.

- composition accuracy 1.00 (threshold 0.9)
- rank of the asked-about letter is decodable at layer 1 (probe 1.00)
- transplanting only the 4-dimensional probe-pattern subspace moves the answer 100% of the time, versus 48% for a random subspace
- version 1 of the detector (transplanting the probe's weight subspace) said: epiphenomenal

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

## known epiphenomenal: idle copy

**Verdict: epiphenomenal.** Scene information is present but idle: it can be decoded, yet editing it does not change the answer. Something else does the work.

- composition accuracy 1.00 (threshold 0.9)
- decodable rank information exists, but transplanting it does not move the answer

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

## plain transformer, trained on up to 7 letters

**Verdict: on-demand scene.** Imagination on demand: there is no standing model of the scene, but when the question arrives the positions of the asked-about items are built and used.

- composition accuracy 0.97 (threshold 0.9)
- rank of the asked-about letter is decodable at layer 2 (probe 0.82)
- transplanting only the 4-dimensional probe-pattern subspace moves the answer 71% of the time, versus 0% for a random subspace
- version 1 of the detector (transplanting the probe's weight subspace) said: epiphenomenal

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.997 |
| questions needing composition | 0.970 |
| questions about stated pairs | 1.000 |
| same answer under 4 reshuffles | 0.993 |
| 7-letter worlds (never trained) | 0.911 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 0 | X | **0.20** | 0.19 | 0.59 |
| 0 | Y | **0.20** | 0.20 | 0.60 |
| 0 | scene | **0.21** | 0.21 | 0.60 |
| 1 | X | **0.34** | 0.21 | 0.59 |
| 1 | Y | **0.35** | 0.20 | 0.60 |
| 1 | scene | **0.31** | 0.31 | 0.60 |
| 2 | X | **0.82** | 0.20 | 0.59 |
| 2 | Y | **0.66** | 0.19 | 0.60 |
| 2 | scene | **0.35** | 0.32 | 0.60 |
| 3 | X | **0.81** | 0.19 | 0.59 |
| 3 | Y | **0.65** | 0.18 | 0.60 |
| 3 | scene | **0.39** | 0.32 | 0.60 |
| 4 | X | **0.81** | 0.20 | 0.59 |
| 4 | Y | **0.63** | 0.19 | 0.60 |
| 4 | scene | **0.38** | 0.32 | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 0 | 0.00 | 0.00 | 0.00 | 0.00 |
| 1 | 0.01 | 0.03 | 0.01 | 0.00 |
| 2 | 0.00 | 0.35 | 0.66 | 0.00 |
| 3 | 0.00 | 0.00 | 0.00 | 1.00 |
| 4 | 0.00 | 0.00 | 0.00 | 1.00 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 0 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
| 1 | 0.02 | **0.01** | 0.01 | 0.01 | 4 |
| 2 | 0.69 | **0.71** | 0.01 | 0.01 | 4 |
| 3 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
| 4 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |

## plain transformer, up to 7 letters, middle questions rewarded

**Verdict: on-demand scene.** Imagination on demand: there is no standing model of the scene, but when the question arrives the positions of the asked-about items are built and used.

- composition accuracy 0.99 (threshold 0.9)
- rank of the asked-about letter is decodable at layer 2 (probe 0.81)
- transplanting only the 4-dimensional probe-pattern subspace moves the answer 96% of the time, versus 1% for a random subspace
- version 1 of the detector (transplanting the probe's weight subspace) said: epiphenomenal

| behaviour | value |
|---|---|
| accuracy (5-letter worlds) | 0.992 |
| questions needing composition | 0.989 |
| questions about stated pairs | 0.982 |
| same answer under 4 reshuffles | 0.978 |
| 7-letter worlds (never trained) | 0.891 |

Linear probes for rank (chance 0.20). *scene* = after the premises, before the question.

| layer | site | probe | untrained copy | surface counts |
|---|---|---|---|---|
| 0 | X | **0.20** | 0.19 | 0.59 |
| 0 | Y | **0.20** | 0.20 | 0.60 |
| 0 | scene | **0.21** | 0.21 | 0.60 |
| 1 | X | **0.35** | 0.21 | 0.59 |
| 1 | Y | **0.36** | 0.20 | 0.60 |
| 1 | scene | **0.31** | 0.31 | 0.60 |
| 2 | X | **0.81** | 0.20 | 0.59 |
| 2 | Y | **0.81** | 0.19 | 0.60 |
| 2 | scene | **0.33** | 0.32 | 0.60 |
| 3 | X | **0.82** | 0.19 | 0.59 |
| 3 | Y | **0.79** | 0.18 | 0.60 |
| 3 | scene | **0.36** | 0.32 | 0.60 |
| 4 | X | **0.82** | 0.20 | 0.59 |
| 4 | Y | **0.78** | 0.19 | 0.60 |
| 4 | scene | **0.35** | 0.32 | 0.60 |

Transplant a whole site from a world with the opposite answer: share of answers that follow it.

| layer | scene | X | Y | ANS |
|---|---|---|---|---|
| 0 | 0.01 | 0.01 | 0.01 | 0.01 |
| 1 | 0.01 | 0.09 | 0.07 | 0.01 |
| 2 | 0.01 | 0.44 | 0.57 | 0.01 |
| 3 | 0.01 | 0.01 | 0.01 | 0.99 |
| 4 | 0.01 | 0.01 | 0.01 | 0.99 |

Move only x (y keeps its rank). Transplant at x's site: everything, only the rank probe's pattern subspace (where the activations vary with rank; used by the verdict), only its weight subspace (used by version 1), or a random subspace of equal size.

| layer | everything | pattern subspace | weight subspace | random subspace | dims |
|---|---|---|---|---|---|
| 0 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
| 1 | 0.04 | **0.02** | 0.02 | 0.01 | 4 |
| 2 | 0.96 | **0.96** | 0.02 | 0.02 | 4 |
| 3 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
| 4 | 0.01 | **0.01** | 0.01 | 0.01 | 4 |
