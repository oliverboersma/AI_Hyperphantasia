# Making sense of the results

This is an attempt to explain *why* the experiments came out as they did
([IMAGINATION_DETECTOR.md](IMAGINATION_DETECTOR.md)), and what that implies. It is reasoning, not
new data: each claim below says what supports it and what would refute it.

## The puzzle

Three things need explaining together:

1. **No standing scene.** Every plain transformer that learned the task built no model of the
   whole scene before the question. Each composed an answer at the asked-about letters when the
   question arrived.
2. **Forcing one blocks learning.** Four designs that force a scene through slots before the
   question never learned. The same parts without the bottleneck learned at normal speed.
3. **Shared on-demand codes.** Independently trained networks invent on-demand codes that are
   largely rotations of one another.

## The central idea: a standing scene is an amortisation

A standing mental model is a cache. Building it costs work up front: here, placing every letter,
which means composing the whole chain. It pays off only if that work is reused, by many
questions, by actions, by simulation, or after the original information is gone.

In our task none of that holds:

* **One question.** Each puzzle asks one yes/no question about two letters (four during training).
* **The premises stay visible.** The question tokens can attend to every premise directly.
* **Only part of the scene is needed.** One question needs the relation between two letters, not
  the whole order.

So the cheapest sufficient computation is to compose on demand: when the question names x, look up
x's premises and their neighbours, and compare with y. Gradient descent finds the cheapest
sufficient computation, so that is what all three networks did.

This reframes the original question. Whether a system "has imagination" may be less a fixed
property of its architecture than a strategy it adopts when imagination pays: when a scene is
queried densely and unpredictably, manipulated, or must outlive its source. That is a familiar
picture of human imagery too. People with aphantasia solve these puzzles well by working out
relations as needed, while vivid imagery earns its keep in memorisation (the method of loci),
rehearsal and mental simulation, all of which reuse one scene many times.

## Why on-demand is also easier to *learn*

Cost explains the preference, but not why the bottleneck networks failed completely. That needs
a learnability argument, and the evidence narrows it down.

* **On demand, the search starts with a foothold.** At initialisation the question's letter x and
  the premise letter x share an embedding, so the attention that matches them gets a usable
  gradient immediately. Once x's premise is found, its role (left or right of the sign) can be read
  off its position. The first useful circuit is short, and its pieces get signal straight away.
* **A standing scene in a bottleneck is a chicken-and-egg problem.** The encoder must write a code
  into a few vectors before the question exists, and the decoder must learn to read that code. At
  the start neither has anything to work with: a random code carries nothing the decoder can use,
  and a random decoder gives the encoder no signal about what to write.
* **The hard part is binding under compression.** Squeezing "a is left of b" into a slot shared with
  other tokens needs a role–filler binding scheme, which slot averaging does not provide for free.
  This matches how the controls came out. Restoring letter identity alone (raw embeddings in the
  slots) did not help, while removing the compression (letting the decoder see every token) restored
  learning at once. With one vector per token, binding comes free from position; with mixtures,
  it has to be invented.

## What the on-demand code probably is

*Revised after the alignment search at the end of this document. The first reading here, a
superposed set of x's neighbours, did not survive it.*

The evidence about seed 0's code at x's site, at layer 2, from the first round:

* It is causally decisive: transplanting it moves the answer 81% of the time.
* The linear rank probe's directions are not causal: transplanting only those does nothing (2%).
* Most of its effect lies in the span of "is letter L left of x?" directions (78%, against 38% for
  a random span of the same size).
* No single letter's direction is specific: editing y's own direction (18%) does no better than
  editing an uninvolved letter's (17%).

The first reading was that x's site holds a set of x's neighbours (the letters to its left and
right, each in its own embedding direction), y's site holds y's, and the answer reads the overlap.
That reading predicts that transplanting x's code from a world with a different order carries
that world's relations, so the answer becomes that world's own answer. It does so only 41% of
the time.

**Current reading: a coordinate, built on demand.** Alignment search finds that one direction of the
64 carries almost all of the site's effect. It holds x's place on the line as a number, sharp at the
two ends and crowded in the middle, and the network compares it with y's place. The linear probe's
rank directions missed it. The 26 membership directions caught most of it because a
direction that orders the letters correlates with every "is L left of x?" relation.

Two older observations read differently now:

* **Seed differences.** Seed 1's code looked like nearness to an end. The alignment search on all
  three seeds confirms it and makes it precise. Every seed holds a coordinate. They differ in how
  much of the line its main direction resolves: one end (seed 2), both ends (seed 1), or both ends
  and a graded middle (seed 0).
* **Shared codes.** The rotation transfer between seeds fits a shared coordinate well: a single
  ordered axis is the natural object for this computation, so independent runs converge on it.

## How this fits other work

* **Othello-GPT** forms a standing, linearly decodable and causally used board state. That fits the
  amortisation view rather than contradicting it. In Othello every move is a question about the
  whole board, and the queries are dense and unpredictable, so maintaining the state is the cheapest
  solution. Our puzzles ask one sparse question at the end.
* **Plato's Key** swaps the key built at a subject token, which is also an on-demand construct at
  the point of use, and finds it transfers by rotation. Our transfer result is the same phenomenon in
  a reasoning task.
* **Diagrams and chain-of-thought.** Larkin and Simon's argument for diagrams is that they are
  external, standing representations, cheap to re-read. For a language model, chain-of-thought is
  exactly such a medium: once a line like `E < L < Y < P < D` is written, every later token can read
  it. That is also what Claude reported doing in the self-test. If this view is right, a language
  model's standing scene lives most naturally in the text it writes, not in a single internal state.

## What it means for the hyperphantasia architecture

The scaffold in [ARCHITECTURE.md](ARCHITECTURE.md) already externalises the scene (the possibility
space, the pictures, the proof graph) instead of hoping one forms inside the network. These results
support that choice: internal standing scenes are expensive to build and hard to learn, while
external ones are cheap and easy to check. They also suggest a refinement, *imagination on
demand*: build only the part of the scene that the current question needs, and pay for a full
standing scene only when it will be reused, for many questions, simulation, memorisation or
explanation.

## Predictions

Each of these would test the account, and most are cheap to run here:

1. **Dense questions produce a standing scene.** Interleave questions with the premises, so the state
   must be ready at every point (as in Othello). A scene should then appear at the premise positions,
   decodable and causally used.
2. **Removing access forces a scene, but only if it is learnable.** If the premises leave the
   question's view (a shrinking attention window, or the closing side door now training), a standing
   scene must form. Whether one does depends on giving the reader a foothold first. The side-door run
   tests this: if the decoder learns to read token-level features while the door is open, closing it
   should pull those features into the slots, and accuracy with the door shut should rise as it
   closes.
3. **The answer reads an overlap.** Transplanting the neighbourhood span at both x's and y's sites
   together should move the answer far more reliably than either alone, and close to always.
   (Derived from the neighbourhood reading, which the alignment search later disfavoured.)
4. **Language models compose on demand without a scratchpad.** With a single question after a static
   description, an LLM should decide at the question tokens. With chain-of-thought, the written chain
   should act as the standing scene, and editing it should change the answer.

## Pre-registered test: access × question type

This section was written before the runs it describes.

**A refinement of the account.** In a transformer, recomputing per question costs no extra time:
every position has the full depth, and the question tokens can always re-read the premises. So
"many questions" alone creates no pressure for a standing scene. What should matter is:

* **Access:** can the question still see the premises?
* **Demand:** does the question need a *global* fact (x's place in the whole line) or only a local
  relation (x versus y)?

The bottleneck network showed that removing access with only local questions produces a compressed
memory, not a scene.

**Design.** Train two networks on a mix of questions. Half are "is x left of y?"; half are "is x at
position k?", which needs x's place in the whole line. Evaluate with the usual detector on
left-of questions.

| | Local questions only (done) | Mixed with position questions (new) |
|---|---|---|
| Question sees the premises (plain transformer) | on-demand, not a coordinate | Prediction A: still no standing scene before the question; the code at x's site becomes coordinate-like (rank readable well above surface counts, rank directions causal) |
| Premises only through slots (side-door bottleneck) | compressed memory, not a scene | Prediction B: **the slots become a scene**: rank readable from the slots well above surface counts (above 0.8), and transplanting the slots carries the answer |

**How the result would bear on the account.**

* **B holds:** the account survives, refined. A scene forms when access is removed *and* the
  questions need global facts.
* **B fails** (the slots stay a non-scene memory even when position questions must be answered from
  them): the account is wrong about what makes a scene pay, at least for networks this size.
* **A fails** (a standing scene appears in the plain transformer): access does not matter the way
  the account says.

## Results of the pre-registered test

Both networks learned the position questions (5-letter worlds: plain 92.5%, bottleneck 85%), so
the manipulation worked (`results/access_x_demand/`).

| Prediction | Pre-registered criterion | Result |
|---|---|---|
| A: plain network, still no standing scene | scene-site transplant at baseline | **Held**: 4%, at baseline |
| A: plain network, code at x becomes coordinate-like | rank readable well above surface counts, rank directions causal | **Failed**: 58–68% (surface counts 59%); rank directions 6% vs 9% random |
| B: bottleneck slots become a scene | rank linearly readable from the slots above 0.8 | **Failed**: 51% (surface counts 60%), while transplanting the slots carries the answer (87%) |

Also, at x's own token, rank is no more readable when the question asks for x's position than when
it asks whether x is left of y (plain 71% in both; bottleneck 45% in both).

**Exploratory follow-up (not pre-registered).** A linear probe can miss a non-linear code, so a
small MLP probe was run (`experiments/detector_followups/mlp_scene_probe.py`). Because an MLP can
compute ranks itself, the baseline is the same probe on a raw, lossless encoding of the premises.

| Input to the MLP probe | Rank accuracy |
|---|---|
| Bottleneck slots, mixed questions | **0.83** |
| Bottleneck slots, left-of questions only | 0.66 |
| Untrained copy's slots | 0.34 |
| Raw premises (lossless one-hot) | 0.35 |

What the follow-up adds:

* **The probe is not doing the work.** On the raw premises it reaches only 0.35.
* **The slots hold more than surface counts.** Counts identify only the two ends of the line, which
  caps any probe on them at 0.60.
* **Global questions make the store more scene-like.** The bottleneck slots do hold a scene of
  positions in a non-linear code, and adding position questions raised it from 0.66 to 0.83.

**Reading.** As pre-registered, B failed, and the account as stated (a linearly readable scene forms
when access is removed and questions need global facts) is wrong. The exploratory result rescues its
idea in a different form. Removing access and adding global questions does produce a substantial
standing scene, encoded non-linearly. It is not yet shown to be the part of the slots the answer is
computed from (the slots as a whole are, at 87%). With access retained (the plain network), no
standing scene forms at all, whatever the questions. The next test is causal: find the non-linear
scene's directions (a learned rotation, or interventions guided by the MLP probe) and check that
editing them moves the answer.

## Causal test of the non-linear scene

`experiments/detector_followups/scene_edit.py`. The slots were edited by gradient steps on the MLP
rank probe until it read a counterfactual scene (x swapped with a letter beyond y, all other letters
kept), and the network then ran on the edited slots. Results for the bottleneck trained on mixed
questions, on 578 puzzles it answers correctly in both worlds:

| Edit to the slots | Answer follows the edit | Unmoved pair keeps its answer | "x at new position?" → yes |
|---|---|---|---|
| none | 0% | 100% | 4% |
| real slots of the counterfactual world (ceiling) | 100% | 72% | 94% |
| **guided by the real probe** | **22%** | 80% | **16%** |
| guided by a shuffled-label probe | 0% | 100% | 3% |
| random edit of the same size | 7% | 85% | 6% |

The edit worked on its own terms: afterwards the probe read the counterfactual ranks from the
slots 99% of the time, for a change of 14% of the slots' size.

* **The network partly follows the edited scene.** Probe-guided edits flip the answer about three
  times as often as random edits of the same size (22% vs 7%), and make "is x at its new position?"
  come out yes 16% of the time, against 6%. With 578 puzzles these gaps are far beyond chance.
* **Only partly.** The real slots of that world flip the answer every time.
* **Not selectively.** The edit disturbs answers about letters it did not move slightly more than a
  random edit does (80% vs 85% unchanged).
* **The left-of-only bottleneck shows the same pattern, a little weaker** (probe 0.67; flips 17%
  vs 8%).

**Reading.** The non-linear scene is partly the thing the network computes from: editing it moves
the answers the right way, but most of what drives them lies outside the directions the probe reads.
The forced store carries a scene of positions, partially used, mixed with other information the
answer also depends on. It is not a clean picture that the answer is read from.

## Where the answer is actually read from: alignment search

The probe-guided edit trusts the probe's directions. Distributed alignment search instead asks the
network which directions it uses. `das_slots.py` learns an orthonormal subspace of the flattened
slots (6 × 64 = 384 dimensions) such that transplanting only that subspace from a source world (the
same letters in a different order) makes the frozen network answer as the source world would.
Questions mix left-of and "is x at position k?". Interchange accuracy is measured on 2,000 held-out
pairs whose two answers differ.

| Transplant from the source world | Answer follows the source |
|---|---|
| all 384 dimensions | 0.862 |
| learned 8-dimensional subspace | **0.830** |
| learned 32 / 128 dimensions | 0.831 / 0.862 |
| random 8 / 32 / 128 dimensions | 0.172 / 0.195 / 0.341 |
| **everything except the learned 8** (376 dimensions, `das_complement.py`) | **0.188** |

Where the letter positions can be read (MLP rank probe; raw premises 0.35, all slots 0.83):

| Read from | k = 8 | k = 32 |
|---|---|---|
| the learned causal subspace only | 0.641 | 0.736 |
| everything else | 0.831 | 0.830 |

* **The network computes from a tiny code.** Eight directions out of 384 carry 96% of what the
  whole slots carry (0.830 of 0.862). Larger subspaces add almost nothing.
* **The readable scene is mostly idle.** The other 376 dimensions hold a scene the probe reads as
  well as from the full slots (0.83), yet swapping them alone barely moves the answer (0.188, about
  the level of 8 random dimensions and below 128 random ones). Base and source share their letters,
  so what differs between them is the order, and that order information outside the 8 directions
  goes unread.
* **The causal code is an ordering code, though not the most readable one.** Positions read from
  the 8 dimensions at 0.64, well above the raw premises (0.35), so the used code does carry the
  order, in a form a small probe decodes less easily than the network's own decoder does.
* **It is spread across slots.** Every slot holds part of the subspace (0.8 to 2.0 of its 8
  dimensions), and each learned direction has only about a third of its weight in its biggest slot
  (`das_structure.py`). It is not one letter per slot.

**Reading.** This explains the 22% from the probe-guided edit. The probe's directions lie mostly in
the large, readable, idle part of the slots and only leak into the 8 dimensions the answer depends
on. The forced store holds the order twice: once as a compact code the decoder uses, and once as a
redundant, easily readable copy it ignores. So a probe that finds a scene in a network does not show
that the network uses it. Here the scene a probe found was real but mostly a by-product, and the
scene the network used was much smaller than the one on display. One network and one seed; the
redundant copy might be a leftover of training through the side door, which the same search on
other runs could check.

## The on-demand code, read by alignment search

`das_plain.py` and `das_plain_coordinate.py`, on the plain transformer (seed 0), at x's site in
layer 2 (64 dimensions). It is the same search as for the slots, on the code the plain network
builds when the question names x.

**Size.** "Move only x" pairs (x swaps with a letter beyond y, so y keeps its place), on held-out
pairs whose answers differ:

| Transplant | Answer follows the other world | Random directions of the same size |
|---|---|---|
| the whole site | 0.816 | |
| 1 learned direction | **0.802** | 0.017 |
| 2 learned directions | 0.846 | 0.017 |
| 4 / 8 / 16 learned directions | 0.848 / 0.850 / 0.851 | 0.034 / 0.036 / 0.102 |

**Coordinate or relations?** The other world now has the same letters in a new order. A transplant
of x's code then predicts two different answers. If the code is a **coordinate**, the network
compares x's place in the other world with y's place in its own. If the code holds
x's **relations**, it gives the other world's own answer. Each hypothesis is scored on the pairs
where its answer differs from the base answer:

| Transplant | follows "relations" | follows "coordinate" |
|---|---|---|
| the whole site | 0.41 | **0.73** |
| 1 learned direction | 0.41 | **0.74** |
| 8 learned directions | 0.46 | **0.81** |
| 8 directions fitted to each hypothesis | 0.42 | **0.76** |

A first version of this comparison scored the pairs where the two hypotheses disagree. That was
confounded, because there the unpatched network already agrees with "coordinate" 85% of the time.

**The direction itself.** Its mean value for x at ranks 0 to 4 is +17.6, +4.5, +0.5, −4.4 and
−19.2 (standard deviations 3 to 5). Its rank correlation with x's rank is −0.93, against 0.79 for
the best linear guess from surface counts, and it keeps a correlation of −0.57 with rank once
surface counts are partialled out.

**Placing x by setting the number.** x's code is set to its mean value for rank r, everything
else is left alone, and the test counts how often the answer changes as if x sat at r. Only cases
where that must change the answer are counted:

| Directions set | r = 0 | 1 | 2 | 3 | 4 | overall |
|---|---|---|---|---|---|---|
| 1 | 0.95 | 0.57 | 0.12 | 0.59 | 0.97 | 0.75 |
| 2 | 0.98 | 0.59 | 0.46 | 0.57 | 0.98 | 0.80 |
| 4 | 0.98 | 0.60 | 0.47 | 0.58 | 0.98 | 0.81 |
| 1 random direction | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.002 |

* **The code is almost one number.** One direction out of 64 carries 98% of what the whole site
  carries. Two carry slightly more than the whole site, which also holds information that works
  against the transplant.
* **It is a coordinate.** A transplant carries x's place from the other world, and the network
  compares it with y's place in its own world (0.73 to 0.81). It does not carry the other world's
  relations (0.41 to 0.46).
* **It is composed, not counted.** The values come in rank order and track rank much better than
  surface counts do. They stay related to rank once those counts are removed.
* **It is a number line, sharp at the ends and blurry in the middle.** The ends lie far apart and
  the middle three ranks are crowded. Setting the number puts x at either end almost every time
  (95 to 98%), but into the middle much less often (12% with one direction, 46% with two). A
  second direction carries much of the middle, and more directions add nothing.

**Reading.** Asked about x, the plain transformer imagines one thing: where x sits on the line, as
a number. It then compares that with where y sits. It never builds the line, only the point it
was asked about. That is the smallest scene that answers the question, built when the question
arrives, which is what the amortisation account says an on-demand system should do.

This revises the first round's "not a coordinate". The linear rank probe's directions were simply
not the ones the network uses. Together with the slots, where the readable scene was the one not
used, probes and causal structure come apart in both directions here. It also bears on prediction A
of the pre-registered test: the left-of-only network already held a coordinate at x's site, which
the linear tools could not see. That puts the detector's fixed verdict, "something else", in
context, though the verdict stands as registered.

### Three seeds

The same two scripts on seeds 1 and 2 (`das_plain_seed{1,2}.out.txt`,
`das_plain_coordinate_seed{1,2}.out.txt`), at the same site:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Composition questions (from the battery) | 90.5% | 83% | 73% |
| Move only x: whole site / 1 learned direction / 2 | 0.82 / 0.80 / 0.85 | 0.88 / 0.89 / 0.92 | 0.62 / 0.60 / 0.64 |
| Reorder, whole site: relations / coordinate | 0.41 / **0.73** | 0.51 / **0.80** | 0.33 / **0.56** |
| Reorder, 8 learned directions: relations / coordinate | 0.46 / **0.81** | 0.53 / **0.91** | 0.33 / **0.60** |
| Main direction, mean value at ranks 0 to 4 | +17.6, +4.5, +0.5, −4.4, −19.2 | −16.9, +0.2, +0.3, +0.4, +19.9 | −3.6, −1.9, −1.7, −1.6, +10.6 |
| Its correlation with rank beyond surface counts | **−0.57** | 0.02 | 0.02 |
| Placement with 1 direction, r = 0 / 2 / 4 (overall) | 0.95 / 0.12 / 0.97 (0.75) | 1.00 / 0.70 / 1.00 (0.83) | 0.41 / 0.22 / 0.91 (0.49) |
| Placement with 2 directions, r = 2 (overall) | 0.46 (0.80) | 0.86 (0.90) | 0.29 (0.54) |

* **Robust: a low-dimensional coordinate.** In every seed, one or two directions carry the whole
  site's effect, and a transplant carries x's place rather than the other world's relations.
* **Not robust: how much of the line the main direction resolves.** Seed 2's marks only the last
  letter. Seed 1's marks both ends and is flat in the middle. Seed 0's marks both ends and grades
  the middle.
* **The ends need no composing.** In every puzzle, the first letter is the only one never stated to
  be right of anything, and the last the only one never stated to be left of anything
  (`ends_from_counts.py`). So an end detector is a surface count. That is why seeds 1 and 2's main
  directions carry nothing beyond surface counts (0.02), while seed 0's graded middle does (−0.57).
* **The ranking matches composition.** One end, both ends, then both ends and a graded middle: in
  the same order as the three seeds' composition scores (73%, 83%, 90.5%). The match is not exact
  once a second direction is included. Seed 1's second direction places middle letters better than
  seed 0's (86% vs 46%), although seed 1 composes less well overall.

**Reading.** All three networks answer by turning the asked-about letter into a position on a line,
built when the question names it. Training decides how much of that line gets built. The cheap
part, which end a letter is at, can be read straight off the premises, and every seed builds at
least some of it. The middle needs real composition, and the seeds differ in how much of it they
put into the coordinate. They also differ in how well they compose overall.

### Trained with position questions

`das_plain_pos.py`, on the plain transformer trained on a mix of left-of and "is x at position k?"
questions (the network of the pre-registered test). Questions come second, after a dummy left-of
question, as in training. The site is x in that question, at layer 2. Position questions need x's
place in the whole line, so the expectation was a main direction that resolves the middle.

| | |
|---|---|
| Left-of, move only x: whole site / 1 learned direction / 2 / 8 | 0.86 / 0.77 / 0.86 / 0.87 (random 1 direction: 0.06) |
| Left-of, reordered world: relations / coordinate (whole site) | 0.48 / **0.79** |
| Position questions, source moves x: whole site | 0.75 |
| … 1 direction learned on **left-of only** / on position questions / random | **0.59** / 0.59 / 0.08 |
| … 2 directions learned on **left-of only** / on position questions / random | **0.74** / 0.75 / 0.08 |
| Overlap of the left-of-learned and position-learned subspaces, 1 / 2 dims (random) | **0.89** / **0.93** (0.003 / 0.07) |
| Main direction, mean at ranks 0 to 4 (left-of site) | +11.9, −3.1, −2.9, −3.0, −15.4 |
| Same, at the position-question site | +12.0, −3.1, −2.8, −2.9, −15.3 |
| Its correlation with rank beyond surface counts | 0.01 |

Placement, with x's code set to its mean for rank r, on cases where the answer must change:

| | r = 0 | 1 | 2 | 3 | 4 | overall |
|---|---|---|---|---|---|---|
| Left-of, 1 left-of-learned direction | 0.98 | 0.37 | 0.59 | 0.58 | 0.94 | 0.77 |
| Left-of, 2 directions | 1.00 | 0.56 | 0.61 | 0.53 | 1.00 | 0.82 |
| "Is x at position r?" becomes yes, 1 left-of-learned direction | 0.98 | 0.30 | 0.47 | 0.30 | 0.69 | 0.55 |
| … 2 left-of-learned directions | 1.00 | 0.47 | 0.59 | 0.48 | 1.00 | 0.71 |
| "Is x at its real position?" becomes no, 2 left-of-learned directions | 1.00 | 0.70 | 0.69 | 0.71 | 1.00 | 0.82 |
| Either question, random direction | 0.00 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |

The subspace learned on position questions gives the same placement (0.72 and 0.83).

* **One number line for both kinds of question.** The directions the network uses for "is x left
  of y?" and for "is x at position k?" nearly coincide (overlap 0.89 to 0.93). Each works on the
  other's questions as well as on its own. Setting the number learned from left-of questions alone
  makes the network say x is at position 0 every time, and no longer at its real position.
* **x's code does not depend on the question.** It takes the same values whichever question is
  being asked, although x's site can see the question's first token.
* **The expected change did not happen.** The main direction does not resolve the middle. It marks
  the two ends, as seed 1's does, and carries nothing beyond surface counts (0.01). The middle sits
  in a second direction. With it, placement into the middle reaches about 0.5 to 0.6 for both
  question types, against 0.3 to 0.47 with the main direction alone for position questions.
* **Prediction A, revisited.** It said x's code would become coordinate-like, with rank readable
  well above surface counts. It is a causal coordinate, shared across question types, but its main
  axis is a surface-level end detector. The composed part is a separate, weaker axis.

**Reading.** Asking global questions did not make the network build the line. It still builds
only x's point, on demand, and then reads that one point for whatever is asked. The cheap part
(which end) and the composed part (where in the middle) live on separate axes.

**Limits.** Setting a mean value is a blunt intervention.

### Where the middle comes from: two routes, and a gap

The coordinates are blurry in the middle, yet seed 0 answers almost everything. `middle_source.py`
asks which positions carry the deciding information. It uses "move only x" pairs answered correctly
in both worlds, with the source premises written into the base world's slots, so that the padding
masks match and transplanting every position reproduces the source run exactly. Pairs are split by
where x lands in the source world, and by whether that world's answer is **stated** or must be
**composed**. A stated answer is one where x and y are adjacent; the premises are exactly the
adjacent pairs.

Seed 0, transplants at layer 2. The table gives the share of answers that follow the source world:

| Transplant | x at an end, stated | x at an end, composed | x in the middle, stated | x in the middle, composed |
|---|---|---|---|---|
| x's site | 0.96 | 0.97 | 0.41 | 0.49 |
| y's site | 0.50 | 0.09 | 0.36 | 0.01 |
| x and y | 1.00 | 1.00 | 1.00 | 0.99 |
| the premises | 0.00 | 0.00 | 0.00 | 0.00 |

Accuracy on fresh 5-letter questions, without transplants:

| | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| Stated pair | 0.997 | 0.874 | 0.858 |
| Composed, a letter at an end | 0.999 | 1.000 | 0.983 |
| Composed, both letters in the middle (ranks 1 and 3) | **0.902** | **0.753** | **0.692** |

* **Route 1: the coordinate at x.** It carries every case where x lands at an end, whether that
  answer is stated or composed (0.96 to 0.97).
* **Route 2: a stated-pair lookup at y.** y's site carries the answer only when a premise states it
  (0.36 to 0.50 for stated cases, 0.01 to 0.09 for composed ones). With both letters known there,
  it reads the premise that names them.
* **Nothing is read late.** After layer 2, the premises no longer matter (0.00). Everything the
  answer needs is at x's and y's sites by then.
* **The gap.** A question with a letter at an end needs no composing: if x is first, the answer is
  yes whatever y is. Ends and stated pairs together answer 90% of 5-letter questions without
  combining premises at all. The rest are composed questions about two middle letters, which
  neither route serves. There every network is at its worst (0.90, 0.75, 0.69). Seed 0's 90% fits
  its graded middle (ranks 1 and 3 sit at +4.5 and −4.4, with spreads of about 4).
* **Seeds 1 and 2 lack route 2.** They do worse on stated pairs (0.87, 0.86) than on composed
  questions with an end letter (1.00, 0.98). Their transplant tables show the same: y's site
  carries little.

**Reading.** In 5-letter worlds most of the accuracy comes from two shortcuts the premises allow
without composition: which end a letter is at, and which pairs are stated. Composition shows up
only where it is unavoidable, in seed 0's graded middle, and there it is imperfect. Two
consequences follow:

* **The test bed rewards shortcuts.** Questions that need real composition are a tenth of
  5-letter questions. Longer worlds, scored by question type, would test imagination much harder.
* **The two "senses" are separate.** One builds a position for the letter asked about, the other
  looks up a stated relation. They live at different places in the network, and the answer
  combines them. That is a small mechanical version of the reasoning path's idea of several
  channels that are bound together.

### Longer worlds: a number line with a flat middle

In 7-letter worlds (the most the encoding allows), 29% of questions are composed questions about two
middle letters, against 10% in 5-letter worlds. Gaps of up to four letters occur. Scored by question
type (`middle_source.py` with `N_LETTERS=7`):

| | seed 0 | seed 1 | seed 2 | trained on up to 7 letters |
|---|---|---|---|---|
| Stated pair | 0.940 | 0.805 | 0.747 | 0.998 |
| Composed, a letter at an end | 0.995 | 1.000 | 0.958 | 1.000 |
| Composed, both letters in the middle | **0.642** | **0.588** | **0.549** | **0.739** |
| ... 2 apart | 0.601 | 0.554 | 0.541 | 0.674 |
| ... 3 apart | 0.648 | 0.584 | 0.542 | 0.755 |
| ... 4 apart | 0.751 | 0.696 | 0.586 | 0.898 |

The first three columns are the 5-letter-trained seeds, on worlds they never saw. The last is a new
plain transformer trained with the same curriculum on worlds of up to 7 letters (12,000 steps,
validation accuracy 0.973). Its 5-letter composed-middle accuracy is 0.956, better than any
5-letter-trained seed.

* **The shortcuts transfer and composition does not.** Questions with a letter at an end stay at
  0.96 to 1.00. Composed-middle questions fall toward chance.
* **Training on 7 letters helps, but does not close the gap.** The shortcuts become perfect, while
  composed-middle questions reach only 0.74.
* **The same two routes.** In the 7-letter network at layer 2, x's site carries the ends (0.91,
  0.92) but not the middle (0.39, 0.41). y's site carries stated pairs (0.72, 0.68) but not
  composed ones (0.18, 0.15). Both together carry everything (0.99 to 1.00), and after layer 2 the
  premises no longer matter.

**The coordinate, read by alignment search** (`das_plain.py`, `das_plain_coordinate.py`, 7-letter
network). One learned direction reaches 0.648 interchange accuracy, and two reach 0.710, which is
everything the whole site carries (0.715; random directions 0.11). It is a coordinate, not a
relation list (0.64 against 0.41 for k=8). Its mean value by x's rank:

| Rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Mean | 14.2 | 3.9 | 1.2 | 1.3 | 1.2 | −1.5 | −12.4 |

* **Five levels, not seven.** The ends are far out, the letters next to them are one step in, and
  ranks 2, 3 and 4 share one level (spread about 2). The correlation with rank beyond surface
  counts is −0.40.
* **Placement fails in the middle.** Setting the coordinate to rank r's mean moves the answer as it
  should 0.80 of the time for the ends, 0.58 for ranks 1 and 5, and 0.16 to 0.33 for ranks 2 to 4.
  Two or four directions do not fix it (0.40 to 0.45 for ranks 2 to 4).

**The distance effect is a resolution effect** (`rank_pairs.py`). Composed-middle accuracy by the
pair of ranks, 7-letter worlds:

| Ranks | 1, 3 | 1, 4 | 1, 5 | 2, 4 | 2, 5 | 3, 5 |
|---|---|---|---|---|---|---|
| Trained on 7 letters | 0.776 | 0.741 | **0.894** | **0.484** | 0.756 | 0.750 |
| 5-letter seed 0 | 0.674 | 0.648 | 0.780 | 0.496 | 0.648 | 0.656 |
| 5-letter seed 1 | 0.595 | 0.602 | 0.707 | 0.520 | 0.562 | 0.583 |
| 5-letter seed 2 | 0.572 | 0.548 | 0.587 | 0.519 | 0.518 | 0.530 |

Ranks 2 and 4 are as far apart as ranks 1 and 3, yet they are at chance in every network. Both
letters then sit on the flat part of the coordinate. Any pair with a letter at rank 1 or 5, a level
the coordinate resolves, is well above chance, and ranks 1 and 5, both resolved, are the best.
Accuracy follows which levels exist, not the symbolic distance. The gap pattern in the first table
is this in disguise: wider gaps are more likely to include a resolved letter.

**Reading.** Even trained on 7-letter worlds, the plain transformer does not build a full number
line on demand. It builds a coarse one: ends, next-to-ends, and "somewhere inside". It answers well
wherever that resolution suffices, and guesses where it does not. That is the opposite of
hyperphantasia's claim, a detailed inner model built when asked. What gets built is just detailed
enough for the questions training rewarded, and the inner letters were never worth separating.

### Pre-registered: making the middle worth resolving

Written before training finished. The 7-letter network builds a coarse line (ends, next-to-ends,
"inside") and guesses on pairs of inner letters. If it builds only as much line as training
rewards, rewarding the inner letters should buy more line.

**Intervention.** The same training as the 7-letter network (plain transformer, seed 0, worlds of up
to 7 letters, curriculum, 12,000 steps) with `middle_questions=0.5`. Half of the training questions
are replaced, wherever the world allows, by composed questions about two middle letters: neither at
an end, at least two places apart. In 7-letter worlds that raises their share from 29% to 64%.
Evaluation uses the natural mix.

**Predictions of the "rewarded resolution" account**, on fresh 7-letter worlds:

1. **Behaviour.** Composed-middle accuracy rises from 0.74 to at least 0.90. Ranks 2 and 4 rise
   from 0.48 to at least 0.80. End and stated-pair questions stay at 0.98 or above.
2. **More levels.** On the learned one-dimensional coordinate at x's site (layer 2), the means for
   ranks 2, 3 and 4 become ordered, with each step at least one within-rank standard deviation.
   Placing x at ranks 2 to 4 with two directions succeeds at least 70% of the time (now 0.40 to
   0.45).
3. **Still on demand.** One question is asked per puzzle at test time, and the premises stay in
   view, so the amortisation account still favours composing on demand. The detector should find
   no standing scene: no decodable whole scene before the question that moves the answer when
   transplanted.

**How to read the outcomes.**

| 1 | 2 | Reading |
|---|---|---|
| holds | holds | The line is the network's general solution, and its resolution is set by what training rewards. |
| holds | fails | The middle is solved by something other than a finer line, such as a direct comparison of x and y. The line is a shortcut for the ends, not the core mechanism. |
| fails | — | Composing long chains is beyond this network at this size, whatever the reward. |

If 3 fails (a standing scene appears), the amortisation account is wrong for this case: dense
rewards for the hardest questions would be enough to build a scene, even with one question per
puzzle at test time.

### Result: the reward sharpens the line but adds no levels

The middle-weighted network (`*_plain7mid*` outputs in `experiments/detector_followups/`, detector
report in `results/plain7mid/`), on fresh 7-letter worlds:

| | baseline | middle-weighted | predicted |
|---|---|---|---|
| Composed, both letters in the middle | 0.739 | 0.796 | ≥ 0.90 |
| Ranks 2 and 4 | 0.484 | **0.518** | ≥ 0.80 |
| Stated pairs | 0.998 | **0.849** | ≥ 0.98 |
| Composed, a letter at an end | 1.000 | 1.000 | ≥ 0.98 |

| Coordinate at x, by rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|
| Mean, baseline | 14.2 | 3.9 | 1.2 | 1.3 | 1.2 | −1.5 | −12.4 |
| Mean, middle-weighted | 16.1 | 4.1 | −0.3 | −0.3 | −0.2 | −4.4 | −15.7 |
| Placement works, baseline (2 directions) | 0.94 | 0.51 | 0.45 | 0.40 | 0.40 | 0.53 | 0.92 |
| Placement works, middle-weighted (2 directions) | 1.00 | 0.94 | 0.45 | 0.44 | 0.48 | 0.93 | 1.00 |

* **Prediction 1 fails.** Every middle pair with a letter at rank 1 or 5 improved by 5 to 8 points,
  but ranks 2 and 4 stayed at chance.
* **Prediction 2 fails.** Ranks 2, 3 and 4 still share one level (means within 0.08 of each other,
  spread about 2.7). The reward sharpened the levels that already existed: the letters next to
  the ends became symmetric and placeable (0.94 and 0.93, up from 0.51 and 0.53).
* **Prediction 3 holds.** There is no standing scene. The scene site before the question decodes
  rank only at the untrained copy's level (0.33 to 0.36 against 0.32). The verdict is
  "epiphenomenal", as for the baseline: rank is readable at x's site (0.81), but transplanting the
  probe's rank subspace moves the answer only 2% of the time.
  *Correction (later):* that verdict is an instrument error. The detector transplants the span of
  the probe's weights. The span of its pattern (covariance times weights) contains the used
  direction almost exactly, and transplanting it moves the answer as often as the whole site does
  (`experiments/readers/probe_vs_used*.out.txt`; `docs/REVIEW_PLAN.md`, step 6).
* **One route instead of two.** x's site now carries almost everything. On 5-letter worlds,
  transplanting it moves the answer 96% of the time (baseline 69%), and one learned direction
  carries 0.82 of the move-x answers (baseline 0.65). The stated-pair lookup at y's site has
  gone (0.15 to 0.21, baseline 0.68 to 0.72), and with it the stated pairs the coordinate cannot
  resolve:

  | Stated pair, ranks | 0–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–6 |
  |---|---|---|---|---|---|---|
  | Baseline | 1.000 | 0.999 | 0.998 | 0.995 | 0.999 | 1.000 |
  | Middle-weighted | 0.998 | 0.901 | **0.639** | **0.654** | 0.897 | 0.994 |

  Rewarding hard middle questions cost the network the easy ones it had answered by reading the
  premise.

**Reading.** The network's line encodes the distance from the nearest end, up to one step: end,
next to an end, or inside. For 5-letter worlds that is a complete line (ranks 0 to 4), which is
why it was enough there. Extra reward made those levels cleaner but did not add a third.

This points to a limit of depth rather than reward. The coordinate is complete by layer 2: the
probe reads nothing at layer 1 (0.35) and the full code at layer 2 (0.81). Two layers allow two
things:

* **"I am an end."** This can be read from the premises directly: the first letter is never stated
  to be right of anything.
* **"My neighbour is an end."** One hop: x attends to its own premises and picks up what its
  neighbour has computed.

Rank 2 needs "my neighbour's neighbour is an end", which is one hop more. In the pre-registered
table this is the third row: composing longer chains is beyond this network, whatever the reward.
It now has a specific suspect, the number of layers before the comparison.

### Pre-registered: does depth buy levels?

Written before training. If the coordinate's resolution is set by how many hops fit before the
comparison, depth should add levels. If it is set by something else (width, training length, or
how hard multi-hop composition is to find by gradient descent), depth should not help.

**Intervention.** The middle-weighted 7-letter network (`middle_questions=0.5`, seed 0,
curriculum, 12,000 steps) trained with 6 and with 8 layers instead of 4. Nothing else changes.

**Predictions of the hop account**, on fresh 7-letter worlds, for the 8-layer network (the
6-layer network should lie between it and the 4-layer one):

1. **More levels.** On the learned one-dimensional coordinate at x's site, at the layer where the
   whole-site move-x transplant works best, ranks 2 and 4 each sit at least one within-rank
   standard deviation from rank 3. Placing x at ranks 2 to 4 with two directions succeeds at least
   70% of the time (4 layers: 0.44 to 0.48).
2. **Behaviour.** Ranks 2 and 4 are answered at 0.80 or better (4 layers: 0.52), and composed-middle
   questions at 0.90 or better (4 layers: 0.80).
3. **Later assembly.** The coordinate is completed later: the best layer for the x-site transplant
   is layer 3 or later (4 layers: layer 2).
4. **Still on demand.** No standing scene: the detector's verdict is not "standing scene".

If 1 and 2 fail while the deeper networks train to the same validation accuracy, depth is not the
limit, and the coarse line is what gradient descent finds for this task at this scale.

**Outcome: inconclusive.** Neither deeper network trained to the 4-layer accuracy (6 layers 0.845,
8 layers 0.863 after 12,000 steps; 0.881 after 12,000 more for 8 layers; 4 layers 0.969). The
8-layer network is worse on every middle pair, and at chance on ranks 2 and 4 (0.504). The
condition for reading predictions 1 and 2 was not met, so this says nothing about depth, only
that these settings do not train deeper networks well. Separately, a 4-layer network trained with
position questions does separate ranks 2 and 4 (0.68, one seed; `docs/REVIEW_PLAN.md`, step 8b).
That points at what training asks for rather than at depth.

## What could make this wrong

* **Hyperparameters.** The learning rate, initialisation and batch size were tuned for the plain
  transformer. "Hard to learn" might only mean "hard with these settings".
* **Sample size.** There is one seed per bottleneck design, and three for the plain transformer.
* **Weak supervision.** One answer bit per question. Richer feedback might make a standing scene
  easier to learn.
* **Measurement limits.** Linear probes and single-position transplants can miss non-linear or
  spread-out codes, so "no standing scene" means none that these tools can see. The tools did see
  the scene engine's scene, and the scene site after the premises is the only position in a causal
  model where a complete scene could live before the question.
* **The amortisation account is an interpretation.** Prediction 1 is the cleanest test. If dense
  questions still produce no standing scene, the account is wrong.
