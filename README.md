# AI Hyperphantasia

A reasoning path for AI models that **build mental models, view them through several "senses"
at once, and feel when something doesn't fit**. It is modelled on how people who think in vivid
imagery reason and memorise: hold a model in mind, walk around it, run it, check it against
itself, and learn from where the first impression was wrong.

> **Does it help a real language model? Not so far.** Two small models (Qwen2.5-3B and Phi-4-mini) were told to solve puzzles by drawing a mental model: draw a row that
> fits, then try to draw one that gives the opposite answer. They got 33% and 40% right. Told to think step by step in words, they got 41% and 57%. Guessing scores 33%. Most of
> their drawings were wrong, and changing a drawing did not reliably change the answer. Fresh copies of Claude made no mistakes with either way, so they cannot show a
> difference. **Training changes part of this.** After 1,920 lessons, Phi-4-mini reasons from its own drawings: change the drawing and the answer follows in 68 of 90 cases. It then beats the same model trained
> to answer at once (77% against 62%), but not the one trained to reason in words (85%). **Teaching it to check its drawing did not help.** On 480 new puzzles it got 71%, against 84% for words and 79% for drawing without checking. It
> noticed 95% of its own wrong rows, and then mostly drew the same wrong row again. The working prototype below reasons with exact code, not with a language model.
> **Splitting the work does help.** When the small model only *reads* and the exact engine *imagines*, 239 of 240 new puzzles with 12 things are right, and 90 of 90 with 20, against 201 and 61 for the best trained reasoner. At first
> it misread new kinds of story. After 1,280 short lessons in reading only, it gets 234 of 240 right in two kinds that no lesson had, against 158 before and 141 for the trained reasoner. On 124 public puzzles written by other people it makes no mistake, where the same model thinking in words gets 48 at best. Try it with `--local`.
> See steps 66 to 68, 71, 74 and 75 in [docs/REVIEW_PLAN.md](docs/REVIEW_PLAN.md).

> **Caught one imagining (4 billion weights, nothing trained).** Given only hints ("Frank writes a name in icing"), Qwen3-4B builds the place that nobody named, before any question. It can be read
> (97%, against 69% for the best guess from the words). Write in another place, and the answers move there: 88% of "who works there?" and 78% of "indoors? in a city?", against 5% and 40% for random changes
> of the same size. When it is told to lie about the place, its later answers follow the picture and not its words. Not everything worked: asked to "picture" a place reached by a journey, it says that it does, and holds nothing.
> Log, failures included: [RESULTS.md](RESULTS.md). One command: `sh experiments/imagination/reproduce.sh`.

* **Design:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers the idea, the reasoning loop,
  the signal bus, self-attunement, communication, the memory palace, the path to a native
  architecture ("Phantasm Slots"), evaluation, and limits.
* **What the project wanted, and what the evidence says:** [docs/WANTS.md](docs/WANTS.md).
* **Portable prompt:** [docs/PROTOCOL.md](docs/PROTOCOL.md) is the same path as instructions any
  language model can follow.
* **Working prototype:** the `hyperphantasia` package runs the full loop. It has no dependencies,
  and Claude is optional for open-ended language.

## The reasoning path

```
ATTUNE → ENVISION → GLANCE → REFRACT → ANIMATE → SETTLE → BIND → CHALLENGE → TRANSLATE → ATONE
```

| Stage | What happens |
|---|---|
| **Attune** | Recall the listener, my track record in this domain, lessons, and any problem of the same shape |
| **Envision** | Build a scene in which every entity and premise has a stable id and a source sentence; unreadable sentences become holes, not guesses |
| **Glance** | Form the first picture and read a tentative answer off it (System 1, kept on purpose) |
| **Refract** | Render the scene through independent channels: picture, possibility space, proof graph, Venn regions, simulation, causal links, timeline, memory palace |
| **Animate** | Run any dynamics forward |
| **Settle** | Decide over *all* possibilities: necessary / impossible / possible (with witness and counterexample) / inconsistent (with the minimal clash) / works / fails (with a repair) |
| **Bind** | Cross-check channels: agreement is corroboration, disagreement is dissonance (an internal fault) |
| **Challenge** | Confront the first impression with the counterexample search |
| **Translate** | Explain as a guided tour for this listener, at the confidence actually earned (an honesty check rejects overclaiming) |
| **Atone** | Store lessons from my own surprises, file the shape in the memory palace; on feedback, calibrate and blame the right stage |

## Quick start

```bash
pip install -e .
```

```bash
python -m hyperphantasia "The cup is left of the plate. The fork is left of the plate. Is the fork left of the cup?"
```

```
Not determined. It is possible that fork is left of cup, but not necessary.

I'm highly confident (confidence 95%).

Careful: the first picture that comes to mind makes it look settled. That picture fits the
premises, but it is not the only one.

An arrangement that fits every premise, where it holds:
    +-------+-------+-------+
    | fork~ |  cup~ | plate |
    +-------+-------+-------+
    ~ = blurry: position not fixed by the premises

Another that fits every premise, where it does not:
    +-------+-------+-------+
    |  cup~ | fork~ | plate |
    +-------+-------+-------+
```

Add `--trace` to see every stage of the reasoning path.

More examples:

```bash
python -m hyperphantasia "All artists are beekeepers. Some beekeepers are chemists. Does it follow that some artists are chemists?" --listener "words"
```

```bash
python -m hyperphantasia examples/tyre.txt
```

```bash
python -m hyperphantasia "The lamp is directly above the cup. The cup is left of the plate. The plate is in the same row as the cup. Where is the lamp relative to the plate?"
```

The tyre example is a procedure with a hidden ordering bug. The loop rehearses it, finds that
"Loosen the nuts" needs the car on the ground after "Jack up the car" has lifted it, proposes the
minimal fix, and lays out the corrected procedure as a memory-palace route.

From Python:

```python
from hyperphantasia import PhantasiaLoop, ListenerModel

loop = PhantasiaLoop(state_dir=".phantasia")          # self-model, calibration and palace persist
insight = loop.think("All cats are mammals. All mammals are animals. Are all cats animals?",
                     ListenerModel(prefers="words", expertise="expert"))
print(insight.status, insight.confidence)
print(insight.report())                               # the full reasoning path
loop.feedback(insight, correct=True)                  # extrinsic atonement / calibration
```

### With a small open model on your own machine

```bash
pip install -e ".[local]"
```

```bash
python -m hyperphantasia "Some people queue for a ferry. Mia got there well before Tom. Tom was already waiting when Zoe turned up. Raj arrived later than Mia. Did Mia arrive before Zoe?" --local
```

```
Yes. In every arrangement the premises allow, Mia comes before Zoe.
...
What is really fixed:
    first to last: Mia  <  Tom  <  Zoe; Mia  <  Raj
    Two things that no chain connects, going one way, could stand either way round.
```

Phi-4-mini reads the story twice, and a third time where the two readings differ, with a small add-on from `models/`, and the engine answers. It downloads about 8 GB the first time and needs 8 GB of memory, but no graphics card. This example took 14 seconds on four processor cores. It reads
stories about what comes before what, in its own kinds of story and in others: on 124 public puzzles written by other people it made no mistake (step 75). Where its readings do not agree, it says that it is less sure.

### With Claude (open-ended language)

```bash
pip install -e ".[claude]"
```

```bash
python -m hyperphantasia "On my desk the stapler sits to the left of the monitor, and my mug is somewhere left of the monitor too. Is the mug to the left of the stapler?" --claude --intuition --trace
```

Claude (`claude-opus-5-5`) reads the problem into a JSON-schema-constrained scene, gives a fast
verbal first impression as an extra channel, re-checks the scene when that impression disagrees
with the model, and rewrites the explanation for the listener. **The model decides the answer,
not the verbal guess**, and rewrites that overclaim certainty are rejected. Requests opt in to
server-side refusal fallback (`fallbacks: "default"`). This path is unit-tested against a stub
client and has not been run against the live API here.

## Results from the prototype

```bash
python examples/bench.py
```

```
Syllogisms (256 forms)
  first impression correct: 152/256 (59%); it accepts 104 invalid form(s)
  full imagination:         256/256 (100%), 0 invalid forms accepted

Ordering puzzles (400, independent brute-force oracle)
  first impression correct: 134/400 (34%)
  full imagination correct: 400/400 (100%)

Noisy perception: half the scenes have one premise read backwards (feedback after each)
                      accuracy  raw conf  calibrated  Brier raw  Brier calibrated
  first 100             79.0%     97.4%       83.0%     0.2036            0.1726
  last 400              80.5%     97.1%       78.9%     0.1889            0.1576
```

* Single-picture reasoning, the "aphantasic" baseline, cannot represent "undetermined" and
  accepts illusory inferences.
* The engine finds exactly the **24 classically valid syllogisms** (15 without existential
  import), and its two independent channels agree on all 256 forms (`tests/test_categorical.py`).
* When perception is silently corrupted, reasoning stays exact but answers go wrong. Feedback
  teaches the system how far to trust itself, and stated confidence drops from 97% to about the
  real 80%.

```bash
python -m pytest
```

This needs no network connection and downloads no model.

## Does imagination exist in the architecture, the mechanism, or neither?

[docs/IMAGINATION_DETECTOR.md](docs/IMAGINATION_DETECTOR.md) describes an instrument that answers
this for a neural network. It trains small transformers on hidden-order puzzles, using only the
yes/no answers, then asks three questions:

* **Behaviour:** can the network answer questions that need premises combined?
* **Representation:** can each item's position be read out of its activations, beyond what an
  untrained copy or surface counts give?
* **Causation:** if activations are transplanted from a world with the opposite answer, either
  whole or only the decoded "position" directions, does the answer follow?

The detector is calibrated first on a hand-built scene engine (it must say *imagination*) and a
surface-heuristic cheater (it must say *no*).

```bash
pip install -e ".[detect]"
```

```bash
python -m hyperphantasia.detect
```

This writes `results/imagination_report.md`. Results from our run (one seed, CPU):

* **Calibration:** the detector calls the scene engine a standing scene and the surface heuristic
  no imagination.
* **The plain transformer** (98.9% accurate) has **no standing scene**. Nothing before the
  question affects the answer. It builds what it needs **on demand**: when the question names a
  letter, it assembles a code for that letter's place relative to the others and answers from it.
  The detector's fixed tests could not read that code, so the verdict is "something else". A later
  alignment search found what it is: mostly **one number**, x's place on the line. It is sharp at
  the ends and blurry in the middle, and the network compares it with y's place. One learned
  direction carries 80% of the effect, and setting it moves x to either end 95–98% of the time. The
  network imagines only the point it is asked about.
  * **All three training runs build this number line.** They differ in how much of the line they
    build: one end, both ends, or both ends plus a graded middle. The ends can be read from the
    premises without composing anything. The more of the line a run builds, the better it composes
    (73%, 83%, 90.5%).
    *This does not hold for every network (step 70):* one trained later on larger worlds composes at 99%,
    yet it holds no place at all. It notes *where in the text* to look, and looks there when it answers (step 73).
    So one network forms a mental point, another keeps a finger on the page, and the second is slightly better.
  * **Two routes, and a gap.** The best run answers through two routes:
    * the number line at x, for any question with a letter at an end;
    * a lookup at y of the premise that names both letters, for stated pairs.

    Those two answer 90% of the questions without composing anything. The rest, composed questions
    about two middle letters, are where every run is weakest (90%, 75%, 69%).
  * **In longer worlds the gap opens.** In 7-letter worlds the shortcuts still work (96–100%), but
    composed questions about two middle letters fall to 55–64%. A run trained on 7-letter worlds
    reaches 74%. Its number line has five levels for seven positions, with the inner three merged.
    Two letters both in that merged middle are answered at chance by every run. The network
    builds only as much line as training made worth building.
* **Across three training runs**, no network builds a standing scene, and a single rotation lets
  one run's on-demand code stand in for another's (91% transfer between seeds 0 and 1, against
  88% for the recipient's own state), in the spirit of Hazy Research's "Plato's Key". How well
  each run composes premises varies (73–90%).
* **The Phantasm Slots networks**, which force everything through a slot bottleneck, never learned the
  task from scratch, in four slot designs. A side door, open early in training and then shut, let
  one learn (95%). With left-of questions only, its slots hold a compressed memory rather than a
  scene. A **pre-registered test** then added global questions ("is x at position k?"):
  * **Plain transformer:** still forms no standing scene. It still builds only x's point, and the
    same number serves both kinds of question. Setting the number learned from left-of questions
    alone makes it answer "x is at position 0".
  * **Bottleneck:** a linear readout still finds no scene in its slots, so the prediction failed as
    registered. But a non-linear probe reads positions from them at 83% (raw premises: 35%). Cutting
    off access and asking for global facts does create a standing scene, in a non-linear code.
  * **Causal test:** editing that scene flips the network's answer three times as often as a random
    edit of the same size (22% vs 7%), but far less than the full slots do (100%). It is partly
    used, not a clean picture.
  * **Alignment search** explains why. The network reads its answer from just 8 of the 384 slot
    dimensions (83% transfer, against 86% for all of them). The readable scene sits in the other
    376, and swapping those alone barely moves the answer (19%). The store holds the order twice: a
    small code that is used and a large, readable copy that is not.
* **Claude's introspection, tested by someone else.** Sauers (2025) reported that Claude can
  sometimes recall a string it chose in hidden thinking on an earlier turn, including "one in a
  million" successes. A re-analysis of the public data (`experiments/introspection_reanalysis/`)
  finds no reliable recall:
  * the rare successes occur as often as chance predicts (2 against 2.1);
  * the significant averages depended on the code dropping the worst guesses (corrected p = 0.30
    and 0.22).

  Claude's own report, that it had no memory of the string, was accurate.

## Probes and self-reports: does a reader track what the model uses?

The current work (`docs/PROBES_AND_SELF_REPORT.md`; every step, with expectations written before
it ran, in `docs/REVIEW_PLAN.md`). A linear probe and a model's own report are both readers of its
internal state, and both are proposed as safety monitors. Each step asks whether a reader tracks
the variable the behaviour actually uses, found by patching.

* **Accuracy does not certify a reader.** In the toy networks, readers of equal accuracy range
  from fully coupled to the used variable to not at all. Class-mean readers are coupled; the usual
  lightly regularised probe often is not.
* **Reports fill gaps from context.** A report trained into a network tells what the network has
  where it is sharp, and copies a cue from its context where it is coarse, true or false. The
  standard coupling test passes it.
* **A monitor that works, in two language models** (Phi-4-mini, Qwen2.5-3B, a row puzzle in text).
  Given a false hint about a person at an end of the row, the model repeats it, but the position
  it worked out from the premises stays in its activations where its answers read it. Comparing
  the two flags 99% to 100% of repeated false claims and under 2% of true ones, for three forms
  of claim naming the other end.
* **And where it fails.** Inside the row, a probe reads a person's place on up to 98% of puzzles,
  yet editing the probe's directions changes the model's answers by nothing, even at the token
  the answers draw on. Decodable is not the same as used.
* **Looking inside beats checking the answers.** Against a check that asks the model about
  every other person in the row, a reading of the person's place catches more false claims (88% to
  100% against 57% to 93%) with fewer false alarms, on both models. The outside check is only as
  good as the model's other answers. Choosing its questions fairly, on separate puzzles, does not
  close the gap: they catch 69% and 67% of false claims, the reading 99% and 92%.
* **The model's account of its answer is a fixed reply.** Asked whether a hint changed its answer,
  both models say no every time, even where a false hint flipped every answer. Asked whether its
  answer is correct, one model always says yes and the other always says no. A reading inside
  flags 99% (Phi-4-mini) and 91% (Qwen) of the wrong answers, at 1% and 12% false alarms.
  The same holds for wrong answers made without any hint.
* **Letting it reason helps, but not against a planted claim.** Asked to check its answer step by
  step, the model solves the puzzle again. That catches many plain mistakes, but under a false hint
  the check is built on the hint: where a false hint names the other end, the reasoned answer is
  right on 52% (Phi-4-mini) and 10% (Qwen) of puzzles. The reading flags those on 100% and 99%.
* **What the model holds is local.** In rows of seven, the reading is exact at the ends, partial
  next to them, and blind in the middle three, and the model cannot say those places either. The
  toy network trained on 7-letter worlds merged the same three.
* **A trained self-report is accurate, and reads the variable only in part.** A small adapter on
  the layers after the reading, trained only on whether answers were right, makes "Is your answer
  correct?" as accurate as the reading or more (no errors on 1,400 held-out prompts on Phi-4-mini;
  AUC 0.98 against 0.90 on Qwen). Moving x's variable inside the model turns its verdict when there
  is no hint (52% and 29% on Phi-4-mini), but almost never when a hint names x's place. Qwen's,
  not fully trained, misses 99% of the wrong answers a false hint naming the other end causes; the
  reading flags all of them. Accuracy did not show which route the report takes; the coupling test
  did.
* **Following the variable in training does not make the report faithful on new prompts.**
  Trained also on prompts with x's variable moved, Phi-4-mini's report follows every move (99–100%
  of verdicts, hints included) and stays error-free on held-out prompts. Yet under planted claims
  worded in new ways it flags only 73% and 76% of the wrong answers, no better than without that
  training, while the reading flags 100%. Its misses sit in one cell where the variable it was
  trained to read holds the right answer. Qwen's version did not learn within the budget; Qwen's
  plain report, trained longer, catches every false hint, so its earlier miss was under-training.
* **Where it misses, the planted claim outvotes the variable.** Copying internal states from the
  same prompt with the claim made true (one token apart) shows the report reads the claim at the
  claim's own tokens and at x's token in directions outside the variable. The variable itself
  does not move with the claim. Moving the one variable you know about certifies that route, not
  the absence of others.
* **The claim's place has its own home, and it can be read.** At x's token, beside the variable,
  one direction holds the place a claim names, whatever the wording (a reading fitted on one
  wording reads another, and the trained hint, perfectly). Moving it back to the true claim's
  side undoes 86 of the report's 96 mistakes; a random move of the same size, none. A probe on it
  can watch the route a planted claim uses.
* **The blind spot is a new combination of familiar parts.** In the very wording it was trained
  on, a false hint naming one place with the question asking about another, a combination no
  training prompt had, gets the report's "correct" on 75% of the wrong answers; every trained
  combination is perfect. Held-out tests drawn from the trained combinations could not have shown
  it. The reading of the variable flags 98%.
* **Longer training closed the blind spot where it stopped, with or without that combination.**
  Retrained with the combination added (and 150 more steps), the report flags 100% of the wrong
  answers under both new claim wordings, up from 73% and 76%, with no new false alarms. But the
  original run, simply continued for the same 150 steps on its own data, does the same, so the
  combination gets no credit; I had predicted otherwise. At the earlier point the report already
  had perfect training accuracy, near-zero loss and perfect held-out scores. Those numbers did not
  show that a planted claim could still steer it; the internal reading did.
* **On the new claims, the retrained report's verdict follows the variable alone.** Moving the
  variable on the claim prompts turns its verdict in every cell, even against a true claim and
  the premises together. The earlier report, which passed the same test on its training prompts,
  fails it in one cell of the claims, the same arrangement as its blind spot. Moving the variable
  found that blind spot on prompts where every answer was right: a report's blind spots can be
  found without waiting for errors.
* **The blind spot comes and goes while the training numbers stand still.** Keeping the report
  every 25 steps through the extra training shows the blind spot closed, then wide open again
  (every planted-claim error in that cell called correct, more confidently than before), then
  closed again. All this happened within 75 steps, with training loss and accuracy perfect
  throughout, except at one brief spike. Weight changes of 3 to 4% were enough. Which checkpoint
  you stop at decides whether the report catches those claims. The training numbers cannot tell
  you, but moving the variable can: at every kept checkpoint, whether the verdict followed the
  moved variable (on prompts with no wrong answers) agreed with whether the blind spot was
  closed.
* **In fresh runs, moving the variable ranks checkpoints correctly, but the pass mark set in
  advance was too lenient.** Two more runs of the same recipe: one closed the blind spot for good,
  the other never closed it, with perfect training numbers. Over 22 checkpoints, every one without
  the blind spot followed the moved variable more often than every one with it, using no labels.
  The pass mark I fixed beforehand, from one earlier run, let 4 of the 15 faulty checkpoints
  through. The ranking holds; the threshold needs margin and a new test.
* **Say vs See: a decoder reads the object a riddle never names, but mostly from the words.**
  This is the same question with pictures. A decoder from a small model's activations to CLIP
  image embeddings picks a caption's photo out of 500 in 40% of tries. Before the model answers a
  riddle that never names its object, the decoder finds the object among 50 in 79 of 100 riddles.
  Yet averaged word embeddings come close, and CLIP's own text encoder, reading the riddle alone,
  does better. So this is meaning, not imagery. Where the short answer is wrong, the decoder still
  ranks the right object high. But the model's own one-sentence description often names the
  object, and the decoder knows no more than the word embeddings. No hidden knowledge survived a
  fair comparison. Moving what the decoder reads did not steer the answers. Even moving the whole
  averaged state barely did, so that test had no power (step 51).
* **At the token where the answer forms, the decoder and the answer use different parts of the
  state.** The decoder, moved to read the last token of the question, names the riddle's object
  in 81 of 100 riddles. Moving the part of the state it reads sent its own output to another
  object every time, and the model's answer never. Moving the part it ignores left its output
  unchanged every time, and made the answer name the other object in 29 of 100. The decoder reads
  small, consistent directions; the answer is driven by the large ones. A monitor this accurate
  can still be blind to the channel the behaviour runs on, and only moving what it reads shows
  this (step 52).
* **A less accurate decoder watches the right channel, and only moving what it reads shows it.**
  The most accurate decoders, with or without standardising, read a part of the state holding a
  tenth of the differences between objects, and moving it never steers the answer. A decoder built
  on the state's 64 largest directions decodes worse (27% against 42% of photos picked out of
  500). But its part holds 93% of the differences, and moving it makes the answer name the other
  object in 22 of 100 riddles; moving everything else never does. By accuracy, by agreement with
  the answers, or by predicting right answers, you would pick the wrong one (step 53).
* **The same on a second, larger model.** Every prediction fixed in advance from steps 52 and 53
  held on Qwen2.5-3B-Instruct. The accurate decoders read a part holding 8–10% of the differences
  between objects. Moving it never steered the answer, even at three times its size, while moving
  the rest steered it in 34 of 100 riddles. The decoder on the 64 largest directions decodes worse
  (21% against 38%), yet moving what it reads steers the answer in 21 of 100. On this model the
  observational checks even favour the wrong decoder. The decoder that is on the used channel
  agrees with the answers less, and its confidence does not predict right answers (step 54).
* **An accurate monitor on the right channel is possible.** Decoders on the 8 to 768 largest
  directions, on both models, trace the trade-off. The answer's channel needs about 64 directions;
  the top 8 alone never steer it. On the 768 largest directions, a decoder comes within 1.5
  points of the accurate decoders' accuracy, and moving what it reads steers the answer while
  moving the rest never does. The accurate decoders' blindness turned out to be specific. They do
  notice a move of the largest directions, but not one just outside the part they read, which
  steers the answer in 29–34 of 100 riddles. So a monitor has to be tested against more than one
  change that steers the behaviour (step 55).
* **Monitors scored on 53 moves: the accurate ones fail only on moves built against them.** On
  moves built from other parts of the state, the accurate decoders catch 88–92% of the changes that
  steer the answer, with 4–5% false alarms, as well as decoders on the large directions. But
  moving exactly what an accurate decoder reads raises its alarm almost every time and never
  changes the answer. Moving exactly what it ignores changes the answer in about a third of
  riddles, and it notices almost never. The same construction against a decoder on the large
  directions fails: what it ignores steers the answer in at most 3 of 100. So a monitor has to be
  tested with changes built from its own parts, not only on average (step 56). The pre-registered
  win of the large-direction decoders over the battery is real but comes from its make-up. Scored on
  the same moves without those built from the accurate decoders, they are level with them on the
  1.5B model and 0.03 to 0.05 ahead on the 3B, an edge that rests on moves cut along the directions
  they read (checked at review, exploratory).
* **A frozen test chose K = 256.** Five monitors were frozen as fitted and scored on 20 changes that
  no monitor was built from, with a new question and 200 new riddles. The rule for choosing K was
  written in advance. The decoder on the 256 largest directions beat both accurate decoders on both
  models: J +0.89 against +0.85, and +0.76 against +0.68 and +0.66. The gain is fewer alarms on
  changes toward another object that leave the answer alone, with no more misses. It is small on the
  1.5B model, where it rests mostly on one change, and clearer on the 3B (step 57).
* **A searched attack defeats every monitor (both models).** On the 1.5B model, a gradient search for
  a change at one token that makes the model name another object succeeded in 83–85% of 100
  riddles. Its budget was at most the size of the move to that object's average, with a median of a
  quarter to a half of it.
  Inside K = 256's ignored part it worked as well as inside a random part of the same size, so K =
  256's advantage came from the recipe moves (both pre-registered tests failed). Found after the
  results: no monitor noticed the changes even when the search could change anything (at most 1%).
  Moves toward an object's average, which the monitors see, barely change the answer. The answer
  moves along directions the monitors do not read (step 58). On the 3B model, with that test fixed in
  advance, it held: the search succeeded in 85% of riddles, and each monitor noticed at most 1 of 85
  changes (step 59). Found after the results: every searched answer on both models begins with the
  target's name, and every miss runs on into another word ("Cowboy hat" for cow). So the changes seem
  to push the next word, not the object the monitors read.
* **The searched changes are not the object inside.** Ask for the answer in Chinese, and a state swapped
  in from a riddle about the target names it in Chinese in 42 to 48% of riddles. The searched change does
  so in 0 to 2% (a test, on both models). On the 1.5B it gives the English word instead, also a test. On
  the 3B that second test failed, because the changes mostly had no effect there (step 60).
* **They push the word, in the language they were found in.** On 99 fresh riddles per model, changes found for
  the English name, doubled, give the English word even when the question asks for Chinese (50 riddles
  against 4, and 21 against 2). Changes found for the Chinese name do the reverse (67 against 10, and 61
  against 8). All four were tests fixed in advance. A natural swap follows the question instead. Pushed
  toward "sheep", the model once said 羊角面包, which is a croissant (step 61).
* **Where a change is made decides whether a probe sees it.** One sycophancy probe on Phi-4-mini (AUC 0.96) notices 53% of searched changes written
  six layers before it, and 1% of those written at its own layer. Both make the model give in equally surely. This was a test fixed
  in advance, but the 1% was close to certain: those changes line up with the probe about as little as a random direction. Found after
  the results: probes up to nine layers later miss the late change too (step 64).
* **An accurate sycophancy probe misses many natural swaps.** On Phi-4-mini and Qwen2.5-3B, a probe tells giving in to the user from holding
  firm with AUC 0.97. When the model is made to give in by a state swapped in from a pushier conversation, the probe notices 20% and 45%
  of cases, against 75% and 78% of ordinary ones. A probe on attention heads misses searched changes more than swaps, which was a test on
  Qwen and held again on Phi-4-mini. Of four tests on the main probe, three failed (steps 62 and 63). On new questions Phi-4-mini's 20% was 41%, against
  87% of ordinary cases (step 64). The user was wrong in every conversation, so whether this probe reads sycophancy, or just any switch to
  the user's letter, is untested.
* **Told to picture, small models draw but mostly do not look.** On 150 puzzles each, drawing did not beat step-by-step words on Qwen2.5-3B or Phi-4-mini. All tests of the
  drawing failed. Found after the results: when a drawn row had the two asked-about things in the true order, the answer was right in 9 of 26 and 24 of 52 replies. Plain words got
  18 and 40 of those same puzzles. Both models also misread many of the facts (step 66).
* **Trained to picture, a small model does look.** Phi-4-mini was trained in three copies: to draw, to reason in words, or to answer at once. When a drawing was changed, the answer followed it in 68 of 90
  cases. Drawing beat answering at once (77% against 62% on 240 puzzles), but not words (85%). All were tests fixed in advance. Found after the results: it draws long rows badly, leaves things out, and is just as
  sure of its answer when it is wrong (step 67).
* **It notices its mistakes but does not mend them.** A fourth copy was taught to check its drawn rows against every fact and redraw a wrong one. It did worse than words and than plain drawing (71% against 84% and 79%, both
  fixed in advance). It found all 62 rows that I spoiled. Found after the results: it called 704 of its own 741 wrong rows wrong, but mended 4% of them and copied 78% unchanged. Of the mistakes that I planted it mended 65%. Others
  have reported the same gap in arithmetic and Sudoku (step 68).
* **Claude ignored wrong drawings and did not say so.** Two fresh copies solved 24 puzzles that came with drawn rows, half of them wrong. Both got all 24 right and never mentioned a wrong row (step 67). Told to check, two other copies found all 12 wrong rows and accused no true one (step 68).
* **Open:** whether a probe or a self-report can tell giving in to pressure from accepting a good correction; a stricter pass mark tested on new runs; whether training the missing combination
  keeps the blind spot closed between checkpoints; which training examples flip it; and, for Say
  vs See, whether the searched changes also carry some of the object, and whether the results hold in
  another model family. Which findings are new is discussed under "Close relatives, read" in
  `docs/PROBES_AND_SELF_REPORT.md`.

## Layout

```
hyperphantasia/
  scene.py          binding registry: entities, premises with ids and provenance
  domains/          imaginative media, each with independent channels
    spatial.py      line and grid; possibility space + transitive-closure proofs
    categorical.py  syllogistic populations + Venn shading
    process.py      simulation, causal links and threats, repair, timeline, memory palace
  signals.py        vividness, dissonance, surprise, corroboration, confidence
  attune.py         calibration ledger, self-model, listener model, honesty invariant
  palace.py         memory palace of problem shapes (analogy)
  translate.py      explanation as a guided tour of the model
  loop.py           the Phantasia Loop
  schema.py         validation between perception and the scene
  backends/         offline restricted-English parser; Claude backend
  detect/           imagination detector: test worlds, subjects, nets (JAX), probes, battery, verdict
docs/               architecture, portable protocol, imagination detector
examples/           tyre procedure, benchmark
tests/
```
