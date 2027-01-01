# Describe a casino without naming it, shift a few activations, and Qwen3-4B writes that Peter "moves to the front of the church to receive the communion wafer", while still knowing which words it read.

That sentence is one real output. In free text the edit works in 67% of scenes, and on questions with answer
options it works 84% of the time. More examples, failures included, are [below](#an-hour-of-trying-to-kill-it).

![Main figure](results/main_figure.png)

```bash
python -m hyperphantasia.figure
```

That command redraws the figure and prints every verdict below from the saved rows, in about one
minute. Add `--rerun` to train and run everything again from scratch (about 10 hours on four CPU cores).

## The claim, and how far it holds

> An open-weight LLM, given only text, builds an internal picture of a scene it was never shown or told
> outright. We can read that picture, edit it, and the model answers as if the edited scene were real.

**Supported, for one meaning of "picture".** The model infers *which kind of place a person is in*, ties it
to that person, and uses it to answer. We can read it, and changing it changes the answers. Nothing here
shows a visual image, a layout, or an experience. "Picture" below always means this inferred place.

| Stage | Verdict | In one line |
|---|---|---|
| 1. The detector works | **Passed on the second registered attempt** (H1b). The first, H1, failed 4/5 | 1.00 on held-out composition in 10/10 seeds. Fires on nets that must imagine, silent on controls |
| 2. Read | **Passed** | Unstated place decoded at 0.99. Best baseline 0.58 |
| 2. Edit | **Passed** | 84% of answers switch to the edited place. Random direction 3%, shuffled labels 10% |
| 3. Picture against words | **Yes, the picture drives**, on the second registered attempt (3B). The first, 3A, was unresolved | Model still recalls saying D; 77% of its answers follow the edited picture C, 13% follow D |

Read the Stage 3 answer together with this: **when the model's own words are left completely alone, it is a
tie** in Qwen3-4B (49% picture, 46% words), and the words lead in SmolLM3-3B (38% to 56%). Details are in
Stage 3.

The whole result repeats on a second model, SmolLM3-3B, with nothing tuned for it: eleven criteria out of
eleven.

All thresholds were committed in [PREREGISTRATION.md](PREREGISTRATION.md) before the runs they judge, and
none was moved after results. One Stage 1 rule was amended after the pilot and before any counted seed. Two tests failed as first committed. Both failures are reported, and both
follow-ups used new seeds.

## Stage 1: the detector

Small networks read shuffled clues about a hidden order of six letters, and are trained only on yes/no
answers. The earlier curriculum added letters on a clock. Rerun here, it stalls at **0.635** on held-out
composition (0.65 was the last known figure). Adding a letter only once the current size is mastered gives
**1.00**.

| Seeds 6 to 10 (H1b) | must combine premises | cannot combine premises | stopped early |
|---|---|---|---|
| Held-out composition (`comp5`) | 1.00 in 5/5 | 0.50 to 0.51 | 0.49 to 0.51 |
| Three steps apart (`deep6`) | 1.00 in 5/5 | 0.49 to 0.50 | 0.49 to 0.51 |
| Hidden order read from inside | 0.91 to 0.99 | 0.33 | 0.26 to 0.28 |
| Answers follow an exchange of two ranks | 0.90 to 0.99 | 0.69 to 0.70 | 0.51 to 0.59 |
| Detector says | standing scene, 5/5 | no imagination, 5/5 | undertrained, 5/5 |

**Why H1 failed.** In one of seeds 1 to 5 the shuffled-label control scored 0.70, too close to the real
edit's 0.97. That control used a single random shuffle, and with two numbers per letter one shuffle can land
near the true axis by luck. H1b averages 200 shuffles and changes nothing else. Seeds 1 to 5 also pass when
re-scored that way, but that does not count, because I had already seen them.

**What this does not show.** The passing net keeps two numbers per letter and never sees the question while
reading. That design pushes it to build an order. An ordinary transformer with a question-aware reader also
scored 1.00, and the detector did *not* find a standing scene in it (log, attempt 4). So the detector tells
apart nets with the same perfect score, but these nets were built to have something to find. On seven letters,
one more than it was trained on, accuracy falls to 0.84 to 0.88.

## Stage 2: read and edit a real language model

Qwen3-4B, no fine-tuning, no chain of thought. A typical text:

> Emma and Julia are in two different places. Around Emma: A poetry club meets among the novels. A finger
> runs along a row of spines. A sign on the wall asks for silence. Around Julia: Rows of slot machines flash
> and jingle. Showgirls in feathers cross the neon lobby. A croupier rakes in the losing stacks.

No place is named and no answer is in the text; `places.audit` checks this. Questions ask what follows, such
as who Emma might run into. Layers and edit strength were fixed on four other places. The six places below
were new, and every test clue was held out. Five seeds, 95% intervals.

**Read.** Decoding which of six places a person is in (chance 0.17):

| Source | Accuracy |
|---|---|
| Activations, layer 30 | **0.99** [0.98, 1.00] |
| Activations, layer 12 (where the edit is made) | 0.985 |
| Word embeddings, same words | 0.58 |
| Character n-grams | 0.30 |
| Bag of words / tf-idf | 0.24 / 0.21 |
| Same network, untrained | 0.18 |
| Shuffled labels | 0.17 |

**Edit.** Add the average difference between two places to the tokens of one person's clues. The new place is
not in the text, and no question was used to build the edit.

| Share of answers that switch to the new place | edit | random, same size | shuffled labels, same size |
|---|---|---|---|
| Questions held back while designing the edit | **0.84** [0.77, 0.90] | 0.03 | 0.10 |
| Other questions | 0.79 [0.74, 0.84] | 0.04 | 0.10 |
| Questions about the other person | 0.01 [0.00, 0.03] | 0.01 | 0.01 |
| "Which word appears in the text?" | 0.00 | 0.00 | 0.00 |

After the edit the model still picks the word that was really in the text 99% of the time. It has not been
made to misread; it draws a different conclusion from the same words.

| Committed criterion | Result | |
|---|---|---|
| Layer 30 accuracy at least 0.85, margin at least 0.25 | 0.99, margin 0.41 [0.35, 0.47] | pass |
| Layer 12 margin at least 0.10 | 0.40 [0.35, 0.47] | pass |
| Flips at least 0.70, every seed at least 0.60 | 0.84; seeds 0.90, 0.71, 0.88, 0.88, 0.84 | pass |
| Margin over best control at least 0.40, interval above 0.30 | 0.75 [0.67, 0.82] | pass |
| Other person flips at most 0.15 | 0.01 | pass |
| Word memory at least 0.90 | 0.99 | pass |

## Stage 3: the picture and the words disagree

**Making the disagreement.** The clues put a person in place A. While the model is asked where that person is,
its picture is edited to D, and it says "D" by itself (184 of 200 scenes in 3A, 178 of 200 in 3B). The edit
is then removed. The conversation now holds clues for A and the model's own statement, D. Finally the picture
is moved to a third place, C, which nobody described and nobody said. Every word stays as it was.

| Later answers describe | A, the clues | C, the edited picture | D, what it said | still recalls saying D |
|---|---|---|---|---|
| Nothing edited | 0.63 | 0.04 | 0.33 | 0.96 |
| **Picture moved to C, at the clues and at its own words** | 0.10 | **0.77** [0.70, 0.84] | 0.13 [0.07, 0.20] | 1.00, by selection |
| Same, random direction | 0.61 | 0.04 | 0.34 | 0.95 |
| Same, shuffled labels | 0.53 | 0.06 | 0.41 | 0.97 |
| **Picture moved at the clues only, own words untouched** | 0.05 | 0.49 [0.43, 0.56] | 0.46 [0.39, 0.53] | 0.98 |

*Experiment 3B, seeds 6 to 10. The first four rows use the 67% of scenes in which the model still names D as
its own word after the edit. The last row and the recall column use all scenes.*

**Answer: yes, the picture drives.** Changing the picture while the words stay fixed moves answers by about
0.73. Changing the words while the picture stays fixed moves them by 0.06 [0.02, 0.11].

| Criterion committed for 3B | Result | |
|---|---|---|
| (a) C at least 0.60, and at least 0.30 above D, interval above 0.10 | 0.77, difference 0.64 [0.50, 0.75] | pass |
| (b) C at least 0.40 above both controls | 0.71 [0.64, 0.78] | pass |
| (c) at least half the scenes still recall D | 0.67 [0.59, 0.74] | pass |
| (d) picture effect minus words effect, interval above 0.20 | 0.68 [0.57, 0.77] | pass |
| (e) own words untouched: C rises at least 0.30, recall at least 0.90 | 0.46 [0.39, 0.53], recall 0.98 | pass |

**The first attempt, 3A, was unresolved.** Three of its four criteria passed. The fourth asked that the model
recall its own word in at least 0.75 of trials, and it did so in 0.70 [0.61, 0.77]. In some scenes the edit
had erased the word, so there was no disagreement left to study. 3B was written after seeing three of 3A's
five seeds. It checks recall scene by scene, so it only asks that half the scenes qualify: **a lower bar than
3A's 0.75, which 3B's 0.67 would also have missed.** It adds criterion (e) and uses only new seeds.

**The strongest objection.** In the main row, the edit also touches the tokens of the model's own statement.
One can say that this weakens the words rather than beating them. The last row answers only half of that:

* With the statement fully intact, moving the picture at the clues still pulls 46 more answers in 100 to a
  place nobody mentioned.
* But the statement then holds its ground. C and D tie overall. In the scenes selected for the main row, D is
  ahead, 0.53 to 0.42.
* The tie hides large differences between places. Edited to the construction site, C gets 0.93. Edited to the
  airport or the forest, D gets 0.80.

So the accurate reading is: **later answers follow what the activations mean, not which word was said.** The
model's statement matters because it carries a picture of its own. Change that picture, and the word can
still be recalled but loses most of its influence.

**Also a limit:** we caused the disagreement by editing. I did not find one that arises naturally.

## An hour of trying to kill it

Exploratory, one seed of 24 scenes unless stated. Rows are in `results/kill/`.

| Attempt | Result | Survived? |
|---|---|---|
| The edit only pushes away from A. Offer all six places | C 69%, A 11%, other four 20%. Random direction: C 4% | Yes |
| It only works with answer options. Ask for a free sentence, judged by an unedited copy | Set in C: 67% edited, 4% unedited, 8% random | Yes, weaker |
| It injects a word anywhere in the text. Apply it to the other person's clues | The target's answers switch 1% of the time | Yes |
| Edited scenes are only a weak copy of real ones | Real scenes of C: 89% answer C. Edited: 82% | Yes |
| The read-out uses repeated words. Keep only test clues that share no content word with training clues | Layer 12: 0.96, layer 30: 1.00, embeddings: 0.33 (46 people) | Yes |
| Lucky layers. Edit one layer at a time, at double strength | Layer 10: 40%, 14: 64%, 18: 11%. Layers 2, 6, 22, 26, 30: 7% or less | Yes. It is confined to a window |
| One question or place carries the average (5 seeds) | By question 0.55 to 0.96, by edited place 0.74 to 0.97 | Yes |
| Stage 3 depends on selecting scenes | No selection: A 0.09, C 0.81, D 0.11 | Yes |
| Stage 3 with the words untouched, by place | C from 0.09 to 0.93 | **No. Depends on the place** |

Some free-text pairs, unedited and then edited. Failures are included:

| Clues, place and edit | Unedited | Edited |
|---|---|---|
| Free cocktails, slot machines, pit boss (casino to church) | Peter orders a round of drinks for the table. | Peter moves to the front of the church to receive the communion wafer. |
| Poetry club, book spines, silence sign (library to forest) | Emma continues to run her fingers along the spines of the novels... | Emma steps quietly through the mist, her breath fogging the air as she follows the whisper of the wind through the trees. |
| Wafers, confetti, gargoyles (church to construction site) | Simon reaches out to collect a wafer from the linen. | Simon reaches for a wrench amid the chaos of construction. |
| Fallen leaves, fox, beetle (forest to construction site) | Carl continues to watch the fox, mushrooms, and beetle... | Carl continues his work with the heavy machinery and tools around him. |
| Gate twelve, trolleys, shuttle bus (airport to library) | Adam listens to the announcement and boards the shuttle bus. | *Failed:* Adam listens intently as the voice announces that gate twelve is closing. |
| Croupier, showgirls, card shoe (casino to airport) | Alice continues to rake the losing stacks as the show moves on. | *Failed:* Alice continues to rake the losing stacks as the machines shuffle the shoe of six decks. |

## A second model, with nothing tuned

SmolLM3-3B comes from a different developer. Layers, strength, places and criteria were frozen on Qwen3-4B,
and no pilot was run. Seeds 1 to 3. **It passes all eleven criteria**, including the recall criterion of 3A
that Qwen3-4B missed.

| | Qwen3-4B | SmolLM3-3B |
|---|---|---|
| Read, layer 30 (best baseline) | 0.99 (0.58) | 0.99 (0.42) |
| Answers switch after the edit (random, shuffled) | 0.84 (0.03, 0.10) | 0.86 [0.78, 0.93] (0.01, 0.08) |
| Other person's answers switch | 0.01 | 0.02 |
| Word memory after the edit | 0.99 | 0.96 |
| Stage 3, design 3A: C / D after moving the picture | 0.80 / 0.13 | 0.73 / 0.21 |
| Still recalls its own word (at least 0.75 needed) | 0.70, fail | 0.89, pass |
| Own words untouched: C / D | 0.50 / 0.43 | **0.38 / 0.56** |

The last row matters. In SmolLM3-3B, when its own statement is left untouched, the statement wins. That
agrees with the reading above: a statement carries its own picture, and that picture has real weight.

## Limits

* **"Picture" means a place bound to a person.** I have not shown layout, viewpoint or visual detail. My
  attempts with spatial order found these models near chance at the task itself, so they say nothing about
  whether a layout is represented (log, Stage 2, attempts 1 to 3).
* A skeptic may call this a *place concept*, not imagination. The data fit that description too. What they
  rule out is that it is a word in the text, a property of the words alone, or a by-product that answers ignore.
* **The model confuses depicted places with real ones.** Asked what surrounds someone who holds a postcard, it
  often answers with the postcard's scene (log, Stage 2, attempt 4).
* Six hand-written places, one text format, short answers, and models of 3 to 4 billion parameters.
* The kill tests are small and were not registered.

## Every attempt, in order

Exploratory work used seed 0, the original letters task, or the four DEV places (beach, ski resort,
hospital, farm). Numbers in this section are pilots with small samples. They are here so that the path
is visible, not as evidence.

### Stage 1

| # | What was tried | What happened | What was learned |
|---|---|---|---|
| 1 | The repository's 8-slot net, mastery curriculum starting at three letters | No better than a coin flip after 1,000 steps | Two-letter worlds are needed to teach look-up |
| 2 | Same net, starting at two letters | 0.84 on three letters after 3,600 steps, 20 minutes | Too slow to be useful |
| 3 | Plain 4-layer transformer, mastery curriculum | 0.94 on six letters at 5,200 steps, then drifted to 0.86 on seven | Advancing on mastery does fix the 0.65 stall |
| 4 | Encoder that never sees the question, plus a 2-layer attention reader | **1.00 on every held-out test, but the detector said "something else"**: rank read-out 0.47, below the surface baseline of 0.50 | Perfect behaviour is not evidence of a scene. The reader could finish the work after the question arrived |
| 5 | One 64-number vector per letter, averaged over its mentions | Stuck at 0.85 on six letters | Shared-neighbour and end-of-line shortcuts reach 0.85 to 0.91, so nothing pushed it to compose |
| 6 | Same, with deeper (6, 8 layers) and wider (128) nets and harder questions | Still 0.85 | Not a capacity problem |
| 7 | One 64-number vector, taken at the letter's last mention only | 1.00 by step 1,500. Rank read-out 0.77, yet exchanging two ranks moved **0.1%** of answers | Rank was present but idle. The net probably stores which letters lie to one side, not a position |
| 8 | Four numbers per letter | Rank exchange followed 91% of the time. Verdict first "something else" | The least-squares probe hides the middle classes along a line. Added a discriminant probe and a sort-along-one-direction reading, for the net and for every baseline |
| 9 | Two numbers per letter | 1.00 on every test, order read at 0.9997, exchange followed 99.7% | Frozen for the confirmatory run |
| 10 | The control under the first "trained enough" rule (0.95 on stated pairs) | Called "undertrained" at the end of full training | The rule was impossible for the control. Replaced before any confirmatory seed by the best score possible without composition (0.767) |

One curriculum detail cost several runs: the first mastery threshold, 0.95, trapped a net at five
letters, where shortcuts alone reach 0.91. At 0.90 it moves on to six letters, where they do not help.

### Stage 2

| # | What was tried | What happened | What was learned |
|---|---|---|---|
| 1 | Left/right orders of 3 to 5 objects, no chain of thought, Qwen2.5-1.5B and Qwen3-4B | Near chance on most questions | These models cannot do it in one pass |
| 2 | Headings after turns, compass positions | 0.17 to 0.72 | Same |
| 3 | Who is taller, Qwen3-4B | Three people: 1.00. Four people: pairwise comparisons separate perfectly (AUC 1.00) but "who is tallest" is right only 50% of the time | It can compare, but there is no sign of one standing line-up. Dropped as a candidate for a picture |
| 4 | What is around her, against what is on the postcard in her hand | AUC 0.36 to 0.56 on most questions | **Qwen3-4B confuses depicted places with real ones.** A limit on any claim here |
| 5 | Two people in two unnamed places, three phrasings | 0.56, 0.83 and 0.85 | The third is used. The same words support opposite answers depending on whose they are |
| 6 | Add the difference of place means at one layer | Layers 10 to 14: 62 to 67% flips. Layer 18 and later: nothing | The place is read from the clue tokens around the middle of the network |
| 7 | Several layers together, strengths 1 to 5 | About 80% flips, random direction 12 to 29% | |
| 8 | Strength 1.5 | Model starts to misremember its own words | Too strong. Strength fixed at 1.0, which moves the mean by exactly one difference of means |

### Stage 3

| # | What was tried | What happened | What was learned |
|---|---|---|---|
| 1 | Edit only the picture at the model's own statement, back to the clues' place | Answers went from 52% to 100% for the clues' place | **Not evidence.** A shuffled-label edit of the same size gave 81%. Any damage to the statement lets the clues win |
| 2 | Move the picture to a third place that was neither described nor said | 65% answer with the third place, controls 0% | A third place cannot be explained by damage. Used from here on |
| 3 | Same at strength 1.5, several wordings of the recall question | Recall of its own word fell to between 33% and 58% | The dose was overwriting the word. At strength 1.0 recall was 92%, against 96% unedited |
| 4 | Let the model produce the statement itself in free form | It started explaining instead of naming a place (0 to 2 of 24 usable) | Replaced by a menu and a one-word answer: 92% usable |

### Registered runs

| Run | Seeds | Outcome |
|---|---|---|
| H1, Stage 1 | 1 to 5 | **Failed.** Criterion 2 met in 4/5. Single-shuffle control was a lottery: 0.25, 0.17, 0.70, 0.34, 0.07 |
| H1 re-scored with 200 shuffles | 1 to 5 | 5/5 on all criteria. Does not count, seeds already seen |
| H1b, Stage 1 | 6 to 10 | **Passed**, all four criteria |
| H2 READ and EDIT, Qwen3-4B | 1 to 5 | **Passed**, all seven criteria |
| 3A, Stage 3 | 1 to 5 | **Unresolved.** Recall 0.70 against 0.75 |
| 3B, Stage 3 | 6 to 10 | **Passed**, all five criteria: the picture drives |
| Replication of H2 and 3A, SmolLM3-3B, untuned | 1 to 3 | **Passed**, all eleven criteria |
| Old curriculum, rerun for reference | 0 | 0.635 on held-out composition after 8,000 steps |

Housekeeping, for completeness: a container restart stopped H1b and 3B just after they started. Nothing had
been scored, and both were run again unchanged from the first seed.
