# Results: catching a language model imagining

*(The opening sentence comes last, when there is something true to put in it. Everything below is a log, in the order it happened, failures included.)*

**Target claim.** "An open-weight LLM, given only text, builds an internal picture of a scene it was never shown or told outright. We can read that picture, edit it, and the model answers as if the edited scene were real."

Every confirmatory run is committed here (hypothesis, measure, pass mark) before it starts. Anything found later is marked "after the results".

## Stage 1. Does the detector work?

### What was there before (steps 1 to 73 of docs/REVIEW_PLAN.md)
* A network that stalled at 0.65 had packed premises. Later ones got past that. **Adding letters only on mastery was tried in step 70 and does not work: 0 of 3 seeds pass.** Worlds of two to four letters hold no question that needs composing, so mastering them teaches none.
* Worlds of up to seven letters do work (2 of 3 seeds, 0.98 and 0.99), but the detector's official verdict on those two was "epiphenomenal" and "something else". So there was no trained network on which it fired.

### Attempts on a throwaway seed (100), before anything was committed
| # | attempt | composing | what it showed |
|---|---|---|---|
| 1 | a tile per letter, filled before the question; the answer sees only the two tiles asked about | 0.51 to 0.61 after 3,500 steps, 0.65 right overall | **Not trained enough, and never would be:** nothing told the network which three tokens form one fact. The old 0.65 again, for a plain reason |
| 2 | the "cannot imagine" twin, first design | not trained | A far-away fact still reached a letter's tile, by looking several times. Cut, and now tested: the effect is exactly 0 (`tests/test_board.py`) |
| 3 | each fact given as one unit | **1.00 within 1,500 steps** | It composes. Detector version 3 says "something else" |
| 4 | the twin | 0.79 to 0.82 | Not a clean "cannot": in worlds of five letters two middle letters share a neighbour, so comparing notes is enough |
| 5 | detector version 4 (below), worlds of seven, chains of three facts or more | must 1.00, cannot 0.52 | The places lie in order on one line, but the line stretches from world to world. The place reads at 0.71, and 0.80 is asked. The mark stays |
| 6 | half of the lessons ask "do at least k letters stand between?" | must **1.00**, cannot **0.50** | Places read at 0.98. Verdicts: **standing scene** and **no imagination** |

**Detector version 4.** No threshold changed. Two things that it measures did, because of two faults that attempts 3 and 4 exposed:
* *The reader.* Ridge regression onto labels cannot see the middle of a plain number line. Version 3 calls a hand-built pure number line, the simplest picture of an order there is, "something else".
* *The questions.* Only those that need a chain of three facts or more count as composing. Version 3 gives a hand-built subject that only takes notes about neighbours a perfect score.
* Both are now known subjects. All ten known subjects get the right verdict. (The two with a coordinate got a site of 64 numbers instead of 12, as the networks have. In 12 numbers a random change of the same size moves the place as well.)

### Committed before the run: five fresh seeds, 201 to 205
`python experiments/imagination/stage1.py run 201 202 203 204 205`, then `score`. Both networks have the same weights, size, lessons and 4,000 steps. One switch differs: who may look at whom while the tiles are filled.

* **S1a.** *must* answers at least **0.90** of the composed questions, in every seed.
* **S1b.** The detector's verdict on *must* is **"standing scene"** in every seed.
* **S1c.** Its verdict on *cannot* is **"no imagination"** in every seed (stated facts known to at least 0.95, composing at 0.60 or less). "Not trained enough" would be a fail.
* **S1d.** One added vector moves x to another place (mean tile there minus mean tile here, from other worlds). Where the edited scene and the true one give different answers, at least **0.80** of the answers follow the edited scene, in every seed, for "left of?" and for "how far apart?". The edit is built without any question.
* **S1e.** That is at least **0.40** more than both controls, in every seed: random directions of the same length, and the same recipe with the places shuffled.
* **Stage 1 passes only if all of these hold in all five seeds.**

*My guess:* it passes. The likeliest failure is S1c: one *cannot* seed with its stated facts just below 0.95, or composing just above 0.60.

*What it cannot show.* This is a network built so that it has to imagine. It proves the instrument, not that networks imagine on their own.
