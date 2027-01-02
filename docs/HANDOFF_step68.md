# Handoff after step 68 (can a small model learn to check its picture and mend it?)

This replaces `docs/HANDOFF_step67.md` for the current state.

## Where things stand

* Step 68 is finished and written up in `docs/REVIEW_PLAN.md`, section 68. **Nothing is running.**
* A fourth copy of Phi-4-mini learned to draw two rows, check every fact, and draw a wrong row again. On 480 new puzzles with 12 things: check 71%, words 84%, picture 79%. On 120 day puzzles: 46%, 82%, 89%.
* **C1 fails** (check does not beat words). **C4 fails** (nor picture). **C3 holds** (it finds the row I spoiled, 62 of 62). **C2 holds by the letter only:** where the first drawing shows an answer, the final answer is right less often (75% against 80%).
* The repeat was only for the case that C1 and C2 both hold, so it was not run.
* **Found after the results:** it notices 95% of its own wrong rows, mends 4% and copies 78% unchanged. Of the mistakes I planted it mends 65%. Similar results for other tasks were published before (see section 68).
* Two fresh copies of Claude, told to check, found 12 of 12 wrong rows each and accused none of 36 true ones.

## Files, in `experiments/mental_models/`

* `check_lessons.py` (the lessons), `checkers.py` (training, replies and the scoring fixed in advance), `checkers_explore.py` (extra looks, added after the results).
* `looking.py`, `looking_answers/`: the test of Claude's copies.
* `results68/`: every reply, the logs and the trained add-on. The words and picture add-ons are in `results67/`. The trust learner's code is kept outside this repository.

## Exact commands

Run from `experiments/mental_models`. These need no model, only numpy and scipy:

```bash
python checkers.py score results68/phi
```

```bash
python checkers_explore.py results68/phi
```

Training took about 4 hours at normal speed and the tests about 6, on 4 CPUs with 15 GB of memory:

```bash
export HF_HUB_OFFLINE=1; O=/tmp/phi
python checkers.py train $O 240 && python checkers.py write $O check main
```

## Unresolved

* Whether it copies because the mistake is its own, or because those puzzles are harder. Both kinds of mistake on the same puzzles would tell.
* Whether lessons made from its own mistakes teach it to mend them. Section 69 of `docs/REVIEW_PLAN.md` is a plan for both questions. It was approved and is running (`own.py`, `mine.py`).
* `checkers.py score` misses many rows on day puzzles, because the pupil writes them in another form. `checkers_explore.py` reads both. No test and no answer is affected.
