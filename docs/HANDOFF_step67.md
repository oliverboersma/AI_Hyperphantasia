# Handoff after step 67 (can a small model be trained to think with a picture?)

**Superseded by `docs/HANDOFF_step68.md`.**

This replaces `docs/HANDOFF_step66.md` for the current state.

## Where things stand

* Step 67 is finished and written up in `docs/REVIEW_PLAN.md`, section 67. **Nothing is running.**
* Three copies of Phi-4-mini were trained: to draw, to reason in words, or to answer at once. On 240 puzzles with 12 things they got 77%, 85% and 62%.
* **T1 fails** (picture does not beat words). **T2 holds** (the answer follows a changed picture, 68 of 90). **T3 holds** (picture beats no thinking). **T4 fails** (day puzzles, 91% against 86%).
* The repeat with a new random start was only planned for the case that T1 and T2 both hold, so it was not run.
* Two fresh copies of Claude got 24 of 24 right each with half of the drawings wrong, and never mentioned a wrong one.
* Found after the results: the picture pupil draws long rows badly, answers from its own wrong rows, and is as sure when wrong as when right.

## Files, in `experiments/mental_models/`

* `lessons.py` (the three kinds of lesson), `pupils.py` (training, replies and the scoring fixed in advance). `pupils_explore.py`: extra looks, added after the results.
* `misfit.py`, `misfit_answers/`: the test of Claude's copies.
* `results67/`: every reply, the logs and the three trained add-ons (about 15 MB each). The trust learner's code is kept outside this repository.

## Exact commands

Run from `experiments/mental_models`. These need no model, only numpy and scipy:

```bash
python pupils.py score results67/phi
```

```bash
python pupils_explore.py results67/phi
```

Training took about 9.5 hours and the tests about 1 hour on 4 CPUs, with 14 GB of memory. For one pupil:

```bash
export HF_HUB_OFFLINE=1; O=/tmp/phi
python pupils.py train $O picture 240 && python pupils.py write $O picture main 12
```

## Unresolved

* Whether a model that checks its drawing against the facts, and redraws it, would beat words. Section 68 of `docs/REVIEW_PLAN.md`
  is the approved plan for this (`check_lessons.py`, `checkers.py`, `looking.py`). It is being run.
* Whether training on longer rows is enough to fix the drawing.
* `pupils.py score` reports 0 complete drawings on day puzzles, because it does not know the pupil's new wording. `pupils_explore.py` does. No test is affected.
