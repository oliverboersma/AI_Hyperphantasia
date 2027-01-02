# Handoff after step 66 (does thinking with a mental model help?)

**Superseded by `docs/HANDOFF_step67.md`.**

This replaces `docs/HANDOFF_step64.md` for the current state. Section 65 of `docs/REVIEW_PLAN.md` is a withdrawn draft.

## Where things stand

* Step 66 is finished and written up in `docs/REVIEW_PLAN.md`, section 66. **Nothing is running.**
* **Part A:** told to draw a mental model, Qwen2.5-3B and Phi-4-mini did not beat step-by-step words (33% against 41%, and 40% against 57%). M1 and M3 fail on both. M2 fails on Phi and does not
  count on Qwen. The README says so at the top.
* **Part B:** fresh copies of Claude made no mistakes in any way of thinking, so they show no difference.
* Found after the results: the models draw, but their answers mostly do not depend on the drawing. They also misread many facts.

## Files, in `experiments/mental_models/`

* `puzzles.py` (puzzles and wordings), `path_test.py` (the four ways, the runs, the swap), `path_score.py` (the scoring fixed in advance).
* `path_explore.py`: extra looks, added after the results.
* `copies.py`, `copies_answers/`: part B.
* `results/`: every reply from both models, with logs. The trust learner's code is kept outside this repository.

## Exact commands

Run from `experiments/mental_models`. These need no model, only numpy and scipy:

```bash
python path_test.py score results/qwen results/phi
```

```bash
python path_explore.py results/qwen results/phi
```

The full run took about 1.5 hours for Qwen and about 2 hours for Phi on 4 CPUs. It resumes if stopped:

```bash
export HF_HUB_OFFLINE=1 MODEL=microsoft/Phi-4-mini-instruct; O=/tmp/phi
python path_test.py pilot $O && python path_test.py run $O 6 && python path_test.py swap $O
```

## Unresolved

* Whether a model trained to draw correct rows, and to answer from them, would gain. This is the suggested next step. It has no approved plan.
* Whether picturing helps a model that reads the facts correctly.
* The instruction ends with "Answer: yes, no or can't tell", which Phi sometimes copies. A new test should word it differently.
