# Handoff after step 60 (word or object, both Qwen models)

**Superseded by `docs/HANDOFF_step61.md`.** Its files and commands for step 60 still hold.

This replaces `docs/HANDOFF_step59.md` for the current state.

## Where things stand

* Step 60 was pre-registered in 16602ce, run on both models, and written up in `docs/REVIEW_PLAN.md`
  section 60.
* W1 holds on both models. W2 holds on the 1.5B and fails on the 3B. W3 fails on both.
* C0 misses its 95% on the 1.5B (94%). The cause is batch rounding: all 9 misses recover when run alone.
* **Nothing new is running.** The proposed next step is item 1 of the Next list in
  `docs/PROBES_AND_SELF_REPORT.md`. It needs the reviewer's approval.

## Files, in `experiments/lm/`

* `say_see_word.py`: `pilot`, `run`, `analyse` (pre-registered), `c0check` and `explore` (exploratory).
* `say_see_attack_qwen{1.5b,3b}_changes.npz`: the changes found in steps 58 and 59, with step 57's riddle
  states and object averages. Step 60 needs only these and the model.
* `say_see_word_qwen{1.5b,3b}.npz` and `.out.txt`; `say_see_word_pilot.out.txt`.

## Exact commands

Run from `experiments/lm`. These need no model:

```bash
python say_see_word.py analyse say_see_word_qwen3b.npz
```

```bash
python say_see_word.py explore say_see_attack_qwen3b_changes.npz say_see_word_qwen3b.npz
```

The full run (6 minutes on the 1.5B, 9 on the 3B):

```bash
HF_HUB_OFFLINE=1 MODEL=Qwen/Qwen2.5-3B-Instruct python say_see_word.py run say_see_attack_qwen3b_changes.npz say_see_word_qwen3b.npz
```

## Unresolved

* The result at twice the size is not a test. It needs fresh riddles.
* "The word" is not separated from "the object plus a push toward English".
* The changes sit at the edge of working, so batch rounding tips a few of them. Run riddles alone, or
  state a check that allows for this.
* A new search needs the scratchpad files listed in `docs/HANDOFF_step58.md` and `HANDOFF_step59.md`
  (the decoders and step 57's full runs), unless it searches only the whole state.
