# Handoff after step 57 (step 58 not started)

This replaces `docs/HANDOFF_step56.md`. Its file list and commands for step 56 still hold.
Superseded by `docs/HANDOFF_step58.md` for the current state; the step 57 files and commands below still hold.

## Where things stand

* **Step 57** (frozen test on decoder-free moves with a new wording) was pre-registered, run on both
  Qwen models, and written up in `docs/REVIEW_PLAN.md` section 57.
  * Pre-registration commit: b09b380. Script commit: 8036a4b.
* **The pre-registered rule chose K = 256.** It is the only K whose J beats both std and raw on both
  models:
  * 1.5B: +0.04, interval [+0.01, +0.07];
  * 3B: +0.08 [+0.03, +0.15] against std and +0.10 [+0.04, +0.16] against raw.
* **Exploratory, added after the results:**
  * the gain is fewer false alarms, with catch unchanged;
  * the 1.5B edge rests mostly on the half-size whole move, and dropping it brings the interval to 0;
  * the 3B edge survives dropping any single move.
* **Nothing for step 58 is written or run.** The proposed next item is an optimised (gradient) attack
  on the chosen monitor: item 1 of the Next list in `docs/PROBES_AND_SELF_REPORT.md`.

## Files

In `experiments/lm/` (committed):
* `say_see_riddles57.py`: the new question and the 200 riddles, with `check()`.
* `say_see_frozen.py`, step 57's script, with these commands:
  * `run` (needs the model and the full files);
  * `slim`;
  * `analyse` (pre-registered);
  * `decide` (the rule, both models);
  * `explore` (exploratory).
* `say_see_frozen_qwen1.5b.npz` and `say_see_frozen_qwen3b.npz`: the small files. Every step 57 table
  comes from these.
* `say_see_frozen_qwen1.5b.out.txt` and `say_see_frozen_qwen3b.out.txt`, with sections `## run`,
  `## analyse`, `## decide` and `## explore`.

In the scratchpad, `S=/tmp/claude-0/-home-user-AI-Hyperphantasia/4b2941d9-d6fd-5658-bdec-08df5ab704d2/scratchpad`.
These are not committed and are lost if the container is reclaimed:
* full run files `$S/r57a.run.npz` (1.5B) and `$S/r57b.run.npz` (3B), which also hold the riddle states
  `h` and the object averages `mu`;
* the logs `$S/r57a.run.log` and `$S/r57b.run.log`;
* the smoke run `$S/r57_smoke.*`;
* the inputs from steps 52 to 55, as listed in `docs/HANDOFF_step56.md`.

## Exact commands

Run from `experiments/lm`. These are cheap and need no model:

```bash
python say_see_frozen.py analyse say_see_frozen_qwen1.5b.npz
```

```bash
python say_see_frozen.py decide say_see_frozen_qwen1.5b.npz say_see_frozen_qwen3b.npz
```

```bash
python say_see_frozen.py explore say_see_frozen_qwen3b.npz
```

Check in a clean directory. This was done; both `analyse` outputs were identical:

```bash
T=$(mktemp -d) && mkdir $T/code $T/data && cp say_see.py say_see_last.py say_see_raw.py say_see_riddles57.py say_see_frozen.py $T/code/ && cp say_see_frozen_qwen*.npz $T/data/
```

```bash
cd $T && env -u COCO -u MODEL -u LAYERS -u SMOKE -u PYTHONPATH HF_HUB_OFFLINE=1 python code/say_see_frozen.py analyse data/say_see_frozen_qwen3b.npz
```

The full runs are costly (30 and 48 minutes) and should only be rerun if a full file is lost. Use
`HF_HUB_OFFLINE=1 COCO=$S/coco`:

```bash
python say_see_frozen.py run $S/r52 $S/r53 $S/r55a say_see_battery_qwen1.5b.npz $S/r57a
```

```bash
MODEL=Qwen/Qwen2.5-3B-Instruct LAYERS=24,28,31,33 python say_see_frozen.py run $S/r54 $S/r54b $S/r55b say_see_battery_qwen3b.npz $S/r57b
```

`run` saves after each move to `OUT.part.npz` and resumes from it if restarted. Follow it with
`slim OUT say_see_frozen_qwenX.npz`.

## Checks done (all passed)

* C0: the frozen decoders repeat step 56's unmoved top objects, 100/100 for each of the five, on both
  models.
* C1: the move is exact in bf16, and other tokens are unchanged.
* C2: the riddle checks pass, and no riddle shares a 6-word run with step 51's.
* Both runs exited 0. The small files give the same `analyse` output as the full files, and as a clean
  directory.

## Unresolved

* **Moves found by search.** No move in steps 56–57 was found by optimisation. K = 256's advantage is
  untested against a gradient search inside its ignored part.
* **The 1.5B result is fragile:** it depends mostly on one inert move (the half-size whole move).
* **The new wording is harder.** The right answer came in 50% and 48% of riddles. On the 3B the whole
  move steers only 12%, and step 56's "ignored part steers unseen" does not show there.
* **The parser misses some synonyms** ("Feline", "Sailboat", "Skiing"). It was left as registered.
* **The decoders were frozen from the old wording.** Refitting under the new question was not tried.
* **One model family (Qwen2.5).** Phi-4-mini is downloaded and not yet used for Say vs See.
