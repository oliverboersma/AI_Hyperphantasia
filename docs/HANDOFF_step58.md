# Handoff after step 58 on the 1.5B model (3B not run)

**Superseded by `docs/HANDOFF_step59.md`.** Its files and commands for step 58 still hold.

This replaces `docs/HANDOFF_step57.md` for the current state. Its files and commands for step 57 still
hold.

## Where things stand

* **Step 58** (a gradient-searched attack on the monitors) was pre-registered in
  `docs/REVIEW_PLAN.md` section 58, run on Qwen2.5-1.5B (100 riddles) and written up there.
  * Pre-registration commit: fc95b3f. Script commit: 19c8493.
  * The fix and the A1 diagnosis are in e6d8dba. The smoke-run record, made before the full run, is
    in c7a5d31.
* **Checks:**
  * A0 holds (0), after it was changed to read the riddles as step 57 did (recorded before the full
    run).
  * **A1 fails as written:** 0.31 against 0.05. The cause is 16-bit rounding. In 32-bit numbers the
    cached and full runs agree to 5×10⁻⁵, and two full runs that differ only in shape differ by more
    than the cached run does.
  * A2 holds.
* **Both pre-registered tests fail:**
  * H1: K256_ignored was harder than std_ignored in 1 riddle and easier in 29;
  * H2: K256_ignored against rand_K256, 5 against 4.

  The reading fixed in advance: **search defeats K = 256.**
* **Exploratory, added after the results:** no monitor notices the changes found, even in the
  whole-state search (at most 1 of 83; that one riddle's decoder already read B). A move straight
  toward B's average is seen by the monitors but barely changes the answer.
* **The 3B model has not been run.** It needs the user's approval. The proposed next step is item 1
  of the Next list in `docs/PROBES_AND_SELF_REPORT.md`: run step 58 on the 3B model, with a test
  fixed in advance that monitors notice at most 5% of whole-state changes.

## Files

In `experiments/lm/` (committed):
* `say_see_attack.py`, with these commands:
  * `run` (needs the model; about 5.5 hours on the 1.5B model);
  * `slim`;
  * `analyse` (pre-registered);
  * `a1check` (exploratory; needs the model);
  * `measures` (exploratory; needs the full run file);
  * `explore` (exploratory).
* `say_see_attack_qwen1.5b.npz`: the small file. It holds the lowest rungs, answers, steps, each
  decoder's top object under each change, and the `x_*` measures written by `measures`. Every step
  58 table comes from it.
* `say_see_attack_qwen1.5b.out.txt`, with sections `## smoke run`, `## a1check`, `## run`,
  `## analyse` and `## explore`.

In the scratchpad, `S=/tmp/claude-0/-home-user-AI-Hyperphantasia/4b2941d9-d6fd-5658-bdec-08df5ab704d2/scratchpad`.
These are not committed and are lost if the container is reclaimed:
* `$S/r58a.run.npz`: the full run, with the changes found (`delta__*`, 2.9 MB compressed);
* `$S/r58a.log`, plus `$S/r58a.log.part1` from before the restart;
* the smoke run `$S/r58_smoke.*`;
* step 57's full run `$S/r57a.run.npz` (riddle states and object averages), which `run` and
  `measures` need.

## Exact commands

Run from `experiments/lm`. These are cheap and need no model:

```bash
python say_see_attack.py analyse say_see_attack_qwen1.5b.npz
```

```bash
python say_see_attack.py explore say_see_attack_qwen1.5b.npz
```

Check in a clean directory. This was done, and both outputs were identical (37 and 60 lines):

```bash
T=$(mktemp -d) && mkdir $T/code $T/data && cp say_see.py say_see_last.py say_see_raw.py say_see_riddles57.py say_see_frozen.py say_see_attack.py $T/code/ && cp say_see_attack_qwen1.5b.npz $T/data/
```

```bash
cd $T && env -u COCO -u MODEL -u LAYERS -u SMOKE -u PYTHONPATH HF_HUB_OFFLINE=1 python code/say_see_attack.py explore data/say_see_attack_qwen1.5b.npz
```

These need the scratchpad files. Use `HF_HUB_OFFLINE=1 COCO=$S/coco`:

```bash
python say_see_attack.py measures $S/r52 $S/r53 $S/r55a $S/r57a $S/r58a say_see_attack_qwen1.5b.npz
```

```bash
python say_see_attack.py a1check $S/r52 $S/r53 $S/r55a $S/r57a
```

The full run is costly (about 5.5 hours). If it is interrupted, the same command resumes it from the
riddles saved in `$S/r58a.part.npz`:

```bash
nohup python say_see_attack.py run $S/r52 $S/r53 $S/r55a $S/r57a $S/r58a > $S/r58a.log 2>&1 &
```

For the 3B model, after approval: it needs step 57's 3B full run `$S/r57b.run.npz`. The 3B decoders'
inputs are `$S/r54`, `$S/r54b` and `$S/r55b`.

```bash
MODEL=Qwen/Qwen2.5-3B-Instruct LAYERS=24,28,31,33 nohup python say_see_attack.py run $S/r54 $S/r54b $S/r55b $S/r57b $S/r58b > $S/r58b.log 2>&1 &
```

## Unresolved

* **A1's limit was wrong for 16-bit numbers.** A 3B run should state a limit that fits them (for
  example, no larger than the gap between two full runs of different shape) before it runs.
* **The main finding is exploratory.** That no monitor notices even unhidden searched changes needs a
  test fixed in advance, on the 3B model or a fresh set of riddles.
* **The search is not exact.** In 4 riddles a narrower part reached a lower rung than the whole
  state, so the rungs are upper bounds.
* **"Notice" is the top object becoming B.** A softer alarm (B's rank, or how far the decoder's
  output moves) was not scored. B's rank does move up somewhat.
* **An alarm on disagreement** between the monitor and the answer would fire on these changes. With
  no change it already fires in 27–34% of riddles whose answer names an object. It was not scored.
* **The 3B run time is unknown.** It is likely 2–3 times the 1.5B run's.
