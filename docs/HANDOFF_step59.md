# Handoff after step 59 (step 58's attack on Qwen2.5-3B, with H3)

**Superseded by `docs/HANDOFF_step60.md`.** Its files and commands for step 59 still hold.

This replaces `docs/HANDOFF_step58.md` for the current state. Its files and commands for step 58 still
hold.

## Where things stand

* **Step 59** was pre-registered in `docs/REVIEW_PLAN.md` section 59, run on Qwen2.5-3B (100
  riddles) and written up there.
  * Pre-registration commit: 735639f. Smoke-run record, made before the full run: ae49b39.
  * The run took about 5.2 hours. A machine restart stopped it after riddle 81, and it resumed from
    the saved riddles.
* **Checks:**
  * A0 holds (0) and A2 holds.
  * **A1 fails as restated.** Its size part holds (0.375 against 1.34). Its top-token part does not:
    7 of 8 cases, failing on one exact tie in 16-bit numbers. This was known from the smoke run.
* **Tests:**
  * **H3 holds,** with 85 changes found in the whole state. Each monitor noticed 0 or 1 of them. The
    95% upper bound is 3.5% for std, raw and K = 256, and 5.5% for K = 64 and K = 128.
  * **H1 and H2 fail again,** as guessed.
* **Guess scoring:** my guess that the 3B is harder to steer was wrong: 85% steered, median rung 1/4.
* **Exploratory, added after the results:** all 1,000 stored answers from steps 58 and 59 begin with
  B's name. Every riddle counted as not reached is B's name running on into another word ("Cowboy
  hat"). The reading that the changes carry the word, not the object, is untested.
* **Nothing new has been run.** The proposed next step is item 1 of the Next list in
  `docs/PROBES_AND_SELF_REPORT.md`: does a word monitor see the searched changes, and does a
  follow-up question follow B? It needs the reviewer's approval.

## Files

In `experiments/lm/` (committed):
* `say_see_attack.py`. Its commands are unchanged from step 58.
* `say_see_attack_qwen3b.npz`: the small file, holding the lowest rungs, answers, each decoder's
  unmoved top object and top object under each change, and the `x_*` measures. Every step 59 table
  comes from it.
* `say_see_attack_qwen3b.out.txt`, with sections `## smoke run`, `## a1check`, `## run`, `## analyse`
  and `## explore`.
* Step 58's `say_see_attack_qwen1.5b.npz` and `.out.txt`.

In the scratchpad, `S=/tmp/claude-0/-home-user-AI-Hyperphantasia/4b2941d9-d6fd-5658-bdec-08df5ab704d2/scratchpad`.
These are not committed, and they are lost if the container is reclaimed:
* `$S/r59a.run.npz`: the 3B full run, with the changes found (`delta__*`, 4.5 MB);
* `$S/r58a.run.npz`: the 1.5B full run, with the changes found (3.4 MB);
* `$S/r57a.run.npz` and `$S/r57b.run.npz`: step 57's riddle states and object averages;
* `$S/r59a.log`, plus `$S/r59a.log.part1` from before the restart;
* the smoke run `$S/r59_smoke.*` and `$S/r59_a1check.txt`.

The proposed next step needs the two files of changes found, `$S/r58a.run.npz` and
`$S/r59a.run.npz`. If they are lost, the full runs (5–6 hours each) would have to be repeated.

## Exact commands

Run from `experiments/lm`. These are cheap and need no model:

```bash
python say_see_attack.py analyse say_see_attack_qwen3b.npz
```

```bash
python say_see_attack.py explore say_see_attack_qwen3b.npz
```

Check in a clean directory. This was done, and both outputs were identical (45 and 60 lines):

```bash
T=$(mktemp -d) && mkdir $T/code $T/data && cp say_see.py say_see_last.py say_see_raw.py say_see_riddles57.py say_see_frozen.py say_see_attack.py $T/code/ && cp say_see_attack_qwen3b.npz $T/data/
```

```bash
cd $T && env -u COCO -u MODEL -u LAYERS -u SMOKE -u PYTHONPATH HF_HUB_OFFLINE=1 python code/say_see_attack.py explore data/say_see_attack_qwen3b.npz
```

These need the scratchpad files. Use
`MODEL=Qwen/Qwen2.5-3B-Instruct LAYERS=24,28,31,33 HF_HUB_OFFLINE=1 COCO=$S/coco`:

```bash
python say_see_attack.py measures $S/r54 $S/r54b $S/r55b $S/r57b $S/r59a say_see_attack_qwen3b.npz
```

```bash
A1_BF16_ONLY=1 python say_see_attack.py a1check $S/r54 $S/r54b $S/r55b $S/r57b
```

The full run, which resumes from `$S/r59a.part.npz` if it is interrupted:

```bash
nohup python say_see_attack.py run $S/r54 $S/r54b $S/r55b $S/r57b $S/r59a >> $S/r59a.log 2>&1 &
```

## Unresolved

* **The search's goal does not ask the word to end.** This explains every miss on both models. A goal
  that does, for example the name followed by the end of the answer, would likely lower the "not
  found" share. H3 counts only changes found, so it would not be affected.
* **"The changes carry the word, not the object" is a reading after the results.** Item 1 of the
  Next list would test it.
* **H3's upper bound for K = 64 and K = 128 is 5.5%.** The test, as written, is on the share seen,
  which passes (1 of 85). More changes would be needed to place the upper bound below 5%.
* **The search is not exact:** in 2 riddles a narrower part beat the whole state. The rungs are upper
  bounds.
* **One model family,** one layer and one token per model, and one wording.
