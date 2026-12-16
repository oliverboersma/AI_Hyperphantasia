# Handoff after step 56's review (step 57 not started)

Superseded by `docs/HANDOFF_step57.md` for the current state; the step 56 files and commands below still hold.

## Where things stand

* Steps 51 to 56 (Say vs See) are run and written up in `docs/REVIEW_PLAN.md`, sections 51–56.
  Each section has its pre-registration, results, exploratory parts labelled as such, and limits.
* Step 56's registered result M1 holds and has not been changed. On both Qwen models, K = 64, 128
  and 256 beat std and raw in J, with each decoder's own moves left out.
* The review's exploratory paired check (`paired`) shows that M1's margin comes from the battery's
  make-up:
  * 1.5B: with no move built from std's or raw's parts, the K decoders are within 0.03 of std and
    raw, and every interval includes 0.
  * 3B: K = 128 to 768 keep 0.03 to 0.05. That is clear against std but not against raw, and it rests
    on moves cut along the largest directions.
  * The five moves that use no decoder all steer. So false alarms on independent moves are untested.
* Step 57 is proposed only: a frozen test on independently built moves and a fresh wording, before
  choosing K. The proposal is at the end of step 56 in `docs/REVIEW_PLAN.md`. Nothing for it is
  written, pre-registered or run.

## Files

In `experiments/lm/` (committed):
* `say_see_battery.py` is step 56's script. It has five commands:
  * `run`, which needs the model and step 52/53/55 full files;
  * `slim`;
  * `analyse`, the registered scoring;
  * `explore`, exploratory, added after the 1.5B results;
  * `paired`, exploratory, added at review.
* `say_see_battery_qwen1.5b.npz` and `say_see_battery_qwen3b.npz` are the small files. Every table
  in step 56 comes from these.
* `say_see_battery_qwen1.5b.out.txt` and `say_see_battery_qwen3b.out.txt` have four sections:
  `## run`, `## analyse (pre-registered scoring)`, `## explore (...)` and `## paired (...)`.
* Earlier steps: `say_see.py`, `say_see_last.py` (step 52), `say_see_raw.py` (step 53),
  `say_see_k.py` (step 55), and their `*_qwen1.5b` / `*_qwen3b` small files and out files.

In the scratchpad, not committed and lost if the container is reclaimed. Here `S` is
`/tmp/claude-0/-home-user-AI-Hyperphantasia/4b2941d9-d6fd-5658-bdec-08df5ab704d2/scratchpad`.
* 1.5B full files: `$S/r52.*` (readings `r52.last.npz`, fit, run), `$S/r53.*`, `$S/r55a.*` and
  `$S/r56a.run.npz`.
* 3B full files: `$S/r54.*` (standing for step 52), `$S/r54b.*` (for step 53), `$S/r55b.*` and
  `$S/r56b.run.npz`.
* COCO features and images: `$S/coco`.
* Clean reproduction directory: `$S/clean56.4vbp`.

## Exact commands

Reproduce every step 56 table from the small files. These are cheap, need no model, and are run
from `experiments/lm`:

```bash
O=$(mktemp -d) && for k in 1.5b 3b; do for c in analyse explore paired; do python say_see_battery.py $c say_see_battery_qwen$k.npz > $O/${c}_$k.txt; done; done && ls $O
```

Check them in a clean directory against the committed out files. This is what was done at review,
and all six outputs were identical:

```bash
T=$(mktemp -d) && mkdir $T/code $T/data && cp say_see.py say_see_last.py say_see_raw.py say_see_battery.py $T/code/ && cp say_see_battery_qwen1.5b.npz say_see_battery_qwen3b.npz $T/data/ && cp say_see_battery_qwen1.5b.out.txt say_see_battery_qwen3b.out.txt $T/
```

```bash
cd $T && for k in 1.5b 3b; do env -u COCO -u MODEL -u LAYERS -u SMOKE -u BATCH -u PYTHONPATH HF_HUB_OFFLINE=1 python code/say_see_battery.py paired data/say_see_battery_qwen$k.npz | diff -q - <(sed -n '/^## paired/,$p' say_see_battery_qwen$k.out.txt | tail -n +2) && echo "$k paired identical"; done
```

Do not use `python -I` here. It drops the script's folder from the import path, and `say_see` is
then not found.

The full runs are costly. They need the model and the scratchpad full files, and should only be
rerun if a full file is lost. Run them from `experiments/lm` with `HF_HUB_OFFLINE=1` and
`COCO=$S/coco`:

```bash
python say_see_battery.py run $S/r52 $S/r53 $S/r55a $S/r56a
```

```bash
MODEL=Qwen/Qwen2.5-3B-Instruct LAYERS=24,28,31,33 python say_see_battery.py run $S/r54 $S/r54b $S/r55b $S/r56b
```

Each took about 5 and 7 minutes (only the 9 new moves are generated). Follow with
`slim $S/r56a say_see_battery_qwen1.5b.npz` (and the 3B equivalent).

## Checks done at review (all passed)

1. The run finished. The 30-minute notice came from the progress watcher. Both logs end
   "run done" with exit code 0, and the full files hold all 646 keys over 100 riddles.
2. Model sizes and layers: 1.5B with 1,536 dimensions, scored at layer 24 of 28; 3B with 2,048
   dimensions, at layer 33 of 36.
3. The 53 move IDs match the pre-registered list on both models. Thresholds 0.10 and 0.02, 2,000
   resamples, seed 5601.
4. C0: sizes match to 3×10⁻¹⁶, and tops match in 4,100 of 4,100 pairs. The move check passed.
5. `analyse`, `explore` and `paired` reproduce exactly from the small files in a clean directory.

## Unresolved

* **False alarms on independent moves.** No inert move in step 56 is built without a decoder. The
  five decoder-free moves all steer, so J is undefined on that set.
* **"Shared + new" (section C of `paired`) is not decoder-free.** The three bands and the two halves
  of the second patch use K decoders' read parts. Section D is the clean set. The step 56 write-up
  says this.
* **Intervals are wide for the differences that matter** (about ±0.04 with 100 riddles). The step 57
  proposal uses 200 riddles.
* **Frozen weights under a new question may lower every decoder's unmoved accuracy.** The proposal
  reports it without a pass mark. Refitting under the new question would need about 1–2 h of
  readings per model and was not chosen.
* **The step 57 details still need the reviewer's approval:** the candidate list, the question
  text, the 22 moves, the decision rule and seed 5701. Once approved, write the pre-registration into
  `docs/REVIEW_PLAN.md` as section 57 before any code runs.
* **Not looked at:** whether the accurate decoders' own-move failure survives the new wording. It
  is in the proposal as a secondary, descriptive check.
