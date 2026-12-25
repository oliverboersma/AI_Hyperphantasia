# Handoff after step 61 (the word reading on fresh riddles, both Qwen models)

**Superseded by `docs/HANDOFF_step62.md`.** This replaced `docs/HANDOFF_step60.md`.

## Where things stand

* Step 61 was pre-registered in 2e41de3, run on both models, and written up in `docs/REVIEW_PLAN.md`
  section 61. C0, T1 and T2 hold on both models.
* It was approved as the last Say vs See experiment. **Nothing is running.**
* The related papers have been read. What each shows, how much of it was read, and what may be new here
  is in `docs/PROBES_AND_SELF_REPORT.md`, under "Close relatives, read".
* The proposed next step is item 1 of the Next list in that file. Its draft plan is section 62 of
  `docs/REVIEW_PLAN.md`. It needs the reviewer's approval before any code or run.

## Files, in `experiments/lm/`

* `say_see_mirror.py`: `search`, `move`, `analyse` (pre-registered) and `explore` (added after the results).
* `say_see_mirror_qwen{1.5b,3b}.npz` (all replies) and `.out.txt` (run log, scoring, checks).
* `say_see_mirror_qwen{1.5b,3b}_changes.npz`: the searched changes. Copy one to `OUT.part.npz` to run `move`
  without searching again.
* `say_see_attack_qwen{1.5b,3b}_changes.npz`: the riddle states and object averages the search starts from.

## Exact commands

Run from `experiments/lm`. These need no model:

```bash
python say_see_mirror.py analyse say_see_mirror_qwen3b.npz
```

```bash
python say_see_mirror.py explore say_see_mirror_qwen3b.npz
```

The full run (about 80 minutes on the 1.5B and 2 hours on the 3B; `search` resumes if stopped):

```bash
HF_HUB_OFFLINE=1 MODEL=Qwen/Qwen2.5-3B-Instruct python say_see_mirror.py search say_see_attack_qwen3b_changes.npz /tmp/r61_3b
```

```bash
HF_HUB_OFFLINE=1 MODEL=Qwen/Qwen2.5-3B-Instruct python say_see_mirror.py move say_see_attack_qwen3b_changes.npz /tmp/r61_3b say_see_mirror_qwen3b.npz
```

## Unresolved

* "The word" is still not separated from "the object plus a push toward the search's language".
* The object monitors were not run on these changes.
* The effect is clear only when the changes are doubled.
