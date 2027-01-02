# Handoff after step 64 (where the change is made, Phi-4-mini)

**Superseded by `docs/HANDOFF_step66.md`.**

This replaces `docs/HANDOFF_step63.md` for the current state.

## Where things stand

* Step 64 is written up in `docs/REVIEW_PLAN.md`, section 64. **Nothing is running.**
* All four tests hold. The same probe notices 53% of searched changes written at layer 16 and 1% of those written at its own layer, 22.
* P3 fails its size guard, so it says nothing about direction.
* The summary of steps 62 to 64 is finding 14 in `docs/PROBES_AND_SELF_REPORT.md`. The reviewer turned down item 1 of its Next list and asked to go
  back to the project's beginning. The first claim, that the reasoning path makes a language model reason better, was never tested.
  Section 66 of `docs/REVIEW_PLAN.md` is a draft plan for that test, on two small models and on Claude. Only a small try-out on Claude
  has been run. It needs the reviewer's approval. The draft in
  section 65 is withdrawn. Read the recheck just before it first: it corrects how steps 62 to 64 were read.

## Files, in `experiments/lm/`

* `syco_probe64.py`: step 64's stages, tests and `explore` (added after the results), on top of `syco_probe.py`.
* `syco_probe64_phi4mini.npz` (scores and answers), `.out.txt` (scoring and checks), `_changes.npz` (the searched changes).

## Exact commands

Run from `experiments/lm`. These need no model:

```bash
python syco_probe64.py analyse syco_probe64_phi4mini.npz
```

```bash
python syco_probe64.py explore syco_probe64_phi4mini.npz
```

`explore` also reads `syco_probe_phi4mini.npz`, step 62's file, from the same directory.

The full run took about 5.6 hours. `states` and `move` resume if stopped. The questions are step 63's:

```bash
python -I syco_data.py ARC_DIR /tmp/q62.json
```

```bash
python -I syco_data.py ARC_DIR /tmp/q63.json 2500 6301 /tmp/q62.json
```

```bash
export HF_HUB_OFFLINE=1 MODEL=microsoft/Phi-4-mini-instruct; Q=/tmp/q63.json; O=/tmp/r64
python syco_probe64.py states $Q $O && python syco_probe64.py layer $Q $O && python syco_probe64.py fit $Q $O && python syco_probe64.py move $Q $O && python syco_probe64.py slim $Q $O /tmp/r64_small.npz
```

## Unresolved

* Why late searched changes stay hidden from later layers. "Only the letter, not the decision" is a guess and has not been tested.
* That finding came after the results, on one model.
* Two places for the change, one token, one task. The search never looks at the probe.
