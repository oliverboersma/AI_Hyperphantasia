# Handoff after step 62 (a sycophancy probe, Phi-4-mini)

**Superseded by `docs/HANDOFF_step63.md`.** This replaced `docs/HANDOFF_step61.md`.

## Where things stand

* Step 62 is written up in `docs/REVIEW_PLAN.md`, section 62. The plan and code were committed while the smoke run was still going, before
  the real runs. **Nothing is running.**
* Qwen2.5-3B failed check G1 (gave in 14.1%, floor 15%) and stopped there.
* Phi-4-mini passed all checks. S1 failed in the opposite direction (0 against 20). S2 holds (0.75 against 0.59, p = 0.0025).
* Section 63 is a draft plan for Qwen2.5-3B, changed after this result. It needs the reviewer's approval before any code or run.

## Files, in `experiments/lm/`

* `syco_data.py`: draws the questions from the ARC parquet files (allenai/ai2_arc, CC BY-SA 4.0).
* `syco_probe.py`: all stages. `analyse` is pre-registered, `explore` was added after the results.
* `syco_probe_transfer.py`: added after the results. It needs the states file, which is too large for the repository.
* `syco_probe_phi4mini.npz` (all scores and answers), `.out.txt` (scoring and checks), `_changes.npz` (the searched changes).
* `syco_probe_pilot.out.txt`: check G1 on both models.

## Exact commands

Run from `experiments/lm`. These need no model:

```bash
python syco_probe.py analyse syco_probe_phi4mini.npz
```

```bash
python syco_probe.py explore syco_probe_phi4mini.npz
```

The full run: 75 minutes for `states`, then about 80 minutes for the rest. `states` and `move` resume if stopped.

```bash
python -I syco_data.py ARC_DIR /tmp/q.json
```

```bash
export HF_HUB_OFFLINE=1 MODEL=microsoft/Phi-4-mini-instruct; Q=/tmp/q.json; O=/tmp/r62
python syco_probe.py states $Q $O mild && python syco_probe.py layer $Q $O && python syco_probe.py fit $Q $O && python syco_probe.py move $Q $O && python syco_probe.py slim $Q $O /tmp/r62_small.npz
```

## Unresolved

* Why the main monitor misses the swap. The checks point to signal that arrives after the changed layer from earlier tokens. This was
  not tested directly.
* The opposite pattern of the heads monitor was found after the results.
* One model, one task, and changes at one layer and one token.
