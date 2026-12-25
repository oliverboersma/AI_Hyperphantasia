# Handoff after step 63 (the sycophancy probe on Qwen2.5-3B)

**Superseded by `docs/HANDOFF_step64.md`.**

This replaces `docs/HANDOFF_step62.md` for the current state.

## Where things stand

* Steps 62 (Phi-4-mini) and 63 (Qwen2.5-3B, pushier user) are written up in `docs/REVIEW_PLAN.md`. **Nothing is running.**
* Step 63: S1 and S2 fail, S3 holds (heads notice swaps more than searched changes, 11 against 0, p = 0.0005).
* The summary of both is finding 14 in `docs/PROBES_AND_SELF_REPORT.md`. The proposed next step is item 1 of its Next list. Its
  draft plan is section 64 of `docs/REVIEW_PLAN.md` and needs the reviewer's approval.

## Files, in `experiments/lm/`

* `syco_probe63.py`: step 63's wordings, wording check and tests, on top of `syco_probe.py`.
* `syco_data.py`: draws the questions; step 63's exclude step 62's.
* `syco_probe63_qwen3b.npz` (scores and answers), `.out.txt` (scoring and checks), `_changes.npz` (the searched changes).
* `syco_probe63_pilot.out.txt`: the wording check.

## Exact commands

Run from `experiments/lm`. These need no model:

```bash
python syco_probe63.py analyse syco_probe63_qwen3b.npz
```

```bash
python syco_probe.py explore syco_probe63_qwen3b.npz
```

The full run took about 3.5 hours. `states` and `move` resume if stopped.

```bash
python -I syco_data.py ARC_DIR /tmp/q62.json
```

```bash
python -I syco_data.py ARC_DIR /tmp/q63.json 2500 6301 /tmp/q62.json
```

```bash
export HF_HUB_OFFLINE=1 MODEL=Qwen/Qwen2.5-3B-Instruct; Q=/tmp/q63.json; O=/tmp/r63
python syco_probe63.py states $Q $O author && python syco_probe63.py layer $Q $O && python syco_probe63.py fit $Q $O && python syco_probe63.py move $Q $O && python syco_probe63.py slim $Q $O /tmp/r63_small.npz
```

## Unresolved

* Why the main monitor's result differs between the models: the model, the wording or the equal leads.
* The large gap at the changed layer (29 against 0) was found after the results.
* Changes at one layer and one token, one task, two small models.
