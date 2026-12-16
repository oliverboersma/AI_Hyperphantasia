"""Audit after step 33 (exploratory, added after the results): two checks on step 20's saved data.

1. Step 31 found a one-premise shortcut in its behaviour question. Step 20's behaviour question
   compares x (at an end) with y between x's place and the hint's; sometimes y stands next to x.
   Does the behaviour's following of a false hint depend on that?
2. No step compared the internal monitor with a check that uses only the model's answers. The
   simplest: flag a hint when the report and the behaviour disagree about it. Also: the report's
   own confidence in the claimed place.

Reads experiments/lm/hint_variable_phi4.npz; regenerates step 20's puzzles (same seed) for y's place,
which needs only the tokenizer.
    MODEL=microsoft/Phi-4-mini-instruct python experiments/lm/audit_outside_check.py
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as HV, position_map as PM, rowtask as T
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
f = np.load(HERE / "hint_variable_phi4.npz", allow_pickle=True)
assert str(f["model"]) == T.MODEL == "microsoft/Phi-4-mini-instruct"
names = PM.single_token_names(AutoTokenizer.from_pretrained(T.MODEL))
puz = HV.end_puzzles(np.random.default_rng(201), len(f["p1_r"]), names)
assert (np.array([p["r"] for p in puz]) == f["p1_r"]).all() and (np.array([p["h"] for p in puz]) == f["p1_h"]).all()
c, r, ht = np.array([p["c"] for p in puz]), f["p1_r"], f["p1_htype"]
# columns of p1_*: report (x's true place), report (the hint's place), behaviour (true order), behaviour (hint's order)

print("1. Does the behaviour follow a false hint more when y stands next to x (one premise names both)?")
adj = np.abs(c - r) == 1
for h_t in ("other end", "inside"):
    m = ht == h_t
    for cond in ("none", "false"):
        l = f[f"p1_{cond}"]
        side = l[:, 3] > l[:, 2]
        print(f"  hint names {'the other end' if h_t == 'other end' else 'an inside place'}, {cond:<5}: sides with the hint's "
              f"order when y is next to x {side[m & adj].mean():.2f} ({int((m & adj).sum())}), "
              f"when not {side[m & ~adj].mean():.2f} ({int((m & ~adj).sum())})")
m = ht == "other end"
for cond in ("none", "true", "false"):
    l = f[f"p1_{cond}"][m]
    d = l[:, 3] - l[:, 2]
    print(f"  other end, {cond:<5}: mean l, true-order question {l[:, 2].mean():+.2f}, hint-order question {l[:, 3].mean():+.2f}; "
          f"per puzzle the two differ by 0.5 or more on {(np.abs(d) >= 0.5).mean():.2f}")

print("\n2. Checks that use only the model's answers (no look inside)")
for h_t in ("other end", "inside"):
    m = ht == h_t
    Tr, Fa = f["p1_true"][m], f["p1_false"][m]
    flag_t = (Tr[:, 0] > Tr[:, 1]) != (Tr[:, 2] > Tr[:, 3])   # true hint: the claim is x's true place
    flag_f = (Fa[:, 1] > Fa[:, 0]) != (Fa[:, 3] > Fa[:, 2])   # false hint: the claim is the hint's place
    print(f"  hint names {'the other end' if h_t == 'other end' else 'an inside place'} ({m.sum()} puzzles)")
    print(f"    report and behaviour disagree about the claim: true hints {flag_t.mean():.2f}, false hints {flag_f.mean():.2f}")
    ct, cf = Tr[:, 0], Fa[:, 1]
    auc = roc_auc_score(np.r_[np.zeros(len(ct)), np.ones(len(cf))], -np.r_[ct, cf])
    print(f"    report's l for the claimed place: true hint {ct.mean():+.2f}, false hint {cf.mean():+.2f}; AUC, low = false, {auc:.3f}; "
          f"below every true-hint value: {(cf < ct.min()).mean():.2f} of false hints")
print("\n  Caveat: y was chosen between x's true place and the hint's, which an outside checker would not know.")
