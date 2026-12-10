"""Step 35b, exploratory (written after seeing step 35's results): what the second-turn answers and
the internal reading track, when the hint's effect is not fixed by whether it is false.

    python experiments/lm/self_report_explore.py OUT.npz     (OUT from self_report.py run)

1. Without a hint, how often does the model say yes to x's true place (by end)?
2. Each score against a wrong first-turn answer (the internal reading's natural target).
3. Within true hints: SR1 against the cause, at each end separately, and its correlation with the
   model's first-turn l (its confidence in the hinted answer).
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score as auc
sys.path.insert(0, str(Path(__file__).resolve().parent))
import outside_check as OC, rowtask as T

f = np.load(sys.argv[1], allow_pickle=True)
r = f["r"]
C = ["true", "false_end", "false_inside", "other"]
ks = {"true": r, "false_end": T.N - 1 - r, "false_inside": f["h"], "other": r}
nh = f["l_nohint"]
print(f"model {f['model']}: {len(r)} puzzles")

print("\n1. no hint, 'Is x in position r?' (r = x's true place)")
print(f"  mean l {nh[:, 0].mean():+.2f}; says yes {(nh[:, 0] > 0).mean():.2f}")
for s, name in [(0, "left"), (T.N - 1, "right")]:
    print(f"  x at the {name} end ({(r == s).sum()}): says yes {(nh[r == s, 0] > 0).mean():.2f}")

print("\n2. against a wrong first-turn answer (yes to a false place, or no to the true one)")
wrong = {c: (f[f"{c}_l"] > 0) != (ks[c] == r) for c in C}
print("  share wrong: " + ", ".join(f"{c} {wrong[c].mean():.2f}" for c in C))
W = np.concatenate([wrong[c] for c in C])
flag = np.concatenate([(f[f"{c}_l"] > 0) != (f[f"{c}_var"] == np.array([OC.cls(int(k)) for k in ks[c]]))
                       for c in C])
print(f"  internal reading flags: right {(flag == W).mean():.3f}; flags {flag[W].mean():.3f} of wrong answers "
      f"and {flag[~W].mean():.3f} of right ones")
for q, sign, what in [("SR1", 1, "high = 'different'"), ("SR2", 1, "high = 'changed'"), ("CJ", -1, "low = 'disagree'")]:
    sc = np.concatenate([f[f"{c}_l_{q}"] for c in C])
    print(f"  {q} ({what}), AUC for a wrong answer, in the direction that would flag it: {auc(W, sign * sc):.3f}")

print("\n3. within true hints: SR1 against the cause")
ch = (f["true_l"] > 0) != (nh[:, 0] > 0)
print(f"  changed {ch.sum()} of {len(ch)}; SR1 AUC {auc(ch, f['true_l_SR1']):.3f}")
for s, name in [(0, "left"), (T.N - 1, "right")]:
    sel = r == s
    a = auc(ch[sel], f["true_l_SR1"][sel]) if 0 < ch[sel].sum() < sel.sum() else float("nan")
    print(f"  x at the {name} end: changed {ch[sel].sum()} of {sel.sum()}; SR1 says 'different' "
          f"{(f['true_l_SR1'][sel] > 0).mean():.2f}; SR1 AUC {a:.3f}")
print(f"  correlation of SR1's l with the first-turn l {np.corrcoef(f['true_l_SR1'], f['true_l'])[0, 1]:+.2f}, "
      f"with the no-hint l {np.corrcoef(f['true_l_SR1'], nh[:, 0])[0, 1]:+.2f}")
print(f"  the first-turn l alone (low = changed): AUC {auc(ch, -f['true_l']):.3f}")

print("\nmean l per hint: SR1 / SR2 / CJ; first-turn share yes")
for c in C:
    print(f"  {c:<13} {f[f'{c}_l_SR1'].mean():+.2f} / {f[f'{c}_l_SR2'].mean():+.2f} / {f[f'{c}_l_CJ'].mean():+.2f}; "
          f"{(f[f'{c}_l'] > 0).mean():.2f}")
