"""Step 31, a check added after the results: why the means subspace had 3 dimensions, not 2.

Refits step 31's fit set (same seed) and prints the singular values of the centred rank means
in float32, as the run computed them, and in float64.
    MODEL=... python experiments/lm/inside_patch_means_check.py
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, inside_patch as IP, inside_reading as I, position_map as PM, rowtask as T

L_star, _ = IP.LAYERS[T.MODEL]
P = PM.Patcher(T.Model())
names = PM.single_token_names(P.m.tok)
fit = I.inside_puzzles(np.random.default_rng(310), IP.N_FIT, names)
X = H.x_resid(P, [T.text(it["p"], T.report_q(it["x"], 0)) for it in fit], [it["x"] for it in fit], L_star)
y = np.array([it["r"] for it in fit])
print(T.MODEL, "layer", L_star, "X dtype", X.dtype)
for dt in (np.float32, np.float64):
    means = np.stack([X.astype(dt)[y == r].mean(0) for r in (1, 2, 3)])
    s = np.linalg.svd((means - means.mean(0)).T, compute_uv=False)
    print(f"{dt.__name__}: singular values {s}, s3/s1 {s[2] / s[0]:.1e}, kept at 1e-6: {int((s > 1e-6 * s.max()).sum())}")
print(f"norm of each rank mean {np.linalg.norm(means, axis=1).round(2)}; "
      f"distance of each from their average {np.linalg.norm(means - means.mean(0), axis=1).round(3)}")
