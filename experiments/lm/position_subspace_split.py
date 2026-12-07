"""Step 19b, exploratory (added after seeing the confusion table): the subspace patch split by pair
type, pairs with an end against the one pair with both ranks inside, (1, 3). The pairs are rebuilt
from their seed (193) and checked against the saved ones.

    python experiments/lm/position_subspace_split.py position_subspace_phi4.npz
"""

import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

f = np.load(sys.argv[1], allow_pickle=True)
items = PM.make_pairs(np.random.default_rng(193), len(f["kind"]), PM.single_token_names(AutoTokenizer.from_pretrained(T.MODEL)))
assert [it["kind"] for it in items] == list(f["kind"]) and [it["ans_s"] for it in items] == list(f["ans_s"])
ab = np.array([tuple(sorted((it["a"], it["b"]))) for it in items])
inside = (ab[:, 0] == 1) & (ab[:, 1] == 3)
sgn = np.where(f["ans_s"] == 1, 1.0, -1.0)
rng = np.random.default_rng(0)
for k in PM.KINDS:
    for nm, sel in (("with an end", ~inside), ("(1, 3) only", inside)):
        m = (f["kind"] == k) & sel
        tot = (sgn * (f["l_src"] - f["l_base"]))[m]
        idx = rng.integers(0, m.sum(), (2000, m.sum()))
        lo, hi = np.percentile(tot[idx].mean(1), [2.5, 97.5])
        row = []
        for j, s in enumerate(f["sub_names"]):
            v, (a, b) = PM.share((sgn * (f["l_patched"][j] - f["l_base"]))[m], tot, rng)
            row.append(f"{s} {v:.2f} [{a:.2f}, {b:.2f}]")
        print(f"{k:<10}{nm:<13}n={m.sum():3d}  source minus base {tot.mean():.2f} [{lo:.2f}, {hi:.2f}]  " + "  ".join(row))
