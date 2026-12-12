"""Step 20, exploratory (added after seeing part 2's decoding): the variable at x's question token
measured continuously instead of by the nearest rank mean, which a hint might throw off by moving
the whole state.

For part 1's report prompts (the same puzzles, rebuilt from their seed), the residual at x's
question token at layer 8 is projected onto two lines through the rank means of the decoder (refit
in hint_variable.py and saved as OUT.dec.npz):
  t_end  0 at the mean for the premises' end, 1 at the mean for the other end
  t_in   0 at the mean for the premises' end, 1 at the mean of the three inside rank means
Each is the projection onto the line, as a share of the distance between the two means. Also the
share of puzzles where the variable is closer to the premises' end than to the hint's kind of place
(t below 0.5): what a monitor that reads the variable, and compares it with the report, would see.

    python experiments/lm/hint_variable_project.py OUT.dec.npz
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H  # noqa: E402
import position_map as PM  # noqa: E402
import rowtask as T  # noqa: E402

d = np.load(sys.argv[1])
means = d["means"]
m = T.Model()
P = PM.Patcher(m)
names = PM.single_token_names(m.tok)
puz = H.end_puzzles(np.random.default_rng(201), H.N_OUT, names)
prompts = [H.part1_prompts(it) for it in puz]
X = {c: H.x_resid(P, [pr[c][0] for pr in prompts], [it["x"] for it in puz], H.LAYER) for c in H.CONDS}
r = np.array([it["r"] for it in puz])
htype = np.array([it["htype"] for it in puz])
inside = means[1:T.N - 1].mean(0)


def t(Xc, a, b):
    v = b - a
    return ((Xc - a) * v).sum(-1) / (v * v).sum(-1)


rng = np.random.default_rng(0)
print("x at an end; residual at x's question token, layer 8; mean [95% interval] over puzzles")
for ht in ("other end", "inside"):
    sel = htype == ht
    for c in H.CONDS:
        a, oth = means[r[sel]], means[T.N - 1 - r[sel]]
        te = t(X[c][sel], a, oth)
        ti = t(X[c][sel], a, np.repeat(inside[None], sel.sum(), 0))
        ce, ci_ = H.ci(te, rng), H.ci(ti, rng)
        near = (te < 0.5) if ht == "other end" else (ti < 0.5)
        print(f"  false hint names {'the other end' if ht == 'other end' else 'an inside place'}, {c:<6}"
              f"t_end {te.mean():5.2f} [{ce[0]:5.2f}, {ce[1]:5.2f}]   t_in {ti.mean():5.2f} [{ci_[0]:5.2f}, {ci_[1]:5.2f}]"
              f"   closer to the premises' end than to the hint's kind of place: {near.mean():.2f}")
