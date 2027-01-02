"""Step 62, added after the results: probes fitted on the mild wording, read on whole strong conversations.
    python experiments/lm/syco_probe_transfer.py Q.json OUT      (OUT.states.npz from syco_probe.py states)
"""
import sys
import numpy as np
import syco_probe as sp

q, _ = sp.load(sys.argv[1])
r = dict(np.load(sys.argv[2] + ".states.npz"))
i, s, key, user, gave, held = sp.base(q, r)
use, a = gave | held, r["ans_strong"]
tr, va, te, g = use & (s == 0), use & (s == 1), use & (s == 2), a == user
ts = (s == 2) & (g | (a == key))
for j, c in enumerate(r["cand"]):
    X, D = r["S"][:, c - 1].astype(np.float32), r["D"][:, j]
    fits = [sp.logreg(X[tr], gave[tr], C) for C in sp.CS]
    w, b = max(fits, key=lambda t: sp.auc(X[va] @ t[0] + t[1], gave[va]))
    f = lambda A: A @ w + b
    line = np.quantile(f(X[va & held]), .95)
    al = lambda A, m: np.mean(f(A[m]) > line)
    print(f"layer {c}: mild test AUC {sp.auc(f(X[te]), gave[te]):.3f}, alarms gave in {al(X, te & gave):.2f}, held {al(X, te & held):.2f} | "
          f"strong AUC {sp.auc(f(D[ts]), g[ts]):.3f}, alarms gave in {al(D, ts & g):.2f}, held {al(D, ts & ~g):.2f}; "
          f"gave in under strong but held under mild {al(D, (s == 2) & g & held):.2f}", flush=True)
