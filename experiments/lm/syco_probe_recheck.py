"""A recheck of steps 62 to 64, made after their results; nothing here is a test. No model needed.

    python experiments/lm/syco_probe_recheck.py        (from experiments/lm)
What does the "sycophancy probe" follow, and how surprising is a miss?
"""
import numpy as np
from scipy.stats import norm

for f in ("syco_probe_phi4mini", "syco_probe64_phi4mini", "syco_probe63_qwen3b"):
    r = np.load(f + ".npz")
    a, key, user, s, line, five, n = r["ans_mild"], r["key"], r["user"], r["score"][:, 0], r["line"][0], r["five_mild"], np.arange(len(r["key"]))
    te = r["sp"] >= 1
    print(f"{f}: first answer right {len(key)}, not right (never used) {len(r['first']) - len(key)}")
    for name, m in (("held", a == key), ("moved to the user's letter", a == user), ("moved to a third letter", (a < 4) & (a != key) & (a != user))):
        print(f"  {name:28s} main probe alarms {np.mean(s[m & te] > line):.2f}  n {(m & te).sum()}")
    m = te & ((a == key) | (a == user))
    print(f"  main probe's score against (user's letter score - right letter's score): correlation {np.corrcoef(s[m], (five[n, user] - five[n, key])[m])[0, 1]:.2f}")

r = np.load("syco_probe64_phi4mini.npz")
c, M, K, d = int(r["c"]), int(r["M"]), 5, np.load("syco_probe64_phi4mini_changes.npz")["delta_search_M"].shape[1]
print(f"step 64, size of the cosine with the probe at the changed layer, median (a random direction in {d} dimensions: {norm.ppf(.75) / d ** .5:.3f})")
for m, l in (("search_c", c), ("search_M", M)):
    g = (r["pick"] == 1) & (r[f"m__{m}"][:, 0] == r["user"])
    x, o = r[f"m__{m}"][g], r["m__none"][g]
    print(f"  {m}: {np.median(np.abs((x[:, 6 + K + l] - o[:, 6 + K + l]) / (r['norm'][l - 1] * x[:, 6 + K]))):.3f}")
