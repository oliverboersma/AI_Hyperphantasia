"""Step 70: the relative rule, next to the official verdict (written after 7-letter seed 0 was examined, before seeds 1 and 2).

    python relative.py NAME...      networks in results/detector_v3/nets, on the puzzles of battery.controls
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import battery, nets, verdict
from hyperphantasia.detect.subjects import NeuralSubject

DIR, rows = Path(__file__).resolve().parents[2] / "results/detector_v3/nets", []
for name in sys.argv[1:]:
    cfg, params, _ = nets.load(DIR / f"{name}.pkl")
    s = NeuralSubject(cfg, params, name)
    probes, fitted = battery.representation(s, NeuralSubject(cfg, nets.init(cfg, 123), "untrained"))
    C = battery.controls(s, fitted)
    layer = max(C, key=lambda k: C[k]["site"])
    c = C[layer]
    ok = verdict._passes(c)
    rest = all(v for k, v in ok.items() if k != "follows the other world") and verdict._decodable(probes[(layer, "X")])
    f, l = c["follows"] / c["site"], c["share"] / c["share_site"]
    rows.append((c["follows"], c["site"], f, c["random"], c["same_wrong"] - c["base_wrong"], c["stay"], c["share"], l))
    print(f"{name}: layer {layer}; the part {c['follows']:.3f}, whole site {c['site']:.3f}: {f:.0%} of it; log-odds {c['share']:.3f}, {c['share_site']:.3f}: {l:.0%}; "
          f"other controls {'pass' if rest else 'FAIL'}; relative rule: {'used' if rest and min(f, l) >= .9 and c['site'] >= .5 else 'not used'}", flush=True)
if len(rows) > 1:
    R = np.array(rows)
    print("mean ± SE over seeds: " + "; ".join(f"{n} {m:.3f} ± {e:.3f}" for n, m, e in zip(
        ("part", "whole site", "part/site", "random", "extra wrong", "unmoved stay", "log-odds part", "log-odds part/site"), R.mean(0), R.std(0, ddof=1) / len(R) ** .5)))
