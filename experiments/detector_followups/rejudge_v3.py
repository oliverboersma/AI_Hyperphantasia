"""Step 70: what version 3 of the detector says about networks examined earlier, from their saved evidence. No network is run."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import verdict
from hyperphantasia.detect.battery import Evidence

seen = set()
for f in sorted(Path(__file__).resolve().parents[2].glob("results/**/imagination_report.json")):
    for r in json.loads(f.read_text()):
        if r["subject"].startswith("known") or f.parent.name == "detector_v3":
            continue
        k = lambda s: (int(s.split(":")[0]), s.split(":")[1])
        ev = Evidence(r["subject"], r["behaviour"], {k(a): b for a, b in r["probes"].items()}, {k(a): b for a, b in r["tracing"].items()},
                      {int(a): b for a, b in r["subspace"].items()})
        b = r["behaviour"]
        print(f"{f.parent.name:16s} {r['subject'][:46]:46s} composed {b['composition']:.2f} stated {b['stated_pairs']:.2f} | version 2: {verdict.judge(ev, 2).label:18s} version 3: {verdict.judge(ev).label}")
