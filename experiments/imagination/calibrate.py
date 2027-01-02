"""Detector version 4 on its ten known subjects, hand-built so that the right verdict is known. Exits with an error if one is wrong."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import battery, verdict  # noqa: E402
from hyperphantasia.detect.__main__ import EXPECTED_V4, known_subjects  # noqa: E402

wrong = 0
for s in known_subjects():
    v = verdict.judge(battery.examine(s, **battery.V4))
    wrong += v.label != EXPECTED_V4[s.name]
    print("right" if v.label == EXPECTED_V4[s.name] else "WRONG", "|", s.name, "->", v.label, flush=True)
print(f"{len(EXPECTED_V4) - wrong} of {len(EXPECTED_V4)} right")
sys.exit(wrong > 0)
