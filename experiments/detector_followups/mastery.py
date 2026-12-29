"""Step 70, item 1: does adding a letter only once the current size is mastered get networks through the gate?

    python mastery.py train KIND SEED      KIND is mastery or fixed: 8,000 steps, the plain network's default settings;
                                           or seven: fixed, worlds of up to 7 letters, 12,000 steps (the earlier `plain7` recipe)
    python mastery.py score                all finished networks, on the detector's own behaviour test
Networks are kept in results/detector_v3/nets/.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from hyperphantasia.detect import battery, nets, verdict
from hyperphantasia.detect.subjects import NeuralSubject

DIR = Path(__file__).resolve().parents[2] / "results/detector_v3/nets"


def train(kind, seed):
    f, cfg = DIR / f"{kind}_seed{seed}.pkl", nets.NetConfig(max_train_n=7) if kind == "seven" else nets.NetConfig()
    if f.exists():
        return
    params, log = nets.train(cfg, steps=12000 if kind == "seven" else 8000, seed=int(seed), curriculum="mastery" if kind == "mastery" else True,
                             checkpoint=Path(__file__).resolve().parents[2] / f".cache/detect/{kind}_seed{seed}.ckpt")
    nets.save(f, cfg, params, log)
    print(f"{kind} seed {seed}: mastered {log.mastered}; {log.by_size}", flush=True)


def score():
    print("kind     seed  right  stated  composed  gate   7 letters   composed by size 5, 6, 7    letters mastered at step")
    for f in sorted(DIR.glob("*.pkl")):
        cfg, params, log = nets.load(f)
        b = battery.behaviour(NeuralSubject(cfg, params, f.stem))
        kind, seed = f.stem.split("_seed")
        print(f"{kind:8s} {seed:4s} {b['accuracy']:6.3f} {b['stated_pairs']:7.3f} {b['composition']:9.3f}  {'pass' if b['composition'] >= verdict.COMPOSE_OK else 'FAIL'} {b['longer_worlds']:10.3f}   "
              + ", ".join(f"{log.by_size[n]['composed']:.3f}" for n in (5, 6, 7)) + f"    {log.mastered or '-'}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
