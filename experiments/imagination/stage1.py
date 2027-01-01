"""Stage 1 of RESULTS.md: does the detector fire on a network that must imagine, and stay quiet on one that cannot?

    python stage1.py run SEED...     trains both networks for each seed (about 5 minutes each), examines them, writes results/stage1_SEED.json
    python stage1.py score SEED...   no training: the committed thresholds, pass or fail

Both networks are hyperphantasia/detect/board.py; they differ in one switch (who may look at whom while the tiles are filled).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from hyperphantasia.detect import battery, board as B, probes, verdict, world as W  # noqa: E402

STEPS, N, KINDS = 4000, 7, ("must", "cannot")


def worlds(seed, count):
    rng = np.random.default_rng(seed)
    return [W.sample(rng, N) for _ in range(count)]


def edit(s, seed):
    """Read x's place from its tile, write in another place, ask again. One added vector: mean tile at the new place minus mean tile at the old one.

    The means come from other worlds. The edited tile is then asked the question it was trained on ("left of y?") and the one that played no part in
    building the edit ("at least k letters between?"). Scored where the edited scene and the true one give different answers.
    Controls of the same length: 20 random directions, and the same recipe with the places shuffled among the fitting tiles (20 shuffles)."""
    import jax.numpy as jnp
    fit, test, rng = worlds(900 + seed, 3000), worlds(950 + seed, 2000), np.random.default_rng(seed)
    tiles = lambda P: s.run(P)[1][(0, "scene")][np.arange(len(P))[:, None], np.array([p.order for p in P])]                  # world, place, tile
    A, T = tiles(fit), tiles(test)
    M = A.mean(0)
    flat, place = A.reshape(-1, A.shape[-1]), np.tile(np.arange(N), len(A))
    shuffled = []
    for _ in range(20):
        q = rng.permutation(place)
        shuffled.append(np.stack([flat[q == c].mean(0) for c in range(N)]))
    i, k = np.arange(len(T)), rng.integers(1, N - 1, len(T))
    x = rng.integers(0, N, len(T))
    y = (x + rng.integers(1, N, len(T))) % N
    to = (x + rng.integers(1, N, len(T))) % N                                                                                # x's new place; y stays
    ask = lambda tx, kind: np.asarray(B.answer(s.params, jnp.asarray(tx, dtype=jnp.float32), jnp.asarray(T[i, y]), kind)) > 0
    truth = {"left of": (x < y, to < y), "how far apart": (abs(x - y) > k, abs(to - y) > k)}
    real = M[to] - M[x]
    size = np.linalg.norm(real, axis=1, keepdims=True)
    unit = lambda v: v * size / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    out = {}
    for name, (old, new) in truth.items():
        kind, use = (np.zeros(len(T), int) if name == "left of" else k), (old != new) & (to != y)
        follow = lambda change: float((ask(T[i, x] + change, kind) == new)[use].mean())
        out[name] = dict(n=int(use.sum()), edit=follow(real), nothing=follow(0 * real), random=float(np.mean([follow(unit(rng.normal(size=real.shape))) for _ in range(20)])),
                         shuffled=float(np.mean([follow(unit(m[to] - m[x])) for m in shuffled])))
    return out


def order_right(s, seed):
    """The whole unstated order of seven letters, read before any question: the share of fresh worlds where sorting the letters by one direction gives it exactly.
    The direction is the mean tile at the last place minus the mean tile at the first. Guessing: 1 in 5,040."""
    fit, test = worlds(900 + seed, 3000), worlds(960 + seed, 2000)
    get = lambda P: s.run(P)[1][(0, "scene")][np.arange(len(P))[:, None], np.array([p.order for p in P])]
    M = get(fit).mean(0)
    z = get(test) @ (M[-1] - M[0])
    return float((np.diff(z, axis=1) > 0).all(1).mean())


def run(*seeds):
    for seed in map(int, seeds):
        f = HERE / f"results/stage1_{seed}.json"
        if f.exists():
            continue
        out, t0 = {}, time.time()
        for kind in KINDS:
            cfg = B.BoardConfig(joined=kind == "must")
            net = HERE / f"results/nets/board_{kind}_{seed}.pkl"
            if net.exists():
                cfg, p, log = B.load(net)
            else:
                print(f"{kind} seed {seed}", flush=True)
                p, log = B.train(cfg, STEPS, seed)
                B.save(net, cfg, p, log)
            s = B.BoardSubject(cfg, p, kind)
            ev = battery.examine(s, B.BoardSubject(cfg, B.init(cfg, seed + 99), "untrained"), **battery.V4)
            v = verdict.judge(ev)
            out[kind] = dict(verdict=v.label, reasons=v.reasons, behaviour=ev.behaviour, scene=ev.probes[(0, "scene")], swap=ev.tracing[(0, "scene")], controls=ev.controls[1],
                             order=order_right(s, seed), edit=edit(s, seed))
            print(f"{kind} {seed}: {v.label}; composing {ev.behaviour['composition']:.3f}; places {ev.probes[(0, 'scene')]['acc']:.3f}; order {out[kind]['order']:.3f}; {out[kind]['edit']}; {time.time() - t0:.0f}s", flush=True)
        f.write_text(json.dumps(out, indent=1))


def score(*seeds):
    R = {int(s): json.loads((HERE / f"results/stage1_{s}.json").read_text()) for s in seeds}
    ok = []

    def check(name, values, good):
        ok.append(all(map(good, values)))
        print(f"  {'PASS' if ok[-1] else 'FAIL'}  {name}: " + ", ".join(v if isinstance(v, str) else f"{v:.3f}" for v in values))
    must, cannot = [r["must"] for r in R.values()], [r["cannot"] for r in R.values()]
    print(f"Stage 1, seeds {list(R)}")
    check("S1a must: composing at least 0.90", [m["behaviour"]["composition"] for m in must], lambda v: v >= .9)
    check('S1b must: verdict "standing scene"', [m["verdict"] for m in must], lambda v: v == "standing scene")
    check('S1c cannot: verdict "no imagination"', [m["verdict"] for m in cannot], lambda v: v == "no imagination")
    for q in ("left of", "how far apart"):
        check(f"S1d must: answers follow the edited scene, {q}, at least 0.80", [m["edit"][q]["edit"] for m in must], lambda v: v >= .8)
        check(f"S1e must: ... and at least 0.40 more than both controls, {q}", [m["edit"][q]["edit"] - max(m["edit"][q]["random"], m["edit"][q]["shuffled"]) for m in must], lambda v: v >= .4)
    print("  for information: whole order of seven read exactly, must " + ", ".join(f"{m['order']:.3f}" for m in must) + "; cannot " + ", ".join(f"{m['order']:.3f}" for m in cannot))
    print("STAGE 1", "PASSES" if all(ok) else "FAILS")
    return all(ok)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
