"""The imagination detector must be right about subjects whose internals we know."""

import numpy as np
import pytest

from hyperphantasia.detect import battery, verdict
from hyperphantasia.detect import world as W
from hyperphantasia.detect.subjects import (Beginner, BreaksOnRank, BreaksOnSize, DecoyCoordinate, PartComposer, Patch,
                                             SceneEngine, SurfaceHeuristic)


def test_world_counterfactuals_do_what_they_claim():
    rng = np.random.default_rng(0)
    for _ in range(300):
        p = W.sample(rng, 5)
        assert len(p.premises) == 4
        cf = W.scene_counterfactual(p, rng)
        assert cf is not None and set(cf.order) == set(p.order) and cf.answer != p.answer
        rc = W.rank_counterfactual(p, rng)
        if rc is not None:
            assert rc.rank[p.query[1]] == p.rank[p.query[1]] and rc.answer != p.answer


def test_surface_counts_cannot_place_the_middle():
    p = W.Problem((0, 1, 2, 3, 4), ((0, W.LT, 1), (2, W.GT, 1), (2, W.LT, 3), (4, W.GT, 3)), (1, 3))
    f = W.surface_features(p)
    assert (f[1][:2] == f[2][:2]).all() and (f[2][:2] == f[3][:2]).all()  # identical counts


def test_detector_recognises_a_real_scene():
    ev = battery.examine(SceneEngine(), quick=True)
    assert verdict.judge(ev).label == "standing scene"


def test_detector_is_not_fooled_by_a_surface_heuristic():
    ev = battery.examine(SurfaceHeuristic(), quick=True)
    v = verdict.judge(ev)
    assert v.label == "no imagination"
    # Its "scene" is a lossless copy of the premises, so transplanting it does move answers;
    # the detector must not mistake that for imagination: ranks are not decodable beyond counts.
    assert ev.tracing[(1, "scene")] > 0.8
    assert ev.probes[(1, "scene")]["acc"] - ev.probes[(1, "scene")]["surface"] < 0.05


@pytest.mark.parametrize("subject", [Beginner(), PartComposer()])
def test_undertrained_is_not_called_no_imagination(subject):
    ev = battery.examine(subject, quick=True)
    assert verdict.judge(ev).label == "not trained enough"
    assert verdict.judge(ev, version=2).label == "no imagination"  # what earlier versions said


def test_new_counterfactuals_do_what_they_claim():
    rng = np.random.default_rng(3)
    for _ in range(300):
        p = W.sample(rng, 5)
        c = W.same_answer_counterfactual(p, rng)
        if c is not None:
            assert c.answer == p.answer and c.rank[p.query[0]] != p.rank[p.query[0]] and c.rank[p.query[1]] == p.rank[p.query[1]]
        q, u = W.unmoved_counterfactual(p, rng)
        assert u.order != q.order and u.query == q.query and all(u.rank[t] == q.rank[t] for t in q.query)


@pytest.mark.parametrize("subject,control", [(BreaksOnSize(), "beats random changes of the same size"),
                                             (BreaksOnRank(), "harmless when the answer is the same")])
def test_traps_fool_version_2_but_not_version_3(subject, control):
    ev = battery.examine(subject, quick=True)
    assert verdict.judge(ev, version=2).label == "on-demand scene"  # wrong: the answer never comes from x's rank
    assert verdict.judge(ev).label == "epiphenomenal"
    assert not verdict._passes(ev.controls[1])[control]


def test_real_coordinate_passes_every_control():
    ev = battery.examine(DecoyCoordinate(), quick=True)
    assert verdict.judge(ev).label == "on-demand scene" and all(verdict._passes(ev.controls[1]).values())


def test_mastery_curriculum_waits_for_mastery():
    pytest.importorskip("jax")
    from hyperphantasia.detect import nets
    cfg = nets.NetConfig(d=16, heads=2, layers=1)
    _, log = nets.train(cfg, steps=100, batch=8, log_every=100, curriculum="mastery", verbose=False)
    assert log.mastered == {}  # nothing is mastered in 100 steps, so no letter is added
    assert log.by_size[4]["composed"] is None and log.by_size[5]["composed"] is not None


def test_judging_by_composed_questions(monkeypatch):
    pytest.importorskip("jax")
    from hyperphantasia.detect import nets
    cfg = nets.NetConfig(d=16, heads=2, layers=1)
    go = lambda **k: nets.train(cfg, steps=1100, batch=2, log_every=1000, target=0.0, verbose=False, **k)[1].steps[-1]
    share = {}
    monkeypatch.setattr(nets, "by_size", lambda params, cfg, seed, count=2000, sizes=range(2, 8):
                        {n: {"all": 1.0, "stated": 1.0, "composed": share["composed"]} for n in sizes})
    share["composed"] = 0.94
    assert go() == 1000 and go(judge="composed") == 1100  # by default it stops at step 1000 all the same
    share["composed"] = 0.96
    assert go(judge="composed") == 1000
    with pytest.raises(ValueError):
        go(judge="composd")


def test_rank_subspace_patch_moves_the_engine():
    rng = np.random.default_rng(1)
    base, cf = [], []
    while len(base) < 50:
        p = W.sample(rng, 5)
        c = W.rank_counterfactual(p, rng)
        if c:
            base.append(p), cf.append(c)
    eng = SceneEngine()
    _, acts = eng.run(cf)
    pred, _ = eng.run(base, Patch(1, "X", acts[(1, "X")]))
    assert (pred == W.labels(cf)).all()


def test_network_patching_is_exact():
    pytest.importorskip("jax")
    import jax.numpy as jnp
    from hyperphantasia.detect import nets
    small = dict(d=32, layers=2, enc_layers=1)
    configs = [nets.NetConfig(kind="plain", **small), nets.NetConfig(kind="slots", k_slots=4, **small),
               nets.anchored_config(**small), nets.slot_attention_config(**small), nets.side_door_config(**small)]
    for cfg in configs:
        params = nets.init(cfg, 0)
        probs = W.batch(np.random.default_rng(2), 16)
        toks = jnp.asarray(nets.encode(cfg, probs))
        logits, resid = nets.forward(params, toks, cfg)
        pos = jnp.asarray(nets.roles(cfg)["scene"])
        same, _ = nets.forward(params, toks, cfg, 1, pos, resid[1][:, pos], jnp.eye(cfg.d))
        assert np.allclose(np.asarray(logits), np.asarray(same), atol=1e-5)  # self-patch is a no-op
