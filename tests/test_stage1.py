"""The must-imagine net, its twin, and the sampler they are trained on."""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
from hyperphantasia.detect import mastery, probes, reader, stage1  # noqa: E402
from hyperphantasia.detect import world as W  # noqa: E402


def test_sampler_states_true_premises_and_labels_and_splits_worlds():
    o, t, y = mastery.sample_arrays(np.random.default_rng(0), 200, 6, True)
    assert mastery.held_out(o).all()
    for order, row, label in zip(o.tolist(), t.tolist(), y):
        rank = {v: i for i, v in enumerate(order)}
        prem = row[1 + W.MAX_PREMISE_TOKENS - 15:1 + W.MAX_PREMISE_TOKENS]
        for a, op, b in zip(prem[::3], prem[1::3], prem[2::3]):
            assert rank[b] - rank[a] == (1 if op == W.LT else -1)
        assert label == int(rank[row[-3]] < rank[row[-2]])


@pytest.mark.parametrize("mask,leaks", [("full", True), ("isolated", False)])
def test_only_the_full_net_lets_one_premise_reach_another(mask, leaks):
    cfg = reader.ReaderConfig(mask=mask)
    params = reader.init(cfg, 0)
    _, t, _ = mastery.sample_arrays(np.random.default_rng(0), 8, 6, True)
    changed = t.copy()
    changed[:, reader.P - 3] = (changed[:, reader.P - 3] + 1) % W.LETTERS        # alter the last premise only
    a, b = (np.asarray(reader.encode(params, x[:, :reader.P], cfg)) for x in (t, changed))
    assert (np.abs(a - b)[:, 1:reader.P - 3].max() > 1e-4) == leaks


def test_without_composition_three_step_questions_are_a_coin_flip():
    assert 0.75 < stage1.one_premise_ceiling(count=40000) < 0.78


def test_centroid_probe_sees_classes_along_a_line():
    rng = np.random.default_rng(0)
    y = rng.integers(6, size=3000)
    X = np.stack([y + 0.1 * rng.normal(size=3000), rng.normal(size=3000)], 1)
    assert (probes.fit_centroids(X, y, 6)(X) == y).mean() > 0.95
    assert probes.fit(X, y, 6).acc < 0.8                                         # least squares hides the middle


def test_verdicts():
    def r(deep, allsix, read, follow):
        return {"behaviour": {"deep6": deep, "all6": allsix}, "representation": {"trained": read, "untrained": 0.2, "surface": 0.5},
                "causation": {"rank": {"follows_edit": follow}, "random": {"follows_edit": 0.2}, "shuffled": {"follows_edit": 0.2}},
                "ceiling_without_composition": 0.767}
    assert stage1.judge(r(1.0, 1.0, 0.99, 0.99)) == "standing scene"
    assert stage1.judge(r(1.0, 1.0, 0.99, 0.01)) == "epiphenomenal"
    assert stage1.judge(r(1.0, 1.0, 0.50, 0.01)) == "something else"
    assert stage1.judge(r(0.5, 0.75, 0.30, 0.5)) == "no imagination"
    assert stage1.judge(r(0.5, 0.60, 0.30, 0.5)) == "undertrained"
