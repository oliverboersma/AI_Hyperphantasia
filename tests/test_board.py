"""The two board networks: same weights and sizes; only one of them can let a fact reach a letter that it does not name."""
import numpy as np
import pytest

pytest.importorskip("jax")
from hyperphantasia.detect import board as B, world as W  # noqa: E402


def far_effect(joined):
    """The largest change of a letter's tile when a fact that does not name the letter is turned round."""
    cfg = B.BoardConfig(joined=joined)
    p, rng, most = B.init(cfg, 1), np.random.default_rng(0), 0.0
    for q in [W.sample(rng, 5) for _ in range(20)]:
        e, x = B.encode([q]), q.order[0]
        s = next(k for k in range(B.P) if e[0, k, 0] != W.PAD and x not in e[0, k])
        f = e.copy()
        f[0, s, 1] = W.LT + W.GT - f[0, s, 1]
        most = max(most, float(np.abs(np.asarray(B.board(p, e, cfg))[0, x] - np.asarray(B.board(p, f, cfg))[0, x]).max()))
    return most


def test_only_the_joined_network_can_chain_facts():
    assert far_effect(True) > 1e-3
    assert far_effect(False) == 0.0


def test_a_tile_does_not_depend_on_which_tiles_are_asked_for():
    cfg = B.BoardConfig()
    p, rng = B.init(cfg, 1), np.random.default_rng(0)
    q = [W.sample(rng, 5) for _ in range(8)]
    e, L = B.encode(q), np.array([r.order for r in q])
    assert np.allclose(np.asarray(B.board(p, e, cfg))[np.arange(8)[:, None], L], np.asarray(B.board(p, e, cfg, L)), atol=1e-5)
