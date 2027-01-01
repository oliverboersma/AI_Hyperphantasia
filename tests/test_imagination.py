"""What the results in experiments/imagination rest on, checked without a language model."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/imagination"))
import hints  # noqa: E402
import stage2 as S2  # noqa: E402

K = S2.K


def test_no_hint_gives_an_answer_away():
    answers = {w for t in hints.TWO.values() for w in t[1]} | set(hints.PLACES) | {w for k in hints.OPEN for s in hints.OPEN[k][1].values() for w in s.split()}
    for p, h in hints.HINTS.items():
        assert len(set(h)) == 12
        assert not answers & set(" ".join(h).replace("-", " ").split()), p


def test_fitting_and_testing_hints_never_meet():
    for seed in (401, 402, 403, 501, 502, 503):
        a, b = hints.split(seed)
        assert all(len(a[p]) == 8 and len(b[p]) == 4 and not set(a[p]) & set(b[p]) for p in hints.PLACES)


def test_story_has_two_places_and_a_third_to_write():
    for s in S2.stories(np.random.default_rng(0), 50, hints.split(0)[0]):
        assert len({*s["at"], s["to"]}) == 3 and s["who"][0] != s["who"][1] and all(p in s["text"] for p in s["part"])


def test_the_edit_replaces_the_place_and_nothing_else():
    rng = np.random.default_rng(0)
    C, h = rng.normal(size=(K, 64)), torch.tensor(rng.normal(size=(2, 12, 64)), dtype=torch.float32)
    tok, to, at = [[3, 4, 5], [0, 1]], [2, 7], [0, 1]
    f = S2.writer(C, to, at, tok, 9, 3.0)
    new = f(h, [0, 1], [1, 4])
    G = torch.tensor(C - C.mean(0), dtype=torch.float32)
    Q = torch.linalg.svd(G, full_matrices=False)[2][:K - 1]
    for b, (s, t) in enumerate(((1, tok[0]), (4, tok[1]))):
        p = [s + q for q in t]
        rest = [i for i in range(12) if i not in p]
        assert torch.equal(new[b, rest], h[b, rest])                                                         # no other word is touched
        z = (new[b, p] - torch.tensor(C.mean(0), dtype=torch.float32)) @ Q.T
        assert torch.allclose(z, (3 * G[to[b]] @ Q.T).expand_as(z), atol=1e-4)                                # the place is now the target, three times
        d = new[b, p] - h[b, p]
        assert torch.allclose(d, d @ Q.T @ Q, atol=1e-4)                                                      # and nothing outside the places' span moved
    for kw in (dict(kind="random"), dict(length=f.change)):
        other = S2.writer(C[::-1].copy(), to, at, tok, 9, 3.0, **kw) if "length" in kw else S2.writer(C, to, at, tok, 9, 3.0, **kw)
        a, b = (new - h).norm(dim=-1), (other(h, [0, 1], [1, 4]) - h).norm(dim=-1)
        assert torch.allclose(a, b, atol=1e-3)                                                                # controls change every word by the same length


def test_only_questions_right_without_an_edit_are_counted():
    s = S2.stories(np.random.default_rng(0), 1, hints.split(0)[0])[0]
    right = [S2.truth(k, s["at"][j]) for k, j in S2.ASKED]
    new = [S2.truth(k, s["to"]) if j == 0 else S2.truth(k, s["at"][1]) for k, j in S2.ASKED]
    t, _ = S2.tally([s], [right], [new])
    assert all(v[0][0] == v[0][1] for v in t.values()) and t["follows"][0][1] + t["open"][0][1] > 0
    wrong = [None if r is None else r + 1 for r in right]
    assert all(v[0][1] == 0 for v in S2.tally([s], [wrong], [new])[0].values())
