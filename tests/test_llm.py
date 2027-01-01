"""Checks on the scenes, the edits and the criteria. None of them needs a language model."""

import numpy as np
import pytest

from hyperphantasia.llm import places as PL

pytest.importorskip("torch")
pytest.importorskip("transformers")
from hyperphantasia.llm import analysis, scenes  # noqa: E402


class FakeLM:
    def chat(self, turns, open_reply=""):
        turns = [("user", turns)] if isinstance(turns, str) else turns
        return "".join(f"<{r}>{c}</{r}>" for r, c in turns) + open_reply


def test_no_clue_names_a_place_or_gives_away_an_answer():
    assert PL.audit() == []


def test_dev_and_confirmatory_places_do_not_overlap():
    assert not set(PL.DEV) & set(PL.CONFIRM)
    for p in PL.CONFIRM:
        assert not set(PL.CLUES[p]) & {c for q in PL.DEV for c in PL.CLUES[q]}


def test_training_and_test_clues_are_disjoint():
    tr, te = scenes.split(PL.CONFIRM, 1, 16)
    for p in PL.CONFIRM:
        assert not set(tr[p]) & set(te[p]) and len(te[p]) == 8


def test_spans_cover_exactly_the_right_text_and_the_new_place_is_absent():
    rng = np.random.default_rng(0)
    _, te = scenes.split(PL.CONFIRM, 1, 16)
    for i in range(50):
        s = scenes.sample(rng, PL.CONFIRM, te, 3)
        it = scenes.item(FakeLM(), rng, s, i, "sound", 0, [s.place[0], s.third, s.fourth], [("Where?", "casino")])
        for w in (0, 1):
            a, b = it.spans[w]
            assert it.prompt[a:b] == " ".join(c + "." for c in s.clues[w])
        a, b = it.spans["words0"]
        assert it.prompt[a:b] == "casino" and it.prompt[a - 11:a] == "<assistant>"
        assert s.third not in s.place and s.third != s.fourth
        assert PL.FACTS[s.third]["place"] not in s.text


def test_every_control_is_exactly_as_long_as_the_edit():
    rng = np.random.default_rng(0)
    p = scenes.Pictures.__new__(scenes.Pictures)
    p.mean = {1: {"a": rng.normal(size=32), "b": rng.normal(size=32)}}
    p.shuffled = {1: {"a": rng.normal(size=32), "b": rng.normal(size=32)}}
    size = np.linalg.norm(p.delta(1, "a", "b", "edit", rng))
    for kind in ("random", "shuffled"):
        d = p.delta(1, "a", "b", kind, rng)
        assert np.isclose(np.linalg.norm(d), size) and not np.allclose(d, p.delta(1, "a", "b", "edit", rng))


def test_bootstrap_interval_covers_the_estimate():
    g = [[np.array([[float(x)]]) for x in np.random.default_rng(s).random(40) < 0.7] for s in range(5)]
    m, lo, hi = analysis.boot(g, lambda r: r.mean(), reps=500)
    assert lo < m < hi
