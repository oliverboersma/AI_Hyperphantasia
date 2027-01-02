"""Checks on two-part scenes and their edits. None of them needs a language model."""

import numpy as np
import pytest

from hyperphantasia.llm import parts as P

pytest.importorskip("torch")
pytest.importorskip("transformers")
from hyperphantasia.llm import analysis4, partpics as PP  # noqa: E402


class FakeLM:
    def chat(self, turns, open_reply=""):
        turns = [("user", turns)] if isinstance(turns, str) else turns
        return "".join(f"<{r}>{c}</{r}>" for r, c in turns) + open_reply


def fake_parts(places=P.CONFIRM, d=16, n=3):
    """Activations that say exactly which cell they came from."""
    x = PP.Parts.__new__(PP.Parts)
    x.places, x.layers = places, (1,)
    x.cell = [(p, s) for p in places for s in P.SEASONS for _ in range(n)]
    x.scenes = list(x.cell)
    x.cells = {c: np.array([y == c for y in x.cell]) for c in dict.fromkeys(x.cell)}
    rng = np.random.default_rng(0)
    x.X = {1: rng.normal(size=(len(x.cell), d))}
    x.label = {1: {w: rng.normal(size=d) for w in (*places, *P.SEASONS)}}
    return x


def test_no_clue_names_a_part_or_gives_away_an_answer():
    assert P.audit() == []


def test_dev_and_confirm_places_are_disjoint_and_complete():
    assert not set(P.DEV) & set(P.CONFIRM)
    for p in (*P.DEV, *P.CONFIRM):
        assert len(set(P.OBJECTS[p])) == 12 and all(len(set(P.BOTH[f][p])) == 2 for f in P.BOTH)


def test_matched_season_cues_stay_together_and_test_clues_are_new():
    (_, tr), (_, te) = P.split(P.CONFIRM, 3)
    frame = {c: i for s in P.SEASONS for i, c in enumerate(P.CUES[s])}
    assert {frame[c] for c in tr["winter"]} == {frame[c] for c in tr["summer"]}
    assert not {frame[c] for s in P.SEASONS for c in tr[s]} & {frame[c] for s in P.SEASONS for c in te[s]}


@pytest.mark.parametrize("style", ["list", "letter"])
def test_question_options_mean_what_they_should(style, monkeypatch):
    monkeypatch.setattr(P, "STYLE", style)
    rng = np.random.default_rng(0)
    _, te = P.split(P.CONFIRM, 1)
    for i in range(40):
        s = P.sample(rng, P.CONFIRM, te, people=1 + i % 2)
        it = P.ask(FakeLM(), rng, s, i, "act", 0)
        k = P.SEASONS.index(s.season[0])
        want = [P.BOTH["act"][s.place[0]][k], P.BOTH["act"][s.place[0]][1 - k], P.BOTH["act"][s.third][k], P.BOTH["act"][s.third][1 - k]]
        lines = dict(x.split(". ", 1) for x in it.prompt.split("?\n")[1].split("\n\n")[0].split("\n"))
        assert [lines[o] for o in it.options] == want
        a, b = it.spans[0]
        assert all(c.split(" ", 1)[1] in it.prompt[a:b] for c in s.clues[0]) and s.third not in s.place


@pytest.mark.parametrize("plan", [{"place": "lake"}, {"season": "summer"}, {"place": "lake", "season": "summer"}])
def test_an_edit_never_uses_the_combination_it_ends_at(plan):
    x = fake_parts()
    rng = np.random.default_rng(0)
    s = P.sample(rng, P.CONFIRM, P.split(P.CONFIRM, 1)[1], cell=("cafe", "winter"))
    fin = PP.final_cell(s, plan)
    before = {k: x.delta(1, k, s, v, "clue", rng, None, fin) for k, v in plan.items()}
    x.X[1][x.cells[fin]] += 100.0
    for k, v in plan.items():
        assert np.allclose(before[k], x.delta(1, k, s, v, "clue", rng, None, fin))


def test_controls_and_rival_are_exactly_as_long_as_the_edit():
    x, rng = fake_parts(), np.random.default_rng(0)
    s = P.sample(rng, P.CONFIRM, P.split(P.CONFIRM, 1)[1], cell=("cafe", "winter"))
    for part, new in (("place", "lake"), ("season", "summer")):
        fin = PP.final_cell(s, {part: new})
        v = x.delta(1, part, s, new, "clue", rng, None, fin)
        for kind in ("label", "random", "shuffled"):
            u = x.delta(1, part, s, new, kind, rng, rng.permutation(len(x.cell)), fin)
            assert np.isclose(np.linalg.norm(u), np.linalg.norm(v)) and not np.allclose(u, v)


def made_up(clue, label, n=40):
    """Rows in which each edit works for the given share of scenes."""
    conds = ["clean", *(f"{p}/{k}" for p in ("place", "season") for k in ("clue", "label", "label2", "random", "shuffled")),
             *(f"both/{k}" for k in ("clue", "label", "random", "shuffled"))]
    goal = {"place": 2, "season": 1, "both": 3}
    rows = []
    for i in range(n):
        for f in ("act", "thing", "place", "season", "month"):
            out = {}
            for c in conds:
                part, _, kind = c.partition("/")
                share = {"clue": clue, "label": label, "label2": label}.get(kind, 0)
                hit = (i * 7 % n) / n < share
                pick = (goal[part] if f in analysis4.COMB else int(f == part or (f == "month" and part == "season") or part == "both")) if hit else 0
                out[c] = [0.0 if j == pick else -5.0 for j in range(4 if f in analysis4.COMB else 2)]
            rows.append({"scene": i, "family": f, "out": out})
        rows += [{"scene": i, "family": "act", "genuine": g, "right": 1} for g in ("place", "season")]
    good, bad = [1] * 30, [i % 4 == 0 for i in range(30)]
    read = {p: {**{k: bad for k in (*analysis4.TEXT, "shuffled labels")}, "layer 12": good, "layer 30": good} for p in ("place", "season")}
    return {"edit": rows, "read": read}


@pytest.mark.parametrize("clue,label,want", [(.9, .9, "JUST A LABEL"), (.9, .3, "SCENE WITH PARTS"), (.1, .1, "NOT SHOWN")])
def test_the_verdict_follows_the_rule(clue, label, want, monkeypatch):
    fast = lambda g, f, **_: analysis4_boot(g, f, reps=60)
    from hyperphantasia.llm.analysis import boot as analysis4_boot
    monkeypatch.setattr(analysis4, "boot", fast)
    D = [made_up(clue, label) for _ in range(3)]
    *_, verdict = analysis4.criteria(D, analysis4.read_stats(D), analysis4.edit_stats(D))
    assert verdict.startswith(want)


# ------------------------------------------------------------------ H5
from hyperphantasia.llm import analysis5, places as PL, scenes as S, stage5  # noqa: E402


@pytest.mark.parametrize("claim", [*stage5.CLAIMS])
def test_a_natural_disagreement_contains_the_clues_the_claim_and_nothing_about_c(claim):
    rng = np.random.default_rng(0)
    _, te = S.split(PL.CONFIRM, 1, 16)
    s = S.sample(rng, PL.CONFIRM, te, 3)
    t = stage5.dialogue(s, claim, PL.CONFIRM, stage5.name(s.fourth))
    said = " ".join(x for _, x in t).replace(stage5.menu(s, PL.CONFIRM), "")
    assert t[-1] == ("assistant", stage5.name(s.fourth)) and s.text in said
    assert f"{s.names[0]} is at the {stage5.name(s.fourth)}" in said and stage5.name(s.third) not in said


@pytest.mark.parametrize("pic,words,want", [(.8, .1, "YES"), (.1, .8, "NO")])
def test_h5_verdict_is_symmetric(pic, words, want):
    def rows(seed):
        out = []
        for i in range(20):
            for c in analysis5.CONDS:
                for j in range(10):
                    u = j / 10
                    follow = {"untouched": "A" if u < pic else "D", "picture": "C" if u < pic else "D", "words": "C" if u < words else "A"}.get(c, "D")
                    out.append({"claim": "x", "scene": i, "condition": c, "choice": follow, "picture": {"30": "A"}})
        return {"rows": out}
    T, n = analysis5.stats([rows(k) for k in range(3)])
    assert n == 60 and analysis5.verdict(T).startswith(want)
