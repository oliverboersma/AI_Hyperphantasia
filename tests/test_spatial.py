import itertools
import random
import time
from itertools import permutations

from hyperphantasia import PhantasiaLoop, Scene, Status, reason
from hyperphantasia.domains.spatial import Atom, AxisSpace, holds
from hyperphantasia.scene import Query


def test_shared_anchor_is_indeterminate_and_surprising():
    i = reason("The cup is left of the plate. The fork is left of the plate. Is the fork left of the cup?")
    assert i.status is Status.POSSIBLE
    assert i.glance is Status.IMPOSSIBLE  # the first picture puts things in mention order
    assert i.signals.surprise
    assert i.verdict.witness is not None and i.verdict.counterexample is not None


def test_transitive_chain_is_necessary_with_proof_and_two_channels():
    i = reason("The fork is left of the cup. The cup is left of the plate. "
               "The knife is right of the plate. Is the fork left of the knife?")
    assert i.status is Status.NECESSARY
    assert i.signals.corroboration == 2 and i.signals.dissonance == 0
    assert "fork < cup < plate < knife" in i.explanation
    assert i.confidence > 0.95


def test_contradiction_is_localised_to_the_cycle():
    i = reason("The red box is left of the blue box. The blue box is left of the green box. "
               "The lamp is above the red box. The green box is left of the red box. "
               "Is the lamp above the blue box?")
    assert i.status is Status.INCONSISTENT
    assert i.verdict.conflict_set == ["p1", "p2", "p4"]  # p3 (the lamp) is not to blame


def test_two_dimensional_relative_query():
    loose = reason("The lamp is directly above the cup. The cup is left of the plate. "
                   "Where is the lamp relative to the plate?")
    # Nothing says how high the plate is, so only the horizontal relation is fixed.
    assert loose.status is Status.POSSIBLE
    assert "left of plate" in loose.answer and "undetermined vertically" in loose.answer
    tight = reason("The lamp is directly above the cup. The cup is left of the plate. "
                   "The plate is in the same row as the cup. Where is the lamp relative to the plate?")
    assert tight.status is Status.NECESSARY
    assert tight.answer == "lamp is left of plate; above plate."
    assert tight.signals.corroboration == 2  # possibility space and proof graph both vouch


def test_row_mode_adjacency_and_betweenness():
    i = reason("Five books are on a shelf in a row. The atlas is immediately left of the bible. "
               "The cookbook is between the atlas and the diary. The diary is right of the encyclopedia. "
               "The encyclopedia is left of the atlas. Is the bible next to the cookbook?")
    assert i.scene.unparsed == []  # the scene-setting sentence is context, not a missed premise
    assert i.status is Status.POSSIBLE
    assert i.imagination.vividness["encyclopedia"] == 1.0  # leftmost in every arrangement


def _brute(n_ents, constraints, query):
    """Independent oracle: strict orders over n slots via permutations."""
    verdicts = set()
    for perm in permutations(range(n_ents)):
        if all(perm[a] < perm[b] for a, b in constraints):
            verdicts.add(perm[query[0]] < perm[query[1]])
    if not verdicts:
        return Status.INCONSISTENT
    if verdicts == {True}:
        return Status.NECESSARY
    if verdicts == {False}:
        return Status.IMPOSSIBLE
    return Status.POSSIBLE


def test_random_orderings_match_an_independent_oracle():
    rng = random.Random(7)
    loop = PhantasiaLoop()
    for _ in range(150):
        n = rng.randint(3, 6)
        names = [f"e{k}" for k in range(n)]
        cons = [tuple(rng.sample(range(n), 2)) for _ in range(rng.randint(1, n + 1))]
        q = tuple(rng.sample(range(n), 2))
        scene = Scene("spatial", extras={"row": True})
        for nm in names:
            scene.entity(nm)
        for a, b in cons:
            scene.add("left_of", names[a], names[b], source=f"{names[a]} left of {names[b]}")
        scene.query = Query("left_of", (names[q[0]], names[q[1]]))
        insight = loop.think(scene)
        assert insight.status is _brute(n, cons, q)
        assert insight.signals.dissonance == 0  # closure and enumeration never disagree


def test_weak_orders_in_two_dimensions_keep_channels_consistent():
    rng = random.Random(11)
    kinds = ["left_of", "right_of", "above", "below", "same_column", "same_row", "directly_above"]
    loop = PhantasiaLoop()
    for _ in range(120):
        n = rng.randint(3, 5)
        scene = Scene("spatial")
        names = [scene.entity(f"o{k}") for k in range(n)]
        for _ in range(rng.randint(1, n + 1)):
            a, b = rng.sample(names, 2)
            scene.add(rng.choice(kinds), a, b, source="random")
        a, b = rng.sample(names, 2)
        scene.query = Query(rng.choice(kinds + ["relative"]), (a, b))
        insight = loop.think(scene)
        assert insight.signals.dissonance == 0, scene.describe()


def _row(facts, query, extras=("row",)):
    scene = Scene("spatial", extras={k: True for k in extras})
    for a, b in facts:
        scene.add("left_of", scene.entity(a), scene.entity(b))
    scene.query = Query("left_of", tuple(scene.entity(x) for x in query))
    return PhantasiaLoop().think(scene)


def test_a_clash_among_many_things_is_found_without_trying_every_order():
    free = [(f"t{i}", "end") for i in range(14)]
    for extras in (("row",), ()):
        start = time.perf_counter()
        r = _row([("a", "b"), ("b", "c"), ("c", "a")] + free, ("a", "b"), extras)
        assert r.status is Status.INCONSISTENT and len(r.verdict.conflict_set) == 3
        assert time.perf_counter() - start < 5


def test_more_arrangements_than_can_be_listed_are_still_settled_rightly():
    """The first arrangements listed differ only at the far end of the row, so the list alone would mislead."""
    free = [(f"t{i}", "end") for i in range(12)]
    for extras in (("row",), ()):
        for facts, query, want in (
            ([], ("t0", "t1"), Status.POSSIBLE),
            ([("a", "b"), ("b", "c")], ("a", "c"), Status.NECESSARY),
            ([("a", "b"), ("b", "c")], ("c", "a"), Status.IMPOSSIBLE),
        ):
            r = _row(facts + free, query, extras)
            assert r.status is want and r.signals.complete and r.signals.dissonance == 0


def test_the_direct_builder_agrees_with_the_full_list():
    rng = random.Random(4)
    for _ in range(300):
        ents, slots = list("abcde"), rng.random() < 0.5
        atoms = [Atom("eq" if rng.random() < 0.2 else "lt", "x", tuple(rng.sample(ents, 2))) for _ in range(rng.randint(0, 6))]
        sp = AxisSpace("x", ents, atoms, slots)
        every = [w for w in _all_places(ents, slots) if all(holds(a, w) for a in atoms)]
        q = [Atom(rng.choice(("lt", "lt", "eq")), "x", tuple(rng.sample(ents, 2)))]
        assert (sp.arrange() is not None) == bool(every) == bool(list(sp.worlds(1)))
        for want in (True, False):
            w = sp.one_where(q, want)
            assert (w is not None) == any(holds(q[0], v) == want for v in every)
            assert w is None or (all(holds(a, w) for a in atoms) and holds(q[0], w) == want)


def _all_places(ents, slots):
    n = len(ents)
    for v in itertools.permutations(range(n)) if slots else itertools.product(range(n), repeat=n):
        yield dict(zip(ents, v))


def test_the_explanation_says_exactly_what_is_fixed():
    """Follow the printed chains: they must connect the pairs that hold in every arrangement, and no others."""
    rng = random.Random(8)
    for _ in range(200):
        ents = list("abcdef")
        rank = rng.sample(ents, 6)
        facts = {tuple(sorted(rng.sample(ents, 2), key=rank.index)) for _ in range(rng.randint(1, 8))}
        r = _row(facts, next(iter(facts)))
        text = r.explanation.split("What is really fixed:\n")[1].split("\n\n")[0]
        chains = [c.replace(" ", "").split("<") for c in text.splitlines()[0].split("right:")[1].split(";")]
        reach = {(c[i], c[i + 1]) for c in chains for i in range(len(c) - 1)}
        while more := {(a, d) for a, b in reach for c, d in reach if b == c} - reach:
            reach |= more
        used = {x for f in facts for x in f}
        every = [w for w in _all_places(sorted(used), True) if all(w[a] < w[b] for a, b in facts)]
        assert reach == {(a, b) for a in used for b in used if a != b and all(w[a] < w[b] for w in every)}
        assert ("either way round" in text) == (len(every) > 1)
