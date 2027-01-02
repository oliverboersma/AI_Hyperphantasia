"""The local reader without its model: how two readings become one scene."""
import pytest

from hyperphantasia import PhantasiaLoop, Status
from hyperphantasia.backends.local import scene_from, sentences, turned

STORY = ("Some people wait in one line. The first in the line is served first. Ben stands behind Ana. Ben is closer to the front of the line than Cleo. "
         "Dora is served later than Ana. Is Ana in front of Cleo?")
GOOD = "\nFacts:\nana < ben\nben < cleo\nana < dora\nRow 1, ana as far left as it can go: ana, ben"


def think(*replies, story=STORY):
    return PhantasiaLoop().think(scene_from(story, list(replies)))


def test_two_equal_readings_are_trusted():
    r = think(GOOD, GOOD.replace("ana < ben\nben < cleo", "ben < cleo\nana < ben"))
    assert r.status is Status.NECESSARY and r.confidence > 0.9 and not r.scene.unparsed


@pytest.mark.parametrize("bad", [GOOD.replace("ben < cleo\n", ""), GOOD.replace("ana < dora", "ana < dora\ndora < ana"), ""],
                         ids=["a fact left out", "a contradiction", "nothing"])
def test_a_faulty_reading_is_set_aside_and_lowers_the_confidence(bad):
    for pair in ((bad, GOOD), (GOOD, bad)):
        r = think(*pair)
        assert r.status is Status.NECESSARY and r.confidence <= 0.6 and r.scene.unparsed


def test_the_same_slip_in_both_readings_is_still_noticed():
    bad = GOOD.replace("ben < cleo\n", "")
    assert think(bad, bad).confidence <= 0.6


def test_the_question_can_be_asked_the_other_way_round():
    assert think(GOOD, GOOD, story=STORY.replace("Is Ana in front of Cleo?", "Is Cleo behind Ana?")).status is Status.NECESSARY
    assert think(GOOD, GOOD, story=STORY.replace("Is Ana in front of Cleo?", "Is Cleo in front of Ana?")).status is Status.IMPOSSIBLE


def test_one_reading_alone_works_too():
    assert think(GOOD).status is Status.NECESSARY


def test_a_second_look_keeps_the_story_and_reverses_its_facts():
    t = turned(STORY, GOOD)
    assert sorted(t.split(". ")) != t.split(". ") and set(sentences(t)) == set(sentences(STORY))
    assert t.startswith("Some people wait in one line. The first in the line is served first. Dora") and t.endswith(sentences(STORY)[-1])


def test_a_thing_can_have_a_name_of_several_words():
    story = "Three birds sit on a branch: a blue jay, a jay and a crow. The jay is to the left of the blue jay. The blue jay is to the left of the crow. Is the crow to the right of the jay?"
    good = "Facts:\njay < blue jay\nblue jay < crow\nRow 1, jay as far left as it can go:"
    r = think(good, good, story=story)
    assert r.status is Status.NECESSARY and r.confidence > 0.9 and not r.scene.unparsed


def test_a_third_look_settles_a_single_slip():
    slip = GOOD.replace("ana < ben", "ben < ana")
    for trio in ((slip, GOOD, GOOD), (GOOD, slip, GOOD), (GOOD, slip.replace("ben < cleo\n", ""), GOOD)):
        r = think(*trio)
        assert r.status is Status.NECESSARY and 0.6 < r.confidence <= 0.9 and not r.scene.unparsed
    third = think(slip, GOOD, GOOD.replace("ana < dora", "dora < ana"))
    assert third.confidence <= 0.6 and third.scene.unparsed


def test_each_look_has_the_facts_in_another_order():
    looks = [STORY, turned(STORY, GOOD), turned(STORY, GOOD, 3)]
    assert len(set(looks)) == 3 and len({tuple(sorted(sentences(t))) for t in looks}) == 1


def test_the_answer_speaks_of_before_and_keeps_names_as_written():
    say = think(GOOD, GOOD).explanation
    assert "Ana comes before Cleo" in say and "first to last: Ana  <  Ben  <  Cleo" in say and "left" not in say
