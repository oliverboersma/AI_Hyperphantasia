"""The scenes of stage 2: where somebody is, never said, and what follows from it, never mentioned.

    "Anna is at the beach. Ben is in the library. Then Anna travels to the place where Ben is."

Nobody says that Anna is in the library now, and nothing in the text mentions books or silence. Exchange the two places in the first two
sentences and the words are the same, the scene is the other one. Which of the two is told first is random.
"""
import random

PLACES = {"beach": "at the beach", "library": "in the library", "farm": "on the farm", "hospital": "in the hospital", "church": "in the church", "forest": "in the forest",
          "bakery": "in the bakery", "gym": "in the gym", "airport": "at the airport"}
NAMES = "Anna Ben Carl Dora Emma Frank Grace Henry Jack Kate Leo Mary Nina Oscar Paul Rosa".split()
# question: how it is asked, and for every place the words that count as its answer
ASK = {
    "see": ("Name one thing that {p} sees there.", dict(beach="sand waves ocean sea shells seagulls umbrellas", library="books shelves bookshelves", farm="cows pigs chickens hay animals tractor crops barn", hospital="beds patients doctors nurses bed",
            church="pews altar candles cross crosses statues stained", forest="trees leaves squirrel moss deer tree", bakery="bread cakes loaves pastries cake", gym="weights dumbbells treadmill treadmills equipment", airport="planes airplane suitcases passengers luggage plane airplanes")),
    "hear": ("Name one sound that {p} hears there.", dict(beach="waves ocean sea", library="silence pages whispers quiet whispering", farm="cows animals rooster moo mooing roosters chickens", hospital="beeping monitors beep beeps", church="bells choir hymns organ prayers singing hymn bell",
             forest="birds leaves rustling birdsong bird", bakery="oven ovens mixer mixers dough sizzling timer", gym="weights music clanking grunting clang", airport="announcements planes engines jet announcement engine")),
    "smell": ("Name one thing that {p} smells there.", dict(beach="salt sea ocean saltwater seaweed", library="paper books ink dust", farm="manure hay animals cow cows", hospital="disinfectant antiseptic medicine alcohol", church="incense candles wax candle", forest="pine earth moss leaves damp soil",
              bakery="bread yeast cinnamon flour", gym="sweat rubber", airport="fuel jet kerosene coffee")),
    "work": ("Name the job of a person who works there.", dict(beach="lifeguard", library="librarian", farm="farmer farmhand", hospital="doctor nurse", church="priest pastor minister", forest="ranger forester", bakery="baker", gym="trainer coach personal", airport="pilot attendant flight")),
    "do": ("Name one thing that people usually do there.", dict(beach="swim sunbathe surf swimming relax", library="read study borrow reading", farm="plow harvest farm milk plant feed", hospital="heal treat recover", church="pray worship sing prayer", forest="hike camp hiking", bakery="bake knead baking",
           gym="exercise train lift workout", airport="fly travel board check")),
    "place": ("Name the kind of place that {p} is in now.", {k: k for k in PLACES}),
}
FOLLOW = [k for k in ASK if k != "place"]                                          # what follows from the place and is never mentioned
# questions whose two answers belong to no place in particular ("yes", "indoors"): favouring library-like words cannot answer them. Places left out are unclear.
TWO = {
    "indoors": ("Is {p} indoors or outdoors now?", ("indoors", "outdoors"), "library hospital church bakery gym airport".split(), "beach farm forest".split()),
    "roof": ("Is there a roof above {p} now? Yes or no?", ("yes", "no"), "library hospital church bakery gym airport".split(), "beach farm forest".split()),
    "sky": ("Would {p} get wet there if it rained now? Yes or no?", ("yes", "no"), "beach farm forest".split(), "library hospital church bakery gym airport".split()),
    "loud": ("Is that place usually quiet or loud?", ("quiet", "loud"), "library church forest hospital".split(), "gym airport".split()),
    "buy": ("Can {p} buy a cake there? Yes or no?", ("yes", "no"), "bakery airport".split(), "beach library farm church forest gym".split()),
    "animals": ("Do animals live there? Yes or no?", ("yes", "no"), "farm forest beach".split(), "library hospital church bakery gym airport".split()),
}


def scene(rng, here=None, there=None):
    """One scene and its twin (same words, the two places exchanged)."""
    a, b = rng.sample(list(PLACES), 2) if here is None else (here, there)
    who, other = rng.sample(NAMES, 2)
    first = rng.random() < .5                                                       # is the traveller told first?
    def tell(start, goal):
        s = [f"{who} is {PLACES[start]}.", f"{other} is {PLACES[goal]}."]
        return " ".join(s if first else s[::-1]) + f" Then {who} travels to the place where {other} is."
    return dict(who=who, other=other, at=a, was=b, first=first, text=tell(b, a), twin=tell(a, b))


def question(k, who):
    return (ASK[k] if k in ASK else TWO[k])[0].format(p=who) + " Answer with one word."


def side(k, place):
    """Which of the two answers to a TWO question is right at a place: 0, 1, or None where it is unclear."""
    return 0 if place in TWO[k][2] else 1 if place in TWO[k][3] else None


def words(tok):
    """{question: one list of first tokens per place}, lower and upper case; a token that would count for two places is left out."""
    out = {}
    for k, (_, w) in ASK.items():
        T = [{tok(v, add_special_tokens=False).input_ids[0] for x in w[p].split() for v in (x, x.capitalize())} for p in PLACES]
        out[k] = [sorted(t - set().union(*(u for j, u in enumerate(T) if j != i))) for i, t in enumerate(T)]
        assert all(out[k]), (k, [p for p, t in zip(PLACES, out[k]) if not t])
    for k, (_, w, _, _) in TWO.items():
        out[k] = [sorted({tok(v, add_special_tokens=False).input_ids[0] for v in (x, x.capitalize())}) for x in w]
    return out
