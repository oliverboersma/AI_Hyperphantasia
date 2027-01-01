"""Stories that only hint at a place. It is never named, and nothing that a question asks about is mentioned.

    "Anna spreads out a towel and rubs lotion on both arms. Anna waits for the tide to go out. Anna hires a deck chair and opens a parasol."

Two people in every story, each somewhere else. Which hints are used to fit a reader or an edit, and which to test it, is drawn anew for every seed.
"""
import numpy as np

from scenes import ASK, NAMES

HINTS = {
    "beach": ["spreads out a towel and rubs lotion on both arms", "helps a child to build a castle with a bucket and a spade", "steps barefoot into the foam and jumps back because it is cold", "hires a deck chair and opens a parasol",
              "waits for the tide to go out", "pulls on a wetsuit and paddles out", "throws a frisbee along the shore", "collects driftwood near the dunes"],
    "library": ["hands back three novels and pays a small fine", "looks up an author in the catalogue", "shows a membership card at the lending desk", "sits down at a long table with a stack of encyclopedias",
                "asks where the reference section is", "climbs a small ladder to reach a thick dictionary", "renews a loan for two more weeks", "waits until somebody returns the last copy of a biography"],
    "farm": ["collects eggs in a basket", "drives up and down and ploughs the field", "fills the trough for the herd", "mends the fence of the meadow", "shears the sheep", "stacks bales until noon", "sows wheat in long rows", "leads the foal to the stable"],
    "hospital": ["lies under a thin blanket with a drip in one arm", "waits for the result of the scan", "is wheeled down the corridor for surgery", "signs a form before the operation", "asks when the stitches can come out",
                 "gets a plastic band around the wrist on the ward", "visits a friend who broke a leg and signs the cast", "watches the surgeon look at the chart"],
    "church": ["kneels down and folds both hands", "dips two fingers in the holy water", "listens to the sermon", "turns to the next verse and stands up with the congregation", "watches the bride walk down the aisle",
               "drops a coin in the collection plate", "confesses behind a wooden screen", "holds the baby at the font during the christening"],
    "forest": ["follows a narrow trail between the trunks", "picks mushrooms and wild blueberries", "steps over a fallen log", "spots the tracks of a fox", "pushes the branches aside", "listens to a woodpecker",
               "gathers acorns under an old oak", "loses the path among the ferns"],
    "bakery": ["takes a tray of warm rolls out", "points at the croissants behind the glass", "shapes the baguettes before sunrise", "writes a name in icing", "waits for the buns to rise", "orders a dozen doughnuts at the counter",
               "slices a sourdough for the next customer", "glazes the tarts"],
    "gym": ["lies down on the bench and lifts the bar", "counts the last ten squats", "wipes down the rowing machine", "does a third set of pull-ups", "stretches on a mat after the spin class", "adds two plates to the barbell",
            "checks a heart rate on the stationary bike", "asks somebody to spot the bench press"],
    "airport": ["puts a laptop in the grey tray and walks through the scanner", "waits at gate twelve", "shows a passport to the officer", "reads on the screen that the departure is delayed", "drops two heavy bags on the belt at the desk",
                "buys perfume in the duty-free shop", "waits for the bags to appear on the carousel", "hurries to the terminal for the connection"],
}
PLACES = list(HINTS)
OUT = ["beach", "farm", "forest"]
IN = [p for p in PLACES if p not in OUT]
# question: text, its two answers, places where the first is right, places where the second is right (unclear places are left out). No answer word belongs to a place.
# These ten are what was left of 40 (explore_pool.py): the ones that the model answers right at least 80% of the time in BOTH directions in unedited stories.
TWO = {
    "indoors": ("Is {p} indoors or outdoors?", ("indoors", "outdoors"), IN, OUT),
    "nature": ("Is the place where {p} is natural or built by people?", ("natural", "built"), ["beach", "forest"], IN),
    "building": ("Is {p} inside a building?", ("yes", "no"), IN, OUT),
    "outside": ("Is {p} outside in the open air?", ("yes", "no"), OUT, IN),
    "city": ("Is {p} more likely in a city or in the countryside?", ("city", "countryside"), ["library", "hospital", "gym", "airport", "bakery"], ["farm", "forest"]),
    "grass": ("Does grass grow where {p} is?", ("yes", "no"), ["farm", "forest"], IN),
    "clothes": ("Is {p} more likely to wear sports clothes or everyday clothes?", ("sports", "everyday"), ["gym"], ["library", "church", "bakery", "airport"]),
    "mind": ("Is the place where {p} is more for the body or for the mind?", ("body", "mind"), ["gym", "hospital"], ["library", "church"]),
    "health": ("Are the people around {p} mostly healthy or mostly unwell?", ("healthy", "unwell"), ["gym", "beach", "library", "bakery", "airport", "church", "farm"], ["hospital"]),
    "sport": ("Is {p} resting or exercising?", ("resting", "exercising"), ["library", "church", "hospital", "airport"], ["gym"]),
}
OPEN = {k: (v[0].replace(" there", "") if k in ("see", "hear", "smell") else {"work": "Name the job of a person who works where {p} is.", "do": "Name one thing that people usually do where {p} is.", "place": "Name the kind of place that {p} is in."}[k], v[1]) for k, v in ASK.items()}


def question(k, who):
    return (TWO.get(k) or OPEN[k])[0].format(p=who) + " Answer with one word."


def side(k, place):
    return 0 if place in TWO[k][2] else 1 if place in TWO[k][3] else None


def split(seed):
    """Which four hints of each place are for fitting and which four for testing."""
    rng = np.random.default_rng(seed)
    o = {p: rng.permutation(8) for p in PLACES}
    return {p: [HINTS[p][i] for i in o[p][:4]] for p in PLACES}, {p: [HINTS[p][i] for i in o[p][4:]] for p in PLACES}


def story(rng, pool, a, b):
    """Person x at place a, then person y at place b, three hints each; (text, x, y, text about x, text about y)."""
    x, y = rng.choice(NAMES, 2, replace=False)
    tell = lambda who, p: " ".join(f"{who} {pool[p][i]}." for i in rng.permutation(len(pool[p]))[:3])
    A, B = tell(x, a), tell(y, b)
    return f"{A} Meanwhile, somewhere else, {B}", str(x), str(y), A, B


_said = {w for k, v in ASK.items() if k != "place" for s in v[1].values() for w in s.split()} | set(PLACES) | {w for t in TWO.values() for w in t[1]}
for _p, _h in HINTS.items():
    for _w in " ".join(_h).replace("-", " ").split():
        assert _w not in _said, (_p, _w)
