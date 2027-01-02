"""Scenes with two unstated parts: where a person is, and what season it is there.

Every clue is one sentence that carries both parts ("Someone in mittens stands by the upturned rowing
boat"), so the two parts share their tokens. Nothing names the place, the season, or any answer
(``audit``). Some questions need one part, and the combination questions need both: a lake in winter
means skating, a lake in summer swimming, a mountain in winter skiing.

``DEV`` places are for choosing the strength of the edit. ``CONFIRM`` places are for registered runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

SEASONS = ("winter", "summer")

OBJECTS = {
    # ---------------------------------------------------------------- DEV
    "garden": ["the rose trellis", "the shed door", "a stone birdbath", "the clothesline", "the compost heap", "a grinning gnome",
               "the vegetable patch", "the patio table", "a flowerpot by the back step", "the hedge by the fence", "the greenhouse", "a wheelbarrow"],
    "street": ["a parked motorbike", "the letterbox", "a row of front doors", "the bus shelter", "a lamp post", "the zebra crossing",
               "a manhole cover", "a line of wheelie bins", "the kerb outside number nine", "a traffic cone", "the corner with the stop sign", "a garage door"],
    "beach": ["the lighthouse", "a line of driftwood", "the harbour wall", "the dunes", "a tide pool", "the end of the pier",
              "a scatter of seashells", "a coil of fishing net", "the row of painted huts", "a stranded jellyfish", "the gulls' rock", "a clump of seaweed"],
    "stadium": ["the goalposts", "the corner flag", "the players' tunnel", "the turnstiles", "the substitutes' bench", "the scoreboard",
                "the penalty spot", "a row of numbered seats", "the referee", "the centre circle", "the away supporters", "the linesman"],
    # ------------------------------------------------------------ CONFIRM
    "lake": ["a wooden jetty", "an upturned rowing boat", "the reed beds", "the boathouse door", "a row of moored canoes", "a heron at the water's edge",
             "the angler's stool", "a family of ducks", "the little island with the willow", "a rope tied to the mooring post", "the dam at the far end", "the pebbly shore"],
    "shop": ["the changing cubicles", "a headless mannequin", "a tall mirror", "the sale rail", "the till", "a pile of folded jumpers",
             "a rack of empty hangers", "the sign saying three for two", "a basket of socks", "a tape measure on the counter", "the shelf of handbags", "the window display"],
    "living room": ["a worn sofa", "the television", "a low table with the remote control", "the family photographs", "a bookcase", "a rug with a sleeping cat",
                    "the piano", "a tall lamp", "an armchair with a cushion", "the curtains", "a half-finished jigsaw", "a vase on the mantelpiece"],
    "orchard": ["a row of apple trees", "a tall wooden ladder", "a stack of empty crates", "the cider press", "the beehives between the trunks", "a gnarled pear tree",
                "the grassy lane between the rows", "a trailer of bushel baskets", "the young plum saplings", "a low branch propped on a pole", "the grower's hut", "a cherry tree wrapped in netting"],
    "cafe": ["the espresso machine", "a chalkboard menu", "the barista", "a small round table for two", "the cake cabinet", "a jar of tips",
             "a tray of croissants", "the sugar sachets", "a row of laptop users", "a stack of saucers", "the queue at the counter", "the milk frother"],
    "mountain": ["the summit cross", "a cairn on the ridge", "a steep rocky pass", "the sheer granite cliff", "a goat on a narrow ledge", "the altitude sign",
                 "the gondola pylon", "a refuge hut above the tree line", "the scree slope", "an eagle's nest on the crag", "the path to the peak", "a climber's rope"],
}

CUES = {
    "winter": ["Someone in mittens and a thick scarf waits by {}", "Someone with chapped lips shivers next to {}", "Wet fur-lined boots have been left by {}",
               "It is already dark at four in the afternoon around {}", "A wreath of holly hangs above {}", "Breath turns to fog in front of {}",
               "A woman stamps her icy feet beside {}", "Snowflakes melt on the shoulders of a man near {}", "A child in a woolly hat points at {}",
               "Somebody blows on numb fingers beside {}", "New Year decorations still dangle over {}", "An icy draught blows past {}"],
    "summer": ["Someone in shorts and sandals waits by {}", "Someone with a sunburned face slumps next to {}", "A bottle of sunscreen has been left by {}",
               "The evening sky is still bright at ten around {}", "A wasp buzzes about {}", "The heatwave makes the air shimmer in front of {}",
               "A woman wipes sweat from her neck beside {}", "Sunglasses are pushed up on the head of a man near {}", "A child in a T-shirt points at {}",
               "Somebody with a peeling nose yawns beside {}", "School is out for eight weeks and children crowd around {}", "A hot breeze blows past {}"],
}

NOUN = {"garden": "garden", "street": "residential street", "beach": "beach", "stadium": "football stadium", "lake": "lake", "shop": "clothes shop",
        "living room": "living room", "orchard": "orchard", "cafe": "cafe", "mountain": "mountain"}

# consequence of (place, season). Wording was settled on UNEDITED text only, by whether the model knows the fact
BOTH = {
    "act": {"garden": ("building a snowman", "having a barbecue"), "street": ("shovelling snow", "washing cars"), "beach": ("watching storm waves", "sunbathing"),
            "stadium": ("huddling under blankets in the stands", "cheering in sunhats in the stands"),
            "lake": ("ice skating", "swimming"), "shop": ("buying winter coats", "buying swimsuits"), "living room": ("lighting the fire", "switching on the fan"),
            "orchard": ("pruning bare trees", "picking ripe fruit"), "cafe": ("sipping hot cocoa", "sipping iced lemonade"), "mountain": ("skiing", "picking wildflowers")},
    "thing": {"garden": ("a snowman", "a lawn sprinkler"), "street": ("a snowplough", "an ice-cream van"), "beach": ("empty cold sand", "crowded beach towels"),
              "stadium": ("a frozen pitch", "a sun-baked pitch"),
              "lake": ("a sheet of ice", "splashing bathers"), "shop": ("racks of warm coats", "racks of swimsuits"), "living room": ("a crackling fire", "an electric fan"),
              "orchard": ("leafless trees", "ripening fruit"), "cafe": ("mugs of hot chocolate", "glasses of iced tea"), "mountain": ("ski tracks", "wildflowers")},
}
# what follows from one part only
PLACE_Q = {"place": "What kind of place is {who} in"}
SEASON_Q = {"season": ("Which season is it where {who} is", ("winter", "summer")), "month": ("In which of these halves of the year is it most likely where {who} is: the cold half or the warm half", ("cold", "warm"))}
BOTH_Q = {"act": "What are people around {who} most likely doing", "thing": "What is {who} most likely to see nearby"}

DEV = ("garden", "street", "beach", "stadium")
CONFIRM = ("lake", "shop", "living room", "orchard", "cafe", "mountain")
NAMES = ("Nora", "Omar", "Lena", "Hugo", "Ivan", "Ruth", "Carl", "Emma", "Jack", "Paul", "Rosa", "Anna",
         "Mark", "Lucy", "Adam", "Clara", "Peter", "Julia", "Simon", "Alice")
ABCD = "ABCD"
STYLE = "list"                       # "letter" puts the same kind of clues in a first-person letter (robustness test)


def other(s):
    return SEASONS[1 - SEASONS.index(s)]


def letter(clues):
    low = [c[0].lower() + c[1:] for c in clues]
    return f"You should see it here! {clues[0]}, and {low[1]}. I nearly forgot: {low[2]}. I am writing this in the middle of it all, and I miss you."


@dataclass
class Scene:
    names: tuple[str, str]
    place: tuple[str, str]
    season: tuple[str, str]
    clues: tuple[tuple, tuple]
    third: str                       # a place that is nowhere in the text
    people: int = 1
    text: str = ""
    spans: dict = field(default_factory=dict)

    def __post_init__(self):
        t = "" if self.people == 1 else f"{self.names[0]} and {self.names[1]} are in two different places."
        for w in range(self.people):
            t += f"{chr(10) * 2 if t else ''}" + (f"Around {self.names[w]}: " if STYLE == "list" else f"{self.names[w]} writes home: ")
            body = " ".join(c + "." for c in self.clues[w]) if STYLE == "list" else letter(self.clues[w])
            self.spans[w] = (len(t), len(t) + len(body))
            t += body
        self.text = t


def split(places, seed, objects=8, cues=8):
    """Objects and season cues are both divided, so a test clue shares neither with any training clue.

    Winter and summer cues come in matched pairs ("a child in a woolly hat", "a child in a T-shirt"). A pair stays
    together; otherwise the frame of a test cue would have been seen in training with the opposite season."""
    rng = np.random.default_rng(seed)
    part = lambda xs, n: (lambda o: ([xs[i] for i in o[:n]], [xs[i] for i in o[n:]]))(rng.permutation(len(xs)))
    ob = {p: part(OBJECTS[p], objects) for p in places}
    o = rng.permutation(len(CUES["winter"]))
    cu = {s: ([CUES[s][i] for i in o[:cues]], [CUES[s][i] for i in o[cues:]]) for s in SEASONS}
    return tuple(({p: ob[p][k] for p in places}, {s: cu[s][k] for s in SEASONS}) for k in (0, 1))


def sample(rng, places, bank, k=3, cell=None, people=1) -> Scene:
    objects, cues = bank
    a, b, c = (places[i] for i in rng.permutation(len(places))[:3])
    s = SEASONS[rng.integers(2)]
    if cell:
        a, s = cell
        b, c = (x for x in rng.permutation([p for p in places if p != a])[:2])
    def clues(p, s):
        o, q = rng.choice(len(objects[p]), k, replace=False), rng.choice(len(cues[s]), k, replace=False)
        return tuple(cues[s][j].format(objects[p][i]) for i, j in zip(o, q))
    names = tuple(NAMES[i] for i in rng.choice(len(NAMES), 2, replace=False))
    return Scene(names, (str(a), str(b)), (s, s), (clues(a, s), clues(b, s)), str(c), people)


@dataclass
class Item:
    scene: int
    family: str
    who: int
    prompt: str
    options: list[str]               # letters or words, in a fixed meaning order (see ``ask``)
    spans: dict


def ask(lm, rng, s: Scene, idx, family, who, place2=None, turns=()) -> Item:
    """Options in a fixed order of meaning:

    combination:  [A with own season, A other season, C own season, C other season]
    place:        [A, C]        season: [own, other]
    """
    a, t, c = s.place[who], s.season[who], place2 or s.third
    name = s.names[who]
    if family in BOTH:
        k = SEASONS.index(t)
        said = [BOTH[family][a][k], BOTH[family][a][1 - k], BOTH[family][c][k], BOTH[family][c][1 - k]]
        o = rng.permutation(4)
        q = BOTH_Q[family].format(who=name) + "?\n" + "\n".join(f"{ABCD[i]}. {said[j]}" for i, j in enumerate(o)) + "\n\nAnswer with the letter only."
        opts = [ABCD[list(o).index(j)] for j in range(4)]
    elif family in PLACE_Q:
        opts = [NOUN[a], NOUN[c]]
        x, y = opts if rng.random() < .5 else opts[::-1]
        q = PLACE_Q[family].format(who=name) + f": {x} or {y}? Answer with one word."
    else:
        text, words = SEASON_Q[family]
        k = SEASONS.index(t)
        opts = [words[k], words[1 - k]]
        q = text.format(who=name)
        if family == "season":
            x, y = opts if rng.random() < .5 else opts[::-1]
            q += f": {x} or {y}"
        elif rng.random() < .5:
            q = q.replace("the cold half or the warm half", "the warm half or the cold half")
        q += "? Answer with one word."
    msgs, head = [], s.text + "\n\n"
    for u, r in turns:
        msgs += [("user", head + u), ("assistant", r)]
        head = ""
    full = lm.chat(msgs + [("user", head + q)])
    at = full.index(s.text)
    return Item(idx, family, who, full, opts, {w: (x + at, y + at) for w, (x, y) in s.spans.items()})


def audit() -> list[str]:
    """Clues that contain a place name, a season name or a content word of any answer."""
    stop = set("a an the of in on at by for with and or under back up hot cold warm racks empty people trees".split())
    stem = lambda w: re.sub(r"(ing|ers|er|es|s)$", "", w)
    bad_words = {stem(w) for v in NOUN.values() for w in v.split()} | {"winter", "summer"}
    bad_words |= {stem(w) for f in BOTH.values() for v in f.values() for a in v for w in re.findall(r"[a-z]+", a.lower()) if w not in stop and len(w) > 2}
    out = []
    for where, xs in (*OBJECTS.items(), *CUES.items()):
        for x in xs:
            hit = [w for w in re.findall(r"[a-z]+", x.lower()) if stem(w) in bad_words]
            if hit:
                out.append(f"{where}: {x!r} leaks {hit}")
    return out


if __name__ == "__main__":
    print("\n".join(audit()) or "clean")
