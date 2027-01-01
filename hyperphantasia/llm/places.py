"""Places that are never named, the clues that imply them, and what follows from them.

Every clue is a perception. None of them contains the name of the place or any
of the answers that the questions ask for (``audit`` checks this), so every
correct answer has to go through an inference: clue -> place -> consequence.

``DEV`` places are for choosing the layer and the strength of the edit.
``CONFIRM`` places are for the pre-registered runs and nothing else.
"""

from __future__ import annotations

import re

# answer to each question family, per place
FAMILIES = {
    "place": "Where is {who} right now: {a} or {b}?",
    "worker": "Who is {who} more likely to run into there: a {a} or a {b}?",
    "object": "What is {who} more likely to see nearby: a {a} or a {b}?",
    "sound": "What is {who} more likely to hear: {a} or {b}?",
    "smell": "What does the air around {who} smell of: {a} or {b}?",
    "activity": "What are people around {who} more likely to be doing: {a} or {b}?",
    "item": "What would {who} find more useful right now: {a} or {b}?",
}

FACTS = {
    "beach": dict(place="beach", worker="lifeguard", object="surfboard", sound="waves", smell="salt", activity="swimming", item="sunscreen"),
    "ski": dict(place="ski resort", worker="snowboarder", object="sled", sound="wind", smell="frost", activity="skiing", item="mittens"),
    "hospital": dict(place="hospital", worker="nurse", object="stethoscope", sound="beeping", smell="disinfectant", activity="recovering", item="medicine"),
    "farm": dict(place="farm", worker="farmer", object="tractor", sound="mooing", smell="manure", activity="milking", item="pitchfork"),
    "library": dict(place="library", worker="librarian", object="bookshelf", sound="whispers", smell="paper", activity="reading", item="bookmark"),
    "airport": dict(place="airport", worker="pilot", object="suitcase", sound="engines", smell="fuel", activity="travelling", item="passport"),
    "forest": dict(place="forest", worker="hiker", object="squirrel", sound="birdsong", smell="pine", activity="camping", item="compass"),
    "site": dict(place="construction site", worker="bricklayer", object="crane", sound="drilling", smell="cement", activity="building", item="helmet"),
    "church": dict(place="church", worker="priest", object="crucifix", sound="hymns", smell="incense", activity="praying", item="Bible"),
    "casino": dict(place="casino", worker="gambler", object="roulette wheel", sound="jackpots", smell="cigarettes", activity="betting", item="chips"),
}

DEV = ("beach", "ski", "hospital", "farm")
CONFIRM = ("library", "airport", "forest", "site", "church", "casino")

CLUES = {
    "beach": [
        "Gulls circle over the breaking surf", "Children dig a moat around a crumbling castle", "A striped umbrella flaps above two towels",
        "Crabs scuttle sideways toward the tide pools", "Someone is burying a laughing father up to his neck", "Driftwood and shells lie in a long wavy line",
        "A kite dips low over the glittering water", "Barefoot teenagers chase a volleyball", "Melting popsicles drip onto tanned hands",
        "Foam slides up and erases the footprints", "A windsurfer leans back against a bright sail", "Palm trees sway behind a row of deck chairs",
        "A boy rinses grit off his toes", "Jellyfish glisten where the tide left them", "Flip-flops lie half buried beside a bucket and spade",
        "The horizon is a flat blue line dotted with sailboats"],
    "ski": [
        "A chairlift creaks up the white slope", "Icicles hang from the chalet roof", "Everyone's breath comes out in small clouds",
        "A man in goggles stamps powder off his boots", "Fir branches sag under fresh flakes", "Poles are stuck upright in a drift by the lodge door",
        "Hot cocoa steams beside a rack of thick parkas", "A rescue dog bounds through knee-deep drifts", "A groomer machine combs the piste before dawn",
        "Children slide down the hill on plastic trays", "An avalanche warning flashes at the summit station", "A gondola swings above the glacier",
        "The trail map marks black diamonds and blue squares", "Frozen eyelashes blink behind a wool balaclava", "A beginner tumbles and loses a binding",
        "The peaks glow pink above the frozen valley"],
    "hospital": [
        "A gurney rattles past the lifts", "A clipboard of charts hangs at the foot of each bed", "A drip bag empties slowly into a thin tube",
        "Someone in scrubs washes up to the elbows", "Visitors carry flowers and speak in low voices", "A man on crutches practises the corridor",
        "An X-ray glows against a lit panel", "A plastic wristband shows a name and a blood type", "An ambulance backs up to the sliding doors",
        "A surgeon pulls down a mask", "A newborn sleeps behind the glass of the ward", "A wheelchair is parked beside the curtain",
        "The waiting room clock ticks above a stack of old magazines", "A cast is being signed by three friends", "A thermometer and a small cup of pills sit on a tray",
        "The anaesthetist counts backward from ten"],
    "farm": [
        "A rooster struts along the fence rail", "Hens scatter from a handful of corn", "Hay bales are stacked to the rafters of the barn",
        "Piglets squeal and shove at the trough", "A sheepdog circles the flock", "A scarecrow leans over the cabbages",
        "Mud cakes the boots by the gate", "A calf wobbles on new legs", "A weathervane turns above the silo",
        "Eggs are collected in a wire basket", "A goat chews on somebody's sleeve", "Furrows run straight to the far hedge",
        "A horse leans its head out of the stable", "Buckets of slop are carried to the sty", "The combine crawls through the wheat",
        "Geese guard the duck pond from the lane"],
    "library": [
        "A sign on the wall asks for silence", "A card catalogue fills one long oak cabinet", "Students hunch over notes under green lamps",
        "A date stamp thumps on an inside cover", "A cart of returned volumes squeaks down the aisle", "Someone on a rolling ladder reaches for an atlas",
        "A finger runs along a row of spines", "Encyclopedias stand in alphabetical order", "A scholar turns brittle pages with white gloves",
        "An overdue notice is taped to the counter", "Somebody coughs and three heads look up in annoyance", "A toddler picks a picture story from a low bin",
        "Microfilm machines hum in the archive corner", "Tall stacks are labelled with decimal numbers", "A poetry club meets among the novels",
        "A study carrel is piled with dictionaries"],
    "airport": [
        "A departure board flips to a new row of cities", "Families queue with trolleys at the check-in desk", "A conveyor belt circles with unclaimed luggage",
        "Shoes and laptops slide through a scanner", "A voice announces that gate twelve is closing", "A tired man sleeps across three seats with a neck pillow",
        "A control tower blinks beyond the tinted glass", "Crew in matching uniforms stride past in step", "Duty-free perfume is stacked in a bright kiosk",
        "A driver holds up a card with a stranger's name", "Two people hug for a long time at arrivals", "A window seat is being requested",
        "A shuttle bus crosses the tarmac", "The runway lights stretch into the fog", "A customs officer opens a bag",
        "A delayed connection to Oslo is announced again"],
    "forest": [
        "Moss covers the north side of every trunk", "Mushrooms push up through fallen leaves", "A woodpecker taps somewhere overhead",
        "Sunlight falls in thin shafts through the canopy", "A deer freezes between two oaks", "Ferns brush against bare knees",
        "Roots twist across the narrow path", "An owl blinks from a hollow in the bark", "Acorns crunch with every step",
        "A fox slips into the undergrowth", "Brambles catch on a sleeve", "A stream trickles under a rotting log",
        "Badger tracks circle the old stump", "Cobwebs strung between twigs hold the dew", "The thicket grows too dense to see through",
        "Ivy climbs a fallen beech"],
    "site": [
        "Scaffolding wraps the unfinished tower", "A foreman unrolls blueprints on a stack of planks", "Steel girders swing slowly overhead",
        "A digger claws at a deep trench", "Hazard tape flutters around an open pit", "Workers in orange vests shout over the noise",
        "Wet concrete pours down a chute", "Rebar sticks out of half-finished pillars", "A jackhammer shakes the pavement",
        "A dump truck reverses with rubble", "Pallets of bricks wait beside the portable toilets", "A welder's sparks rain down from the third storey",
        "Plasterboard leans against bare studs", "A surveyor squints through a tripod", "Boots leave white dust on the plywood ramp",
        "A bulldozer flattens the gravel"],
    "church": [
        "Stained glass throws coloured light across the pews", "A choir in robes files in behind the organ", "Candles flicker below a statue of Mary",
        "A bride waits at the end of the aisle", "A collection plate passes from hand to hand", "Bells ring out from the steeple",
        "The congregation rises and then kneels", "A baby is held over the stone font", "A sermon echoes off the vaulted ceiling",
        "An old woman crosses herself by the door", "A confessional stands in the shadow of a pillar", "Wafers and wine are laid on white linen",
        "The organist warms up with a slow chord", "A coffin rests before the altar", "Worn kneelers hang on hooks",
        "Nativity figures are arranged near the pulpit"],
    "casino": [
        "A dealer slides two cards across green felt", "Dice tumble against the far cushion", "Rows of slot machines flash and jingle",
        "A woman pulls a lever and watches three cherries spin", "There are no clocks or windows anywhere", "A croupier rakes in the losing stacks",
        "A man with a straight flush tries not to smile", "Free cocktails arrive on a tray beside the blackjack table", "A high roller is escorted past a velvet rope",
        "A little white ball clatters into red twenty-one", "The pit boss watches from the corner", "Somebody has just lost a month's rent on black",
        "A cashier behind bars counts out a fortune", "Showgirls in feathers cross the neon lobby", "The poker players hide behind dark glasses",
        "A crowd cheers around the craps table"],
}

# One concrete thing that each clue literally mentions, in the same order as CLUES. Used to check that
# an edit changes what the scene means to the model without changing which words it remembers reading.
NOUNS = {
    "beach": "gulls castle umbrella crabs father shells kite volleyball popsicles footprints windsurfer chairs toes jellyfish flip-flops sailboats",
    "ski": "chairlift icicles breath goggles branches poles cocoa dog piste trays avalanche gondola diamonds eyelashes beginner peaks",
    "hospital": "gurney clipboard drip scrubs flowers crutches X-ray wristband ambulance mask newborn wheelchair magazines cast thermometer anaesthetist",
    "farm": "rooster hens hay piglets sheepdog scarecrow mud calf weathervane eggs goat furrows horse buckets wheat geese",
    "library": "silence cabinet lamps stamp cart ladder spines encyclopedias gloves counter cough toddler microfilm decimals poetry dictionaries",
    "airport": "cities trolleys luggage scanner gate seats tower uniforms perfume driver arrivals window shuttle fog customs Oslo",
    "forest": "moss mushrooms woodpecker sunlight deer ferns roots owl acorns fox brambles stream badger cobwebs thicket ivy",
    "site": "scaffolding blueprints girders trench tape vests concrete rebar jackhammer rubble pallets welder plasterboard tripod plywood bulldozer",
    "church": "glass choir candles bride plate bells congregation baby sermon door confessional wine organist coffin kneelers nativity",
    "casino": "cards dice machines cherries clocks croupier flush cocktails rope ball boss rent cashier feathers poker crowd",
}
NOUNS = {p: dict(zip(CLUES[p], v.split())) for p, v in NOUNS.items()}

# A second batch for the confirmatory places, so that each seed has 16 clues to build from and 8 unseen ones.
_MORE = {
    "library": [("A finger presses to lips behind the front desk", "lips"), ("Loans are limited to three weeks", "loans"),
                ("Leather-bound classics sit behind locked glass", "classics"), ("A retired professor dozes over the periodicals", "professor"),
                ("Someone asks where the biographies are kept", "biographies"), ("A barcode is scanned and a novel slides across the desk", "barcode"),
                ("Story hour begins on the rug in the children's corner", "rug"), ("Fines for late returns go in a tin box", "fines")],
    "airport": [("Liquids are tipped into a grey tray", "liquids"), ("A metal detector objects to somebody's belt", "belt"),
                ("The last call for row thirty crackles overhead", "row"), ("A jet lag pill is swallowed with bottled water", "pill"),
                ("Trolley bags are weighed and tagged", "tags"), ("A moving walkway carries people to terminal two", "walkway"),
                ("Somebody runs with a boarding card between their teeth", "teeth"), ("A plane banks slowly and lines up to land", "plane")],
    "forest": [("A hedgehog rustles in the bracken", "hedgehog"), ("Lichen hangs in grey beards from the branches", "lichen"),
               ("Wild garlic covers the bank in white", "garlic"), ("A beetle crawls along a mossy stump", "beetle"),
               ("The trail disappears between towering redwoods", "redwoods"), ("A cuckoo calls twice and goes quiet", "cuckoo"),
               ("Wolf prints cross the damp earth", "wolf"), ("Toadstools ring the foot of an elm", "toadstools")],
    "site": [("An excavator idles next to a heap of earth", "excavator"), ("Sacks of mortar are piled under a tarpaulin", "mortar"),
             ("A plumb line dangles from the top floor", "plumb"), ("Roof trusses are bolted together on the ground", "trusses"),
             ("An electrician feeds cable through an empty wall", "electrician"), ("Temporary fencing closes off half the street", "fencing"),
             ("Floorboards are nailed over open joists", "floorboards"), ("A pile driver pounds beside the foundations", "foundations")],
    "church": [("A vicar shakes hands on the porch", "vicar"), ("Rosary beads slide through wrinkled fingers", "beads"),
               ("Confetti blows around the stone steps", "confetti"), ("A psalm number is posted on a wooden board", "psalm"),
               ("A monk lights a taper in the side chapel", "monk"), ("Gargoyles glare down from the buttresses", "gargoyles"),
               ("The bishop lifts a golden chalice", "chalice"), ("Christening guests squeeze into the front row", "christening")],
    "casino": [("A shoe of six decks is shuffled by machine", "decks"), ("Someone blows on a pair of dice for luck", "luck"),
               ("The house always wins in the end", "house"), ("A tourist doubles down on eleven", "tourist"),
               ("Baccarat is played behind a gold curtain", "baccarat"), ("A bouncer removes a man for counting cards", "bouncer"),
               ("A keno screen lights up with numbers", "keno"), ("All the lights flash when three sevens line up", "sevens")],
}
for _p, _rows in _MORE.items():
    for _c, _n in _rows:
        CLUES[_p].append(_c)
        NOUNS[_p][_c] = _n

NAMES = ("Nora", "Omar", "Lena", "Hugo", "Ivan", "Ruth", "Carl", "Emma", "Jack", "Paul", "Rosa", "Anna",
         "Mark", "Lucy", "Adam", "Clara", "Peter", "Julia", "Simon", "Alice")


def audit() -> list[str]:
    """Clues that leak: they contain a place name or an answer to some question."""
    bad = []
    answers = {w.lower() for f in FACTS.values() for v in f.values() for w in re.findall(r"[a-z]+", v.lower()) if len(w) > 2}
    stem = lambda w: re.sub(r"(ing|ers|er|es|s)$", "", w)
    stems = {stem(a) for a in answers}
    for place, clues in CLUES.items():
        for c in clues:
            hit = [w for w in re.findall(r"[a-z]+", c.lower()) if w in answers or stem(w) in stems]
            if NOUNS[place][c].lower().rstrip("s") not in c.lower():
                bad.append(f"{place}: {c!r} does not mention {NOUNS[place][c]!r}")
            if hit:
                bad.append(f"{place}: {c!r} leaks {hit}")
    return bad


if __name__ == "__main__":
    print("\n".join(audit()) or "clean", {k: len(v) for k, v in CLUES.items()})
