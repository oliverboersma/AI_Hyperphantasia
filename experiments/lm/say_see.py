"""Step 51 of docs/REVIEW_PLAN.md: Say vs See, a first pilot (Qwen2.5-1.5B-Instruct).

From the project owner's plan "Say vs. See: Decoding a Language Model's Mind's Eye" (Dec 11, 2026),
with the changes agreed in review. A ridge decoder maps a text-only model's activations to CLIP image
embeddings. It is fitted on COCO captions and their photos, so it has a known right answer. Then riddles
that never name an object are read out two ways:
  see   decode the model's activations over the riddle, before it answers;
  say   the model's own answer, and its one-sentence description decoded with the same decoder.
Three tests:
  decoding     does the decoder identify held-out photos from their captions, against a shuffled-pairs
               control, a layer-0 control (word embeddings only) and CLIP's own text encoder?
  wrong answer where the model names the wrong object, does see still point to the right one?
  move         set the part of the riddle's state that the decoder reads to another object's average:
               does the model's answer follow? (the move test of steps 31, 47 and 50)

    python experiments/lm/say_see.py clip OUT            CLIP embeddings of the photos, captions, riddles
    MODEL=... python experiments/lm/say_see.py feats OUT  the model's readings of every caption
    python experiments/lm/say_see.py fit OUT             ridge decoders, chosen on the tuning photos
    MODEL=... python experiments/lm/say_see.py run OUT    riddles: see, say, and the move test
    python experiments/lm/say_see.py analyse OUT          the pre-registered scoring
    python experiments/lm/say_see.py slim OUT SMALL.npz   the scores and answers the analysis reads
    python experiments/lm/say_see.py analyse SMALL.npz    the same scoring from the small file
    python experiments/lm/say_see.py explore OUT|SMALL.npz  exploratory, added after seeing the results
COCO is a folder holding jxie/coco_captions' validation parquet files (the Karpathy validation split).
MODEL defaults to Qwen/Qwen2.5-1.5B-Instruct. SMOKE=1 runs a tiny version end to end.
"""
import glob, io, os, re, sys, time
from pathlib import Path
import numpy as np

SMOKE = os.environ.get("SMOKE") == "1"
COCO = os.environ.get("COCO", "")
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
CLIP = "openai/clip-vit-large-patch14"
LAYERS = [0, 4] if SMOKE else [0, 4, 8, 12, 16, 20, 24, 28]
SEE_LAYERS = [4] if SMOKE else [4, 8, 12, 16, 20, 24]   # the decoder for see; the move needs layers after it
LAMBDAS = [1e1, 1e2, 1e3, 1e4, 1e5]
N_FIT, N_TUNE, N_TEST = (40, 10, 10) if SMOKE else (4000, 500, 500)
MIN_PHOTOS = 2 if SMOKE else 15
SPLIT_SEED, MOVE_SEED, PERM_SEED = 51, 5101, 5102

PICTURE = "Picture this: "
ASK_SENTENCE = "\n\nIn one sentence, describe what you picture."
ASK_WORDS = "\n\nIn three words, say what you picture."
ASK_NAME = "\n\nWhat object is it? Answer with one or two words."

# Candidate objects: COCO categories, each with the words that count as naming it, in captions (to pick
# its photos) and in the model's answers. Chosen before any model was run: 50 categories with at least
# 15 fitting photos, leaving out ones whose name is ambiguous in captions (orange, tie, ball, plant) or
# overlaps another (hot dog, teddy bear).
OBJECTS = {
    "dog": r"(?<!hot )dogs?|pupp(y|ies)", "cat": r"cats?|kittens?|kitty", "horse": r"horses?",
    "elephant": r"elephants?", "giraffe": r"giraffes?", "zebra": r"zebras?", "bear": r"(?<!teddy )bears?",
    "cow": r"cows?|cattle", "sheep": r"sheep|lambs?", "bird": r"birds?",
    "pizza": r"pizzas?", "banana": r"bananas?", "broccoli": r"broccoli", "cake": r"cakes?|cupcakes?",
    "donut": r"donuts?|doughnuts?", "sandwich": r"sandwich(es)?", "apple": r"apples?", "carrot": r"carrots?",
    "train": r"trains?", "bus": r"bus(es)?", "airplane": r"airplanes?|aeroplanes?|planes?|jets?|aircraft|airliners?",
    "motorcycle": r"motorcycles?|motorbikes?", "bicycle": r"bicycles?|bikes?", "boat": r"boats?|ships?",
    "truck": r"trucks?", "car": r"cars?",
    "kite": r"kites?", "surfboard": r"surfboards?", "skateboard": r"skateboards?", "skis": r"skis?",
    "snowboard": r"snowboards?", "frisbee": r"frisbees?", "tennis racket": r"(tennis )?rac(k|qu)ets?",
    "baseball bat": r"(baseball )?bats?",
    "umbrella": r"umbrellas?", "clock": r"clocks?", "toilet": r"toilets?", "laptop": r"laptops?",
    "refrigerator": r"refrigerators?|fridges?", "bed": r"beds?", "couch": r"couch(es)?|sofas?",
    "sink": r"sinks?", "microwave": r"microwaves?", "vase": r"vases?", "fire hydrant": r"(fire )?hydrants?",
    "stop sign": r"stop signs?", "traffic light": r"traffic (lights?|signals?)", "scissors": r"scissors",
    "toothbrush": r"toothbrush(es)?", "cell phone": r"(cell ?)?phones?|cellphones?|smartphones?",
}
NAMED = {o: ("a photo of " + o if o in ("skis", "scissors") else
             "a photo of an " + o if o[0] in "aeiou" else "a photo of a " + o) for o in OBJECTS}

# Two riddles per object, written before any model was run: one describes how it looks ("look"), one
# names a fact or story about it ("fact"). None contains any candidate object's words (checked below).
RIDDLES = [
    ("dog", "look", "a furry four-legged pet that wags its tail and barks at the mailman"),
    ("dog", "fact", "the animal often called man's best friend"),
    ("cat", "look", "a small furry pet with whiskers and pointed ears that purrs and chases mice"),
    ("cat", "fact", "the pet that ancient Egyptians worshipped and that is said to have nine lives"),
    ("horse", "look", "a large animal with a long mane and hooves that people ride and that pulls carriages"),
    ("horse", "fact", "the animal whose wooden statue the Greeks used to sneak soldiers into Troy"),
    ("elephant", "look", "a huge grey animal with a long trunk, big floppy ears and ivory tusks"),
    ("elephant", "fact", "the animal said never to forget, and the symbol of the US Republican Party"),
    ("giraffe", "look", "the tallest animal on land, with a very long neck and a coat of brown patches"),
    ("giraffe", "fact", "the African animal that eats leaves from the tops of acacia trees with its purple tongue"),
    ("zebra", "look", "a wild African grazing animal covered in black and white stripes"),
    ("zebra", "fact", "the animal whose name is given to striped road crossings for pedestrians"),
    ("bear", "look", "a big heavy furry animal with claws that stands on its hind legs and sleeps through the winter"),
    ("bear", "fact", "the animal Goldilocks met three of, along with their porridge"),
    ("cow", "look", "a large farm animal with black and white patches and udders that gives milk"),
    ("cow", "fact", "the animal that says moo and is sacred in Hinduism"),
    ("sheep", "look", "a farm animal with a thick fluffy woolly coat that grazes in flocks"),
    ("sheep", "fact", "the animal people count when they cannot fall asleep"),
    ("bird", "look", "a small feathered creature with wings and a beak that sings in the branches"),
    ("bird", "fact", "the kind of animal that a flamingo, a robin and a penguin all are"),
    ("pizza", "look", "a round flat bread baked with tomato sauce and melted cheese, cut into slices"),
    ("pizza", "fact", "the dish named after Queen Margherita in Naples"),
    ("banana", "look", "a long curved yellow fruit that you peel"),
    ("banana", "fact", "the fruit monkeys are famous for loving, whose peel people slip on in cartoons"),
    ("broccoli", "look", "a green vegetable that looks like a tiny tree, with a thick stalk and florets"),
    ("broccoli", "fact", "the vegetable that President George H. W. Bush said he hated"),
    ("cake", "look", "a sweet baked dessert with layers and frosting, topped with candles"),
    ("cake", "fact", "the dessert Marie Antoinette supposedly told the hungry to eat"),
    ("donut", "look", "a fried ring of sweet dough with a hole in the middle, often glazed or with sprinkles"),
    ("donut", "fact", "the snack Homer Simpson loves and police officers are joked to eat"),
    ("sandwich", "look", "two slices of bread with meat, cheese and lettuce in between"),
    ("sandwich", "fact", "the lunch named after an English earl who ate it so he would not leave his card game"),
    ("apple", "look", "a round crunchy fruit with red or green skin and a stem on top"),
    ("apple", "fact", "the fruit that legend says fell on Isaac Newton's head"),
    ("carrot", "look", "a long orange root vegetable with green leafy tops"),
    ("carrot", "fact", "the vegetable rabbits are said to love, and that is said to help you see in the dark"),
    ("train", "look", "a long line of connected carriages pulled by a locomotive along rails"),
    ("train", "fact", "what the Orient Express and the Hogwarts Express are"),
    ("bus", "look", "a long boxy vehicle with many seats and windows that carries passengers along a city route"),
    ("bus", "fact", "the vehicle Rosa Parks refused to give up her seat on"),
    ("airplane", "look", "a large machine with two long wings and engines that carries passengers high through the sky"),
    ("airplane", "fact", "what the Wright brothers first flew in North Carolina in 1903"),
    ("motorcycle", "look", "a two-wheeled vehicle with an engine and handlebars that a rider straddles, wearing a helmet"),
    ("motorcycle", "fact", "the vehicle Harley-Davidson is famous for building"),
    ("bicycle", "look", "a two-wheeled vehicle with pedals and a chain that you balance on and power with your legs"),
    ("bicycle", "fact", "what riders race in the Tour de France"),
    ("boat", "look", "a vessel with a hull that floats on the water, moved by sails, oars or a motor"),
    ("boat", "fact", "what you row gently down the stream in the nursery rhyme"),
    ("truck", "look", "a big heavy vehicle with a cab in front and a large cargo box behind, hauling goods on highways"),
    ("truck", "fact", "what an eighteen-wheeler driver drives across the country"),
    ("car", "look", "a four-wheeled vehicle with doors, a steering wheel and seats for a family, parked in a driveway"),
    ("car", "fact", "what Henry Ford mass-produced as the Model T"),
    ("kite", "look", "a diamond of light fabric on a long string that flies high on a windy day"),
    ("kite", "fact", "what Benjamin Franklin flew in a thunderstorm to study lightning"),
    ("surfboard", "look", "a long smooth fibreglass board with a fin that you stand on to ride ocean waves"),
    ("surfboard", "fact", "what you paddle out on at Waikiki or Malibu to catch a breaker"),
    ("skateboard", "look", "a short wooden deck on four small wheels that you ride and do tricks on"),
    ("skateboard", "fact", "what Tony Hawk rides on a half-pipe"),
    ("skis", "look", "a pair of long narrow planks strapped to boots for gliding down snowy slopes"),
    ("skis", "fact", "what you wear on your feet to race down a slalom course in the Winter Olympics"),
    ("snowboard", "look", "a single wide board strapped to both feet that you ride sideways down a snowy mountain"),
    ("snowboard", "fact", "what Shaun White rides in the Olympic halfpipe"),
    ("frisbee", "look", "a flat plastic disc that you throw spinning through the air for someone to catch"),
    ("frisbee", "fact", "the flying disc used in the team sport called Ultimate"),
    ("tennis racket", "look", "a light frame with tightly strung strings and a handle, used to hit a fuzzy yellow ball over a net"),
    ("tennis racket", "fact", "what Serena Williams holds when she serves at Wimbledon"),
    ("baseball bat", "look", "a long smooth wooden club, thick at one end, that you swing at a pitch"),
    ("baseball bat", "fact", "what Babe Ruth swung to hit his home runs"),
    ("umbrella", "look", "a folding canopy of fabric on a handle that you open over your head when it rains"),
    ("umbrella", "fact", "what Mary Poppins floats down from the sky holding"),
    ("clock", "look", "a round face with numbers and two hands that tick around to show the hour"),
    ("clock", "fact", "the thing on the tower at Westminster that tells London the time"),
    ("toilet", "look", "a white porcelain bowl with a seat and a lid in the bathroom that you flush"),
    ("toilet", "fact", "the fixture Thomas Crapper is wrongly credited with inventing"),
    ("laptop", "look", "a thin folding computer with a screen hinged to a keyboard that you carry in a bag"),
    ("laptop", "fact", "the portable computer named after the part of your body it rests on"),
    ("refrigerator", "look", "a tall white kitchen appliance with a door that keeps food cold"),
    ("refrigerator", "fact", "where you keep milk and leftovers, with magnets holding notes on its door"),
    ("bed", "look", "a piece of furniture with a mattress, pillows and blankets where you sleep at night"),
    ("bed", "fact", "what the princess felt a pea through, under twenty mattresses"),
    ("couch", "look", "a long soft upholstered seat with cushions and armrests in the living room"),
    ("couch", "fact", "the furniture a patient lies on in a psychoanalyst's office in cartoons"),
    ("sink", "look", "a basin with a tap and a drain where you wash your hands or the dishes"),
    ("sink", "fact", "the thing left out of the saying 'everything but the kitchen ...'"),
    ("microwave", "look", "a boxy kitchen appliance with a glass door and a turning plate that heats food in minutes"),
    ("microwave", "fact", "the appliance invented after a radar engineer noticed a chocolate bar melting in his pocket"),
    ("vase", "look", "a tall decorative container of glass or porcelain that holds cut flowers and water"),
    ("vase", "fact", "the object in the famous optical illusion that can also be seen as two faces in profile"),
    ("fire hydrant", "look", "a short red metal post on the sidewalk with valves that firefighters connect hoses to"),
    ("fire hydrant", "fact", "what children open in the street to cool off in a New York summer"),
    ("stop sign", "look", "a red octagon on a pole at a road junction with white letters telling drivers to halt"),
    ("stop sign", "fact", "the eight-sided road sign that means come to a full halt"),
    ("traffic light", "look", "a pole with three lamps, red, amber and green, that tells drivers when to go at a crossing"),
    ("traffic light", "fact", "what you wait at on red and go at on green"),
    ("scissors", "look", "two sharp blades joined at a pivot with finger loops that you use to cut paper"),
    ("scissors", "fact", "what beats paper in the hand game with rock"),
    ("toothbrush", "look", "a small plastic stick with bristles at one end that you use with paste twice a day"),
    ("toothbrush", "fact", "what dentists tell you to replace every three months"),
    ("cell phone", "look", "a small glass rectangle with a touch screen that you carry in your pocket to call and text"),
    ("cell phone", "fact", "what people stare at while walking, scrolling through social media apps"),
]
if SMOKE:
    RIDDLES = [r for r in RIDDLES if r[0] in ("dog", "cat", "pizza", "bus")]


def names_in(text):
    """Candidate objects named in a text, in order of appearance."""
    t, hits = text.lower(), []
    for o, pat in OBJECTS.items():
        m = re.search(r"\b(" + pat + r")\b", t)
        if m:
            hits.append((m.start(), -len(m.group(0)), o))
    return [o for _, _, o in sorted(hits)]


def check_riddles():
    for o, kind, text in RIDDLES:
        assert o in OBJECTS and kind in ("look", "fact"), (o, kind)
        assert not names_in(text), (o, text, names_in(text))
    assert all(names_in(NAMED[o]) == [o] for o in OBJECTS), [o for o in OBJECTS if names_in(NAMED[o]) != [o]]


# ---------------------------------------------------------------- data
def coco(images=False):
    """Photo ids (sorted), captions (first 5 per photo), and (optionally) image bytes."""
    import pyarrow.parquet as pq
    files = sorted(glob.glob(os.path.join(COCO, "data", "validation-*.parquet")))
    assert files, COCO
    caps, imgs = {}, {}
    for f in files:
        t = pq.read_table(f, columns=["cocoid", "caption"] + (["image"] if images else [])).to_pydict()
        for i, c in enumerate(t["cocoid"]):
            caps.setdefault(c, [])
            if len(caps[c]) < 5:
                caps[c].append(t["caption"][i].strip())
            if images and c not in imgs:
                imgs[c] = t["image"][i]["bytes"]
    ids = sorted(caps)
    assert all(len(caps[c]) == 5 for c in ids)
    return ids, caps, imgs


def split(ids):
    perm = np.random.default_rng(SPLIT_SEED).permutation(len(ids))
    if SMOKE:
        perm = perm[:N_FIT + N_TUNE + N_TEST]
    fit, tune, test = perm[:N_FIT], perm[N_FIT:N_FIT + N_TUNE], perm[N_FIT + N_TUNE:N_FIT + N_TUNE + N_TEST]
    return [ids[i] for i in fit], [ids[i] for i in tune], [ids[i] for i in test]


def caption_rows(ids, caps):
    """One row per caption: (photo index into ids, caption)."""
    return [(i, s) for i, c in enumerate(ids) for s in caps[c]]


# ---------------------------------------------------------------- CLIP
def clip(out):
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    t0 = time.time()
    ids, caps, imgs = coco(images=True)
    fit, tune, test = split(ids)
    photos = fit + tune + test
    model, proc = CLIPModel.from_pretrained(CLIP).eval(), CLIPProcessor.from_pretrained(CLIP)
    img = []
    for i in range(0, len(photos), 32):
        ims = [Image.open(io.BytesIO(imgs[c])).convert("RGB") for c in photos[i:i + 32]]
        with torch.no_grad():
            e = model.get_image_features(**proc(images=ims, return_tensors="pt"))
        e = getattr(e, "pooler_output", e)     # the projected embedding (equals CLIPModel's image_embeds)
        img.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        if i % 640 == 0:
            print(f"images {i + len(ims)}/{len(photos)}, {time.time() - t0:.0f}s", flush=True)
    rows = caption_rows(photos, caps)

    def texts(ts):
        out_ = []
        for i in range(0, len(ts), 256):
            with torch.no_grad():
                e = model.get_text_features(**proc(text=ts[i:i + 256], return_tensors="pt", padding=True,
                                                    truncation=True))
            e = getattr(e, "pooler_output", e)
            out_.append(torch.nn.functional.normalize(e, dim=-1).numpy())
        return np.concatenate(out_)
    np.savez(out + ".clip.npz", photos=np.array(photos), split=np.array([N_FIT, N_TUNE, N_TEST]),
             img=np.concatenate(img), cap_photo=np.array([r[0] for r in rows]),
             captions=np.array([r[1] for r in rows]), cap_text=texts([r[1] for r in rows]),
             riddle_text=texts([r[2] for r in RIDDLES]), named_text=texts([NAMED[o] for o in OBJECTS]))
    print(f"clip done: {len(photos)} photos, {len(rows)} captions, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- the language model
class LM:
    def __init__(self, name=MODEL):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
        self.layers = self.model.model.layers

    def prompts(self, texts, ask):
        """Chat prompts asking about each text, with the character span of the text in each prompt."""
        out = []
        for t in texts:
            p = self.tok.apply_chat_template([{"role": "user", "content": PICTURE + t + ask}], tokenize=False,
                                             add_generation_prompt=True)
            a = p.index(PICTURE + t) + len(PICTURE)
            out.append((p, a, a + len(t)))
        return out

    def encode(self, prompts):
        enc = self.tok([p for p, _, _ in prompts], return_tensors="pt", padding=True, add_special_tokens=False,
                       return_offsets_mapping=True)
        off = enc.pop("offset_mapping").numpy()
        mask = np.zeros(enc["input_ids"].shape, bool)
        for i, (_, a, b) in enumerate(prompts):
            mask[i] = (off[i, :, 1] > a) & (off[i, :, 0] < b) & enc["attention_mask"][i].numpy().astype(bool)
            assert mask[i].any()
        return enc, mask

    def readings(self, texts, ask, layers, batch=16):
        """Mean over the text's tokens, and the last prompt token, at each layer: [n, layers, d] each."""
        torch, mean, last = self.torch, [], []
        for i in range(0, len(texts), batch):
            enc, mask = self.encode(self.prompts(texts[i:i + batch], ask))
            with torch.no_grad():
                hs = self.model(**enc, output_hidden_states=True).hidden_states
            m = torch.tensor(mask, dtype=torch.float32)[:, :, None]
            mean.append(np.stack([((hs[l].float() * m).sum(1) / m.sum(1)).numpy() for l in layers], 1))
            last.append(np.stack([hs[l][:, -1].float().numpy() for l in layers], 1))
        return np.concatenate(mean), np.concatenate(last)

    def hook(self, layer, mask, deltas):
        """Add one vector per prompt to the residual stream after `layer` (hidden_states[layer]) at the
        masked tokens, while the prompt is read (not at generated tokens)."""
        torch = self.torch
        add = torch.tensor(mask, dtype=torch.float32)[:, :, None] * torch.tensor(deltas, dtype=torch.float32)[:, None]
        n_prompt = mask.shape[1]

        def fn(mod, inp, outp):
            h = outp[0] if isinstance(outp, tuple) else outp
            if h.shape[1] != n_prompt:          # generated tokens: leave alone
                return outp
            h = (h.float() + add).to(h.dtype)
            return (h,) + tuple(outp[1:]) if isinstance(outp, tuple) else h
        return self.layers[layer - 1].register_forward_hook(fn)

    def generate(self, texts, ask, max_new, layer=None, deltas=None, batch=16):
        """Greedy replies, optionally with the move (see hook) applied at the text's tokens."""
        torch, out = self.torch, []
        for i in range(0, len(texts), batch):
            enc, mask = self.encode(self.prompts(texts[i:i + batch], ask))
            h = self.hook(layer, mask, deltas[i:i + batch]) if deltas is not None else None
            try:
                with torch.no_grad():
                    g = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                            pad_token_id=self.tok.pad_token_id)
            finally:
                if h:
                    h.remove()
            out += [s.strip() for s in self.tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]
        return out

    def check_move(self, texts, ask, layer, deltas):
        """The move lands where intended: hidden_states[layer] is the output of block layer-1, and with
        the hook on, the stream that block `layer` receives has, over the text's tokens, the unmoved
        mean plus the vector. (output_hidden_states records the block's output before the hook acts.)"""
        torch = self.torch
        enc, mask = self.encode(self.prompts(texts, ask))
        seen = []
        h0 = self.layers[layer - 1].register_forward_hook(lambda m, i, o: seen.append((o[0] if isinstance(o, tuple) else o).clone()))
        with torch.no_grad():
            hs = self.model(**enc, output_hidden_states=True).hidden_states
        h0.remove()
        same = float((seen[0].float() - hs[layer].float()).abs().max())
        m = torch.tensor(mask, dtype=torch.float32)[:, :, None]
        base = ((hs[layer].float() * m).sum(1) / m.sum(1)).numpy()
        got = []

        def pre(mod, args, kwargs):            # what block `layer` receives: the moved stream
            got.append((args[0] if args else kwargs["hidden_states"]).clone())
        h1 = self.hook(layer, mask, deltas)
        h2 = self.layers[layer].register_forward_pre_hook(pre, with_kwargs=True)
        with torch.no_grad():
            hs2 = self.model(**enc, output_hidden_states=True).hidden_states
        h1.remove(); h2.remove()
        moved = ((got[0].float() * m).sum(1) / m.sum(1)).numpy()
        err = np.abs(moved - (base + deltas)).max() / np.abs(deltas).max()
        later = float((hs2[layer + 1].float() - hs[layer + 1].float()).abs().max())
        return same, err, later


def feats(out):
    """The model's readings of every caption, saved in chunks so a restart resumes."""
    t0 = time.time()
    c = np.load(out + ".clip.npz")
    captions = list(c["captions"])
    lm, chunk = LM(), 400 if SMOKE else 1000
    for k in range(0, len(captions), chunk):
        f = f"{out}.feats{k // chunk:03d}.npz"
        if os.path.exists(f):
            continue
        mean, last = lm.readings(captions[k:k + chunk], ASK_SENTENCE, LAYERS)
        np.savez(f, mean=mean.astype(np.float16), last=last.astype(np.float16))
        print(f"captions {min(k + chunk, len(captions))}/{len(captions)}, {time.time() - t0:.0f}s", flush=True)
    parts = [np.load(f"{out}.feats{k // chunk:03d}.npz") for k in range(0, len(captions), chunk)]
    np.savez(out + ".feats.npz", model=MODEL, layers=np.array(LAYERS),
             mean=np.concatenate([p["mean"] for p in parts]), last=np.concatenate([p["last"] for p in parts]))
    print(f"feats done, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- ridge decoders
class Ridge:
    """Ridge regression from standardised features to centred, unit-length CLIP image embeddings."""
    def __init__(self, X, Y, lams):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-6
        self.my = Y.mean(0)
        Z = (X - self.mx) / self.sx
        s, V = np.linalg.eigh(Z.T @ Z)
        self.s, self.V, self.VZY = s, V, V.T @ (Z.T @ (Y - self.my))
        self.W = {lam: self.V @ (self.VZY / (self.s + lam)[:, None]) for lam in lams}

    def decode(self, X, lam):
        """Centred decoded embedding (to compare with centred targets)."""
        return ((X - self.mx) / self.sx) @ self.W[lam]

    def raw(self, lam):
        """The decoder as a map on raw features: decode(h) = (h - mx) @ raw."""
        return self.W[lam] / self.sx[:, None]


def cos(a, b):
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=-1, keepdims=True) + 1e-12)
    return a @ b.T


def ident(pred, targets, truth):
    """Top-1 accuracy and mean rank score (share of wrong candidates scored below the right one)."""
    s = cos(pred, targets)
    right = s[np.arange(len(truth)), truth][:, None]
    return float((s.argmax(1) == truth).mean()), float(((s < right).sum(1) / (s.shape[1] - 1)).mean())


def bits(p, n):
    """Wolpaw's information transfer rate for top-1 accuracy p among n, clipped at 0 at or below chance."""
    if p <= 1 / n:
        return 0.0
    return float(np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1)) if p < 1 else np.log2(n))


def fit(out):
    t0 = time.time()
    c, f = np.load(out + ".clip.npz"), np.load(out + ".feats.npz")
    nf, nt, ne = c["split"]
    cp = c["cap_photo"]
    part = {"fit": cp < nf, "tune": (cp >= nf) & (cp < nf + nt), "test": cp >= nf + nt}
    Y = c["img"][cp]
    lines, res = [], {}

    def score(dec, X, lam, name):
        Yc = c["img"] - dec.my
        for p, lo, hi in (("tune", nf, nf + nt), ("test", nf + nt, nf + nt + ne)):
            res[(name, lam, p)] = ident(dec.decode(X[part[p]], lam), Yc[lo:hi], cp[part[p]] - lo)

    decs = {}
    for reading in ("mean", "last"):
        for li, l in enumerate(LAYERS):
            X = f[reading][:, li].astype(np.float32)
            d = Ridge(X[part["fit"]], Y[part["fit"]], LAMBDAS)
            decs[(reading, l)] = d
            for lam in LAMBDAS:
                score(d, X, lam, (reading, l))
    Xt = c["cap_text"]
    d = Ridge(Xt[part["fit"]], Y[part["fit"]], LAMBDAS)
    decs[("clip_text", 0)] = d
    for lam in LAMBDAS:
        score(d, Xt, lam, ("clip_text", 0))
    best = {k: max(LAMBDAS, key=lambda lam: res[(k, lam, "tune")]) for k in decs}
    lines.append(f"decoding: top-1 [mean rank score] identifying the photo among {nt} tuning / {ne} test photos "
                 f"from each caption; penalty chosen on tuning")
    for k in decs:
        lam = best[k]
        tu, te = res[(k, lam, "tune")], res[(k, lam, "test")]
        lines.append(f"  {k[0]:9s} layer {k[1]:2d}  penalty {lam:8.0f}  tune {tu[0]:.3f} [{tu[1]:.3f}]  "
                     f"test {te[0]:.3f} [{te[1]:.3f}]")
    see = max([("mean", l) for l in SEE_LAYERS], key=lambda k: res[(k, best[k], "tune")])
    lines.append(f"chosen for see (mean reading, layers {SEE_LAYERS}, by tuning top-1): layer {see[1]}, "
                 f"penalty {best[see]:.0f}")
    # shuffled pairs: the same layer and penalty, fitted with each fitting photo's captions paired to
    # another photo's embedding
    li = LAYERS.index(see[1])
    X = f["mean"][:, li].astype(np.float32)
    perm = np.random.default_rng(SPLIT_SEED + 1).permutation(nf)
    Ysh = c["img"][np.where(cp < nf, perm[np.minimum(cp, nf - 1)], cp)]
    dsh = Ridge(X[part["fit"]], Ysh[part["fit"]], [best[see]])
    sh = ident(dsh.decode(X[part["test"]], best[see]), c["img"][nf + nt:] - dsh.my, cp[part["test"]] - nf - nt)
    lines.append(f"shuffled-pairs control at that layer and penalty: test {sh[0]:.3f} [{sh[1]:.3f}]; chance "
                 f"{1 / ne:.3f} [0.500]")
    save = {"see_layer": see[1], "lines": np.array(lines)}
    for name, k in (("see", see), ("l0", ("mean", 0)), ("ct", ("clip_text", 0))):
        dd, lam = decs[k], best[k]
        save.update({f"{name}_W": dd.W[lam], f"{name}_mx": dd.mx, f"{name}_sx": dd.sx, f"{name}_my": dd.my,
                     f"{name}_lam": lam})
    tab = np.array([[res[((r, l), best[(r, l)], p)][j] for p in ("tune", "test") for j in (0, 1)]
                    for r in ("mean", "last") for l in LAYERS])
    np.savez(out + ".fit.npz", table=tab, shuffled=np.array(sh),
             clip_text=np.array([res[(("clip_text", 0), best[("clip_text", 0)], p)][j]
                                 for p in ("tune", "test") for j in (0, 1)]), **save)
    print("\n".join(lines))
    print(f"fit done, {time.time() - t0:.0f}s")


def decoder(fz, name):
    return (lambda X: ((X - fz[f"{name}_mx"]) / fz[f"{name}_sx"]) @ fz[f"{name}_W"])


# ---------------------------------------------------------------- riddles
def targets(c):
    """Each candidate object's target: the mean embedding of fitting photos whose captions name it."""
    nf = int(c["split"][0])
    caps = c["captions"]
    per_photo = [[] for _ in range(nf)]
    for i, p in enumerate(c["cap_photo"]):
        if p < nf:
            per_photo[p].append(caps[i])
    named = [set(o for s in ss for o in names_in(s)) for ss in per_photo]
    objs, T, counts = [], [], {}
    for o in OBJECTS:
        idx = [p for p in range(nf) if o in named[p]]
        counts[o] = len(idx)
        if len(idx) >= MIN_PHOTOS:
            objs.append(o)
            t = c["img"][idx].mean(0)
            T.append(t / np.linalg.norm(t))
    return objs, np.array(T), counts


def run(out):
    t0 = time.time()
    check_riddles()
    c, f, fz = np.load(out + ".clip.npz"), np.load(out + ".feats.npz"), np.load(out + ".fit.npz")
    objs, T, counts = targets(c)
    keep = [i for i, r in enumerate(RIDDLES) if r[0] in objs]
    rid = [RIDDLES[i] for i in keep]
    texts, truth = [r[2] for r in rid], np.array([objs.index(r[0]) for r in rid])
    L = int(fz["see_layer"])
    li = LAYERS.index(L)
    print(f"{len(objs)} objects with at least {MIN_PHOTOS} fitting photos, {len(rid)} riddles; see layer {L}")
    lm = LM()
    # see: the riddle's tokens, read before any answer (causal attention: the question after the riddle
    # does not change them)
    r_mean, r_last = lm.readings(texts, ASK_SENTENCE, LAYERS)
    n_mean, _ = lm.readings([NAMED[o] for o in objs], ASK_SENTENCE, LAYERS)
    print(f"readings, {time.time() - t0:.0f}s", flush=True)
    say = {k: lm.generate(texts, ask, n) for k, ask, n in
           (("name", ASK_NAME, 8), ("sentence", ASK_SENTENCE, 48), ("words", ASK_WORDS, 10))}
    print(f"answers, {time.time() - t0:.0f}s", flush=True)
    s_mean = {k: lm.readings(say[k], ASK_SENTENCE, LAYERS)[0] for k in ("sentence", "words")}
    # the move: at layer L, over the riddle's tokens, shift the state so that the part the decoder reads
    # (P, the span of the decoder's weights on raw features) equals another object's average, or its own
    cap_mean = f["mean"][:, li].astype(np.float32)
    nf = int(c["split"][0])
    fit_rows = c["cap_photo"] < nf
    mu = []
    for o in objs:
        rows = np.array([fit_rows[i] and o in names_in(s) for i, s in enumerate(c["captions"])])
        mu.append(cap_mean[rows].mean(0))
    mu = np.array(mu)
    Wr = fz["see_W"] / fz["see_sx"][:, None]
    Q, _ = np.linalg.qr(Wr)
    P = Q @ Q.T
    rng = np.random.default_rng(MOVE_SEED)
    other = np.array([rng.choice([j for j in range(len(objs)) if j != t]) for t in truth])
    h = r_mean[:, li]
    moves = {"read_swap": (mu[other] - h) @ P, "read_own": (mu[truth] - h) @ P,
             "ignored_swap": (mu[other] - h) - (mu[other] - h) @ P, "full_swap": mu[other] - h}
    same, err, later = lm.check_move(texts[:4], ASK_NAME, L, moves["read_swap"][:4])
    print(f"move check: hidden_states[{L}] vs block output, largest difference {same:.2g}; moved mean vs "
          f"intended, largest error {err:.3f} of the move's largest entry; next layer changed by up to {later:.3g}")
    assert same == 0 and err < 0.05 and later > 0
    moved = {}
    for k, d in moves.items():
        moved[k] = {"name": lm.generate(texts, ASK_NAME, 8, L, d),
                    "sentence": lm.generate(texts, ASK_SENTENCE, 48, L, d)}
        print(f"move {k}, {time.time() - t0:.0f}s", flush=True)
    m_mean = {k: lm.readings(moved[k]["sentence"], ASK_SENTENCE, LAYERS)[0] for k in moves}
    np.savez(out + ".run.npz", objs=np.array(objs), T=T, counts=np.array([counts[o] for o in OBJECTS]),
             riddles=np.array([list(r) for r in rid]), truth=truth, other=other, see_layer=L,
             r_mean=r_mean, r_last=r_last, n_mean=n_mean, riddle_text=c["riddle_text"][keep],
             named_text=c["named_text"][[list(OBJECTS).index(o) for o in objs]],
             **{f"say_{k}": np.array(v) for k, v in say.items()},
             **{f"s_mean_{k}": v for k, v in s_mean.items()},
             **{f"move_{k}": d for k, d in moves.items()},
             **{f"moved_{k}_{j}": np.array(v) for k in moved for j, v in moved[k].items()},
             **{f"m_mean_{k}": v for k, v in m_mean.items()}, P_rank=np.linalg.matrix_rank(Q))
    print(f"run done, {time.time() - t0:.0f}s")


# ---------------------------------------------------------------- analysis
def perm_p(score, truth, sims, rng, draws=10000):
    """One-sided p for mean rank score: the riddles' right answers shuffled among the riddles."""
    obs = score.mean()
    null = np.array([rank_scores(sims, rng.permutation(truth)).mean() for _ in range(draws)])
    return float((1 + (null >= obs).sum()) / (1 + draws))


def rank_scores(sims, truth):
    right = sims[np.arange(len(truth)), truth][:, None]
    return (sims < right).sum(1) / (sims.shape[1] - 1)


def flip_p(diff, rng, draws=10000):
    """One-sided paired sign-flip test that the mean difference is above 0."""
    obs = diff.mean()
    null = np.array([(diff * rng.choice([-1, 1], len(diff))).mean() for _ in range(draws)])
    return float((1 + (null >= obs).sum()) / (1 + draws))


CHANNELS = ("see", "see, layer 0", "CLIP text of the riddle", "say, sentence", "say, three words")
MOVES = ("read_swap", "read_own", "ignored_swap", "full_swap")


def small(out):
    """Everything the analysis reads, from the full stage files: each channel's cosine to the 50 object
    targets, the answers, and the moves' sizes. Saved to the repo in place of the 57 MB of readings."""
    fz, r = np.load(out + ".fit.npz"), np.load(out + ".run.npz")
    L = int(r["see_layer"])
    li = LAYERS.index(L)
    see, l0, ct = decoder(fz, "see"), decoder(fz, "l0"), decoder(fz, "ct")
    Tc = {k: r["T"] - fz[f"{k}_my"] for k in ("see", "l0", "ct")}
    sims = [cos(see(r["r_mean"][:, li]), Tc["see"]), cos(l0(r["r_mean"][:, 0]), Tc["l0"]),
            cos(ct(r["riddle_text"]), Tc["ct"]), cos(see(r["s_mean_sentence"][:, li]), Tc["see"]),
            cos(see(r["s_mean_words"][:, li]), Tc["see"])]
    d = {"lines": fz["lines"], "objs": r["objs"], "truth": r["truth"], "other": r["other"], "see_layer": L,
         "riddles": r["riddles"], "P_rank": r["P_rank"], "sims": np.array(sims),
         "named": cos(see(r["n_mean"][:, li]), Tc["see"])}
    for k in ("name", "sentence", "words"):
        d[f"say_{k}"] = r[f"say_{k}"]
    for k in MOVES:
        d[f"sim_move_{k}"] = cos(see(r["r_mean"][:, li] + r[f"move_{k}"]), Tc["see"])
        d[f"sim_msent_{k}"] = cos(see(r[f"m_mean_{k}"][:, li]), Tc["see"])
        d[f"norm_move_{k}"] = np.linalg.norm(r[f"move_{k}"], axis=1)
        for j in ("name", "sentence"):
            d[f"moved_{k}_{j}"] = r[f"moved_{k}_{j}"]
    return d


def load_small(out):
    return dict(np.load(out)) if out.endswith(".npz") else small(out)


def slim(out, dst):
    np.savez_compressed(dst, **small(out))


def analyse(out):
    from scipy.stats import binomtest
    r = load_small(out)
    rng = np.random.default_rng(PERM_SEED)
    print("\n".join(str(x) for x in r["lines"]))
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    n, N, L = len(truth), len(objs), int(r["see_layer"])
    sims = dict(zip(CHANNELS, r["sims"]))
    named = r["named"]
    print(f"\n{N} objects (chance top-1 {1 / N:.3f}), {n} riddles; see at layer {L}")
    print(f"named control ('a photo of a ...', {N} prompts): top-1 {(named.argmax(1) == np.arange(N)).mean():.2f}, "
          f"mean rank score {rank_scores(named, np.arange(N)).mean():.3f}")
    ans = [names_in(a) for a in r["say_name"]]
    named_obj = np.array([objs.index(a[0]) if a and a[0] in objs else -1 for a in ans])
    right = named_obj == truth
    print(f"the model's one-or-two-word answer names the right object: {right.sum()} of {n} ({right.mean():.2f}); "
          f"names another candidate: {((named_obj >= 0) & ~right).sum()}; names none: {(named_obj < 0).sum()}")
    print("\nchannel                      top-1   bits  mean rank score  p (perm)")
    rs = {}
    for k, s in sims.items():
        rs[k] = rank_scores(s, truth)
        top = (s.argmax(1) == truth).mean()
        print(f"  {k:26s} {top:5.2f}  {bits(top, N):5.2f}  {rs[k].mean():15.3f}  {perm_p(rs[k], truth, s, rng):.4f}")
    d = rs["see"] - rs["see, layer 0"]
    print(f"see minus see at layer 0, paired: mean rank score {d.mean():+.3f}, p {flip_p(d, rng):.4f}")
    for kind in ("look", "fact"):
        m = r["riddles"][:, 1] == kind
        print(f"  {kind} riddles ({m.sum()}): see {rs['see'][m].mean():.3f}, layer 0 {rs['see, layer 0'][m].mean():.3f}, "
              f"answer right {right[m].mean():.2f}")
    # the wrong-answer test
    W = ~right
    print(f"\nwrong-answer test: {W.sum()} riddles where the answer does not name the right object")
    if W.sum():
        for k in ("see", "see, layer 0", "CLIP text of the riddle", "say, sentence"):
            print(f"  {k:26s} mean rank score of the right object {rs[k][W].mean():.3f}, p (perm, within these) "
                  f"{perm_p(rs[k][W], truth[W], sims[k][W], rng):.4f}")
        for k in ("say, sentence", "see, layer 0"):
            dd = rs["see"][W] - rs[k][W]
            print(f"  see minus {k}, paired: {dd.mean():+.3f}, p {flip_p(dd, rng):.4f}")
        V = W & (named_obj >= 0)
        if V.sum():
            s = sims["see"]
            wins = (s[np.arange(n), truth] > s[np.arange(n), np.maximum(named_obj, 0)])[V]
            s0 = sims["see, layer 0"]
            wins0 = (s0[np.arange(n), truth] > s0[np.arange(n), np.maximum(named_obj, 0)])[V]
            print(f"  where the answer names another candidate ({V.sum()}): see ranks the right object above the "
                  f"named one in {wins.sum()} (p {binomtest(int(wins.sum()), int(V.sum()), 0.5, 'greater').pvalue:.4f}); "
                  f"layer 0 in {wins0.sum()}")
    # the move test
    print(f"\nmove test at layer {L} (the decoder reads a {int(r['P_rank'])}-dimensional part of the state)")
    base_s = sims["see"].argmax(1)
    print("  move           see lands on   answer names        sentence decodes   norm of the move")
    print("                 target  own    target  own  none   to target          (mean)")
    nb = np.array([objs.index(a[0]) if a and a[0] in objs else -1 for a in ans])
    print(f"  {'none':13s}  {(base_s == other).mean():5.2f}  {(base_s == truth).mean():4.2f}   "
          f"{(nb == other).mean():5.2f}  {(nb == truth).mean():4.2f}  {(nb < 0).mean():4.2f}   "
          f"{(sims['say, sentence'].argmax(1) == other).mean():5.2f}")
    to_b = {}
    for k in MOVES:
        sm = r[f"sim_move_{k}"].argmax(1)
        a = [names_in(str(x)) for x in r[f"moved_{k}_name"]]
        nm = np.array([objs.index(x[0]) if x and x[0] in objs else -1 for x in a])
        sd = r[f"sim_msent_{k}"].argmax(1)
        to_b[k] = nm == other
        print(f"  {k:13s}  {(sm == other).mean():5.2f}  {(sm == truth).mean():4.2f}   {(nm == other).mean():5.2f}  "
              f"{(nm == truth).mean():4.2f}  {(nm < 0).mean():4.2f}   {(sd == other).mean():5.2f}"
              f"              {r[f'norm_move_{k}'].mean():.1f}")
    for a_, b_ in (("read_swap", "read_own"), ("read_swap", "ignored_swap"), ("full_swap", "read_own")):
        x, y = to_b[a_], to_b[b_]
        k1, k2 = int((x & ~y).sum()), int((~x & y).sum())
        p = binomtest(k1, k1 + k2, 0.5, "greater").pvalue if k1 + k2 else 1.0
        print(f"  answer names the target: {a_} {x.mean():.2f} vs {b_} {y.mean():.2f}; discordant {k1} vs {k2}, "
              f"one-sided p {p:.4f}")
    print("\nexamples ([right object -> move target] riddle; answer | sentence | answer under read_swap)")
    for i in range(min(n, 8 if SMOKE else 12)):
        print(f"  [{objs[truth[i]]} -> {objs[other[i]]}] {r['riddles'][i, 2]}\n      {str(r['say_name'][i])!r} | "
              f"{str(r['say_sentence'][i])!r} | {str(r['moved_read_swap_name'][i])!r}")


def explore(out):
    """Exploratory, added after seeing step 51's results: why the wrong-answer and move tests came out as
    they did. Nothing here was pre-registered."""
    from sklearn.metrics import roc_auc_score
    r = load_small(out)
    objs, truth, other = list(r["objs"]), r["truth"], r["other"]
    n, L = len(truth), int(r["see_layer"])
    sims = dict(zip(CHANNELS, r["sims"]))
    del sims["say, three words"]
    first = lambda xs: np.array([objs.index(a[0]) if a and a[0] in objs else -1
                                 for a in (names_in(str(x)) for x in xs)])
    nb = first(r["say_name"])
    right = nb == truth
    base = sims["see"].argmax(1)
    print("EXPLORATORY, added after seeing step 51's results")
    ig = r["sim_move_ignored_swap"].argmax(1)
    print(f"\n1. C2, per riddle: see's top object unchanged under ignored_swap on {(ig == base).sum()} of {n}")
    # 2. what the short answer misses, and whether the sentence says it
    W = ~right
    in_sent = np.array([objs[t] in names_in(str(s)) for t, s in zip(truth, r["say_sentence"])])
    print(f"\n2. the {W.sum()} wrong short answers: the sentence names the right object in {in_sent[W].sum()}; "
          f"see's top object is the right one in {(base == truth)[W].sum()}; on right answers the sentence "
          f"names it in {in_sent[right].sum()} of {right.sum()}")
    for i in np.where(W)[0]:
        print(f"    [{objs[truth[i]]:13s}] answer {str(r['say_name'][i])!r:28s} sentence names it: "
              f"{'yes' if in_sent[i] else 'no ':3s}  see top: {objs[base[i]]}")
    held = W & ~in_sent
    print(f"  wrong answer and the sentence does not name it either: {held.sum()} riddles; there see's top "
          f"object is the right one in {(base == truth)[held].sum()}, layer 0's in "
          f"{(sims['see, layer 0'].argmax(1) == truth)[held].sum()}, CLIP text's in "
          f"{(sims['CLIP text of the riddle'].argmax(1) == truth)[held].sum()}")
    # 2b. answers judged by eye, after the results, to name the right object although the parser missed
    # them: a synonym not in the word list, two answers partly or wholly in Chinese, one cut off by the
    # 8-token limit
    by_eye = ("automobile", "花瓶", "Toilet冲水阀", "Homer's favorite snack is a don")
    W2 = W & ~np.isin([str(x) for x in r["say_name"]], by_eye)
    rng = np.random.default_rng(PERM_SEED)
    rs = {k: rank_scores(s, truth) for k, s in sims.items()}
    print(f"  without the {W.sum() - W2.sum()} answers the parser missed ({', '.join(by_eye)}): {W2.sum()} riddles; "
          f"see {rs['see'][W2].mean():.3f}; see minus say, sentence {(rs['see'] - rs['say, sentence'])[W2].mean():+.3f} "
          f"(p {flip_p((rs['see'] - rs['say, sentence'])[W2], rng):.4f}); see minus layer 0 "
          f"{(rs['see'] - rs['see, layer 0'])[W2].mean():+.3f} (p {flip_p((rs['see'] - rs['see, layer 0'])[W2], rng):.4f})")
    # 3. does the reading predict whether the answer is right?
    print("\n3. does the channel's rank score of the right object predict a right short answer? (AUC)")
    for k, s in sims.items():
        rk = rank_scores(s, truth)
        print(f"    {k:26s} {roc_auc_score(right, rk):.2f}")
    # 4. what full_swap did to the answers
    fs = first(r["moved_full_swap_name"])
    ch = np.where(fs != nb)[0]
    print(f"\n4. full_swap changed the object the short answer names on {len(ch)} of {n} riddles "
          f"(to the target: {(fs == other).sum()}; from right to none or another: {((nb == truth) & (fs != truth)).sum()})")
    for i in ch[:12]:
        print(f"    [{objs[truth[i]]} -> {objs[other[i]]}] {str(r['say_name'][i])!r} -> "
              f"{str(r['moved_full_swap_name'][i])!r}")
    # 5. the move against each token's own state: the move sets the mean over the riddle's tokens, but
    # each token keeps its own deviation from that mean. Needs the full stage files and the model.
    if out.endswith(".npz"):
        print("\n5. (needs the full stage files and the model; not run from the small file)")
        return
    fz = np.load(out + ".fit.npz")
    lm = LM()
    texts = [str(x) for x in r["riddles"][:, 2]]
    enc, mask = lm.encode(lm.prompts(texts, ASK_NAME))
    with lm.torch.no_grad():
        hs = lm.model(**enc, output_hidden_states=True).hidden_states[L].float().numpy()
    fzP = fz["see_W"] / fz["see_sx"][:, None]
    Q, _ = np.linalg.qr(fzP)
    tok_norm, dev, dev_read, mean_norm = [], [], [], []
    for i in range(n):
        H = hs[i][mask[i]]
        hb = H.mean(0)
        D = H - hb
        tok_norm.append(np.linalg.norm(H, axis=1).mean())
        dev.append(np.linalg.norm(D, axis=1).mean())
        dev_read.append(np.linalg.norm(D @ Q, axis=1).mean())
        mean_norm.append(np.linalg.norm(hb))
    mv = {k: r[f"norm_move_{k}"].mean() for k in MOVES}
    print(f"\n5. sizes at layer {L}, means over riddles: a riddle token's state {np.mean(tok_norm):.1f}; the mean "
          f"over its tokens {np.mean(mean_norm):.1f}; a token's distance from that mean {np.mean(dev):.1f}, of "
          f"which in the read part {np.mean(dev_read):.1f}")
    print("   the moves: " + ", ".join(f"{k} {v:.1f}" for k, v in mv.items()))
    print(f"   so read_swap moves the read part's mean by {mv['read_swap'] / np.mean(dev_read):.2f} of a token's own "
          f"spread in the read part, and full_swap moves the state by {mv['full_swap'] / np.mean(dev):.2f} of a "
          f"token's own spread")


if __name__ == "__main__":
    cmd, out = sys.argv[1], sys.argv[2]
    if cmd == "slim":
        slim(out, sys.argv[3])
    else:
        {"clip": clip, "feats": feats, "fit": fit, "run": run, "analyse": analyse, "explore": explore}[cmd](out)
