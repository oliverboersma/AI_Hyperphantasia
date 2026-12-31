"""Perception by a small open model on your own machine (Phi-4-mini, 3.8 billion weights, no GPU needed).

The model only reads. An add-on, trained in step 74 on six kinds of story, turns a story into a list of facts, "earlier
thing < later thing". The engine then does the imagining. On two kinds of story that no lesson had, this gave the right
answer to 234 of 240 puzzles; the best pupil that was trained to reason in words got 141.

The story is read twice, the second time with its facts in reverse order, so that the system can notice its own
misreadings. Where the readings differ, or a sentence is left out, it looks a third time. If that settles nothing, the
scene gets a hole and the confidence drops. In step 75 it trusted 84% of its readings, and 300 of those 302 were right.

It knows one kind of story: things that come before or after each other (in a row, a day, a line). For anything else use
OfflineBackend or ClaudeBackend.  Needs: pip install -e ".[local]"
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from ..domains.spatial import Atom, AxisSpace
from ..scene import Query, Scene

MODEL = "microsoft/Phi-4-mini-instruct"
ADDONS = Path(os.environ.get("HYPERPHANTASIA_READERS", Path(__file__).resolve().parents[2] / "models"))
FACT = re.compile(r"^(?:the )?([a-z]+(?: [a-z]+)*) < (?:the )?([a-z]+(?: [a-z]+)*)\s*$", re.I | re.M)
FIRST = re.compile(r"^Row 1, (?:the )?([a-z]+) as ", re.I | re.M)
AGREED, OUTVOTED, SETTLED, UNSURE = 0.97, 0.9, 0.6, 0.4


def words_of(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z]+", sentence.lower()))


def named(sentence: str, things) -> list[str]:
    """The things that a sentence names, in its order. A name may have several words ("blue jay")."""
    s = " " + " ".join(re.findall(r"[a-z]+", sentence.lower())) + " "
    at = {}
    for t in sorted(things, key=len, reverse=True):  # "blue jay" before "jay"
        i = s.find(f" {t} ")
        if i >= 0:
            at[t] = i
            s = s.replace(f" {t} ", " " + "." * len(t) + " ")
    return sorted(at, key=at.get)


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def facts_of(reply: str) -> list[tuple[str, str]]:
    """The facts written before the first drawn row."""
    head = re.split(r"\nRow 1", "\n" + reply)[0]
    return list(dict.fromkeys((a.lower(), b.lower()) for a, b in FACT.findall(head)))


def turned(text: str, reply: str, look: int = 2) -> str:
    """The same story with its facts in another order, for another look by the same reader.

    The second look has them in reverse order, the third has every other fact first and then the rest."""
    S, things = sentences(text), {x for f in facts_of(reply) for x in f}
    at = [i for i, s in enumerate(S) if len(named(s, things)) >= 2 and not s.endswith("?")]
    T = list(S)
    for i, j in zip(at, at[::-1] if look == 2 else at[::2] + at[1::2]):
        T[i] = S[j]
    return " ".join(T)


def left_out(text: str, facts: list[tuple[str, str]]) -> list[str]:
    """Statements that name two known things but have no fact, or a fact without a statement of its own."""
    things = {x for f in facts for x in f}
    told = [s for s in sentences(text) if not s.endswith("?")]
    holes = [s for s in told if len(named(s, things)) >= 2 and not any(set(f) <= set(named(s, things)) for f in facts)]
    # one known thing and nothing for it to stand next to: the other thing was missed. None at all: the sentence sets the scene.
    holes += [s for s in told if len(named(s, things)) == 1]
    holes += [f"{a} < {b}" for a, b in facts if not any({a, b} <= set(named(s, things)) for s in told)]
    return holes


def asked(text: str, facts: list[tuple[str, str]]) -> tuple[str, str] | None:
    """The two things the question is about, the one asked to be earlier first."""
    q = next((s for s in reversed(sentences(text)) if s.endswith("?")), "")
    things = {x for f in facts for x in f}
    two = named(q, things)
    if words_of(q) & {"right", "later", "after", "behind"}:
        two.reverse()
    return (two[0], two[1]) if len(two) == 2 else None


def clashes(facts: list[tuple[str, str]]) -> bool:
    things = list(dict.fromkeys(x for f in facts for x in f))
    return AxisSpace("x", things, [Atom("lt", "x", f) for f in facts], True).arrange() is None


def scene_from(text: str, replies: list[str]) -> Scene:
    """Choose a reading, and be open about how far the readings can be trusted."""
    R = [facts_of(r) for r in replies]
    H = [left_out(text, f) + (["the facts contradict each other"] if clashes(f) else []) for f in R]
    Q = [asked(text, f) for f in R]
    k = min(range(len(R)), key=lambda i: (len(H[i]) + (Q[i] is None), i))
    same = all(set(f) == set(R[0]) and q == Q[0] for f, q in zip(R, Q))
    if len(R) == 3:  # a third look was needed: two clean readings that say the same outvote the other one
        won = next((i for i in range(3) for j in range(i + 1, 3) if not H[i] and not H[j] and Q[i] is not None and (set(R[i]), Q[i]) == (set(R[j]), Q[j])), None)
        if won is not None:
            scene = scene_from(text, [replies[won]])
            scene.extras.update(readings=R, agree=True, outvoted=True)
            scene.parse_confidence = OUTVOTED
            return scene
    things = {x for f in R[k] for x in f}
    scene = Scene("spatial", extras={"row": True, "order": True, "readings": R, "chosen": R[k], "agree": same and not H[k]}, title=text[:80])
    told = sentences(text)
    for a, b in R[k]:
        scene.add("left_of", scene.entity(a), scene.entity(b),
                  source=next((s for s in told if {a, b} <= set(named(s, things)) and not s.endswith("?")), f"{a} < {b}"))
    for x in things:  # names keep their capital letter
        seen = re.findall(rf"\b{x}\b", text, re.I)
        if seen and all(w[0].isupper() for w in seen):
            scene.entities[scene.entity(x)] = seen[0]
    scene.unparsed = H[k] + sorted(f"readings differ on: {a} < {b}" for a, b in set().union(*R) - set.intersection(*map(set, R)))
    if Q[k]:
        scene.query = Query("left_of", tuple(scene.entity(x) for x in Q[k]), next(s for s in reversed(told) if s.endswith("?")))
    clean = sum(not h and q is not None for h, q in zip(H, Q))
    scene.parse_confidence = AGREED if same and clean == len(R) else SETTLED if clean == 1 else UNSURE
    return scene


class LocalBackend:
    """Two readings of one story by a small local model with a trained add-on (or with two, one reading each)."""

    def __init__(self, addons: tuple[str, ...] = ("reader_c.pt",), folder: str | Path = ADDONS,
                 looks: int = 3):
        self.looks = looks  # with one add-on: how often it may look. The third look is taken only where the first two do not agree
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(MODEL)
        self.tok.padding_side = "left"
        cfg = lambda: LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["qkv_proj", "o_proj"])
        self.names = [Path(a).stem.replace(".", "_") for a in addons]
        self.m = get_peft_model(AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16), cfg(), adapter_name=self.names[0])
        for n in self.names[1:]:
            self.m.add_adapter(n, cfg())
        for a, n in zip(addons, self.names):
            sd = {k.replace(".default.", f".{n}."): v.to(torch.bfloat16)
                  for k, v in torch.load(Path(folder) / a, map_location="cpu", weights_only=True).items()}
            r = self.m.load_state_dict(sd, strict=False)
            if r.unexpected_keys:
                raise ValueError(f"{a} does not fit {MODEL}")
        for p in self.m.parameters():
            p.requires_grad_(False)
            if p.dtype == torch.float32:
                p.data = p.data.to(torch.bfloat16)
        self.m.eval()

    def read(self, texts: list[str], room: int = 400) -> list[list[str]]:
        """The readings of each text: one by each reader, or two or three by a single one."""
        if len(self.names) > 1:
            return [list(r) for r in zip(*(self._read(texts, n, room) for n in self.names))]
        one = self.names[0]
        R = [[r] for r in self._read(texts, one, room)]
        for look in range(2, self.looks + 1):
            I = [i for i, r in enumerate(R) if look == 2 or not scene_from(texts[i], r).extras["agree"]]
            if I:
                for i, r in zip(I, self._read([turned(texts[i], R[i][0], look) for i in I], one, room)):
                    R[i].append(r)
        return R

    def _read(self, texts: list[str], name: str, room: int) -> list[str]:
        """A reader stops when it has named the first row."""
        from transformers import StoppingCriteria
        tok, torch = self.tok, self.torch

        class Enough(StoppingCriteria):
            def __call__(self, ids, scores, **kw):
                return torch.tensor([bool(FIRST.search(tok.decode(r[start:], skip_special_tokens=True))) for r in ids])

        chat = [tok.apply_chat_template([dict(role="user", content=t)], tokenize=False, add_generation_prompt=True) for t in texts]
        x = tok(chat, return_tensors="pt", padding=True, add_special_tokens=False)
        start = x["input_ids"].shape[1]
        self.m.set_adapter(name)
        with torch.no_grad():
            o = self.m.generate(**x, max_new_tokens=room, do_sample=False, temperature=None, top_p=None, top_k=None,
                                pad_token_id=tok.pad_token_id, stopping_criteria=[Enough()])
        return [tok.decode(r[start:], skip_special_tokens=True) for r in o]

    def envision(self, text: str) -> Scene:
        return scene_from(text, self.read([text])[0])
