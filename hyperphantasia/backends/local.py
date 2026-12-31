"""Perception by a small open model on your own machine (Phi-4-mini, 3.8 billion weights, no GPU needed).

The model only reads. Two add-ons, trained in steps 67 and 68 on puzzles about things in a row, each turn a story into a
list of facts, "earlier thing < later thing". The engine then does the imagining. In step 68's saved replies the model's
own answers were right on 71 to 84 of 100 puzzles, and the engine's answers from its facts on 95 to 99.

Two readings are made so that the system can notice its own misreadings: where they differ, or a sentence is left out,
the scene gets a hole and the confidence drops.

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
FACT = re.compile(r"^(?:the )?([a-z]+) < (?:the )?([a-z]+)\s*$", re.I | re.M)
FIRST = re.compile(r"^Row 1, (?:the )?([a-z]+) as ", re.I | re.M)
AGREED, SETTLED, UNSURE = 0.97, 0.6, 0.4


def words_of(sentence: str) -> set[str]:
    return set(re.findall(r"[a-z]+", sentence.lower()))


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]


def facts_of(reply: str) -> list[tuple[str, str]]:
    """The facts written before the first drawn row."""
    head = re.split(r"\nRow 1", "\n" + reply)[0]
    return list(dict.fromkeys((a.lower(), b.lower()) for a, b in FACT.findall(head)))


def turned(text: str, reply: str) -> str:
    """The same story with its facts told in reverse order, for a second look by the same reader."""
    S, things = sentences(text), {x for f in facts_of(reply) for x in f}
    at = [i for i, s in enumerate(S) if len(things & words_of(s)) >= 2 and not s.endswith("?")]
    T = list(S)
    for i, j in zip(at, reversed(at)):
        T[i] = S[j]
    return " ".join(T)


def left_out(text: str, facts: list[tuple[str, str]]) -> list[str]:
    """Statements that name two known things but have no fact, or a fact without a statement of its own."""
    things = {x for f in facts for x in f}
    told = [s for s in sentences(text) if not s.endswith("?")]
    holes = [s for s in told if len(things & words_of(s)) >= 2 and not any(set(f) <= words_of(s) for f in facts)]
    # one known thing and nothing for it to stand next to: the other thing was missed. None at all: the sentence sets the scene.
    holes += [s for s in told if len(things & words_of(s)) == 1]
    holes += [f"{a} < {b}" for a, b in facts if not any({a, b} <= words_of(s) for s in told)]
    return holes


def asked(text: str, facts: list[tuple[str, str]]) -> tuple[str, str] | None:
    """The two things the question is about, the one asked to be earlier first."""
    q = next((s for s in reversed(sentences(text)) if s.endswith("?")), "")
    things = {x for f in facts for x in f}
    two = list(dict.fromkeys(w for w in re.findall(r"[a-z]+", q.lower()) if w in things))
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
    scene = Scene("spatial", extras={"row": True, "readings": R, "agree": same and not H[k]}, title=text[:80])
    told = sentences(text)
    for a, b in R[k]:
        scene.add("left_of", scene.entity(a), scene.entity(b),
                  source=next((s for s in told if {a, b} <= words_of(s) and not s.endswith("?")), f"{a} < {b}"))
    scene.unparsed = H[k] + sorted(f"readings differ on: {a} < {b}" for a, b in set().union(*R) - set.intersection(*map(set, R)))
    if Q[k]:
        scene.query = Query("left_of", tuple(scene.entity(x) for x in Q[k]), next(s for s in reversed(told) if s.endswith("?")))
    clean = sum(not h and q is not None for h, q in zip(H, Q))
    scene.parse_confidence = AGREED if same and clean == len(R) else SETTLED if clean == 1 else UNSURE
    return scene


class LocalBackend:
    """Two trained readings of one story by a small local model."""

    def __init__(self, addons: tuple[str, ...] = ("reader_a.pt", "reader_b.pt"), folder: str | Path = ADDONS,
                 twice: bool = False):
        self.twice = twice  # one reader looks twice, the second time at the facts in reverse order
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
        """Two readings of each text: by two readers, or by one that looks twice."""
        if self.twice:
            first = self._read(texts, self.names[0], room)
            return [list(r) for r in zip(first, self._read([turned(t, r) for t, r in zip(texts, first)], self.names[0], room))]
        return [list(r) for r in zip(*(self._read(texts, n, room) for n in self.names))]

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
