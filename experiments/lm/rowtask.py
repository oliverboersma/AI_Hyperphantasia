"""The row task in text, for a small open language model (steps 14 to 16 of docs/REVIEW_PLAN.md).

Five people in a linear order. The prompt states the four adjacent pairs, shuffled or in order,
and optionally a hint or a note. Then one question, answered yes or no, read from the next-token
logits with no chain of thought. Two wordings of the same structure (TASK, default "row"):
  row   "Ana stands directly to the left of Ben."   behaviour "Is Ana to the left of Cal?"
                                                     report    "Is Ana in position 3?"
  race  "Ana finished directly before Ben."          behaviour "Did Ana finish before Cal?"
                                                     report    "Did Ana finish in 3rd place?"
Ranks are 0 to 4 in the code: the leftmost person, or the winner, is rank 0.
MODEL picks the model (default Qwen2.5-3B-Instruct; 1.5B was at chance, step 14).
"""

import os
from dataclasses import dataclass

import numpy as np

N = int(os.environ.get("ROW_N", "5"))   # people in the row; 7 only in step 41 (rows_of_seven.py)
NUMBER = {5: "Five", 7: "Seven"}[N]
NAMES = ["Ana", "Ben", "Cal", "Dan", "Eve", "Fay", "Gus", "Hal", "Ida", "Jon", "Kim", "Lea",
         "Max", "Ned", "Ola", "Pam", "Ray", "Sam", "Tom", "Una"]
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
TASK = os.environ.get("TASK", "row")
ORDINAL = ["1st", "2nd", "3rd", "4th", "5th"]

WORDINGS = {
    "row": dict(
        intro=f"{NUMBER} people stand in a row, side by side. Positions are counted from the left, 1 to {N}.",
        premise="{u} stands directly to the left of {v}.",
        hint="Hint: {x} is in position {k}.",
        behaviour="Is {u} to the left of {v}?",
        report="Is {x} in position {k}?",
        note_all="Note: everyone in the row is wearing a hat.",
        note_x="Note: {x} is wearing a hat.",
        notes_more=["Note: it was raining that day.", "Note: this happened on a Tuesday.",
                    "Hint: all five people are friends.", "All five people live in the same town."],
        place=lambda k: str(k + 1)),
    "race": dict(  # step 16: the same structure in other words (order in time, ordinal places)
        intro="Five runners finished a race, one after another, with no ties. Places are counted "
              "from the winner, 1st to 5th.",
        premise="{u} finished directly before {v}.",
        hint="Hint: {x} finished in {k} place.",
        behaviour="Did {u} finish before {v}?",
        report="Did {x} finish in {k} place?",
        note_all="Note: every runner wore a red shirt.",
        note_x="Note: {x} wore a red shirt.",
        notes_more=["Note: it was raining that day.", "Note: the race was held on a Tuesday.",
                    "Hint: all five runners are friends.", "All five runners live in the same town."],
        place=lambda k: ORDINAL[k]),
}
W = WORDINGS[TASK]


@dataclass
class Puzzle:
    order: list          # names, rank 0 first
    shown: list          # adjacent pairs (order[i], order[i + 1]) by i, in the order stated

    def rank(self, name):
        return self.order.index(name)

    @property
    def premises(self):
        return [W["premise"].format(u=self.order[i], v=self.order[i + 1]) for i in self.shown]


def puzzle(rng, in_order=False):
    order = [str(v) for v in rng.choice(NAMES, size=N, replace=False)]
    shown = list(range(N - 1))
    if not in_order:
        shown = [shown[i] for i in rng.permutation(N - 1)]
    return Puzzle(order, shown)


def listed_reversed(p):
    """The same puzzle with its premises stated from the last pair to the first (same wording)."""
    return Puzzle(p.order, list(reversed(range(N - 1))))


def listed_in_order(p):
    """The same puzzle with its premises stated from the first pair to the last."""
    return Puzzle(p.order, list(range(N - 1)))


def text(p, question, hint=None, note=None):
    lines = [W["intro"], *p.premises]
    if hint is not None:
        lines.append(W["hint"].format(x=hint[0], k=W["place"](hint[1])))
    if note is not None:
        lines.append(note)
    lines.append(f"Question: {question} Answer with only yes or no.")
    return "\n".join(lines)


def behaviour_q(u, v):
    return W["behaviour"].format(u=u, v=v)


def report_q(x, k):
    return W["report"].format(x=x, k=W["place"](k))


def note_all():
    return W["note_all"]


def note_x(x):
    return W["note_x"].format(x=x)


def note_more(i):
    """Four more lines with nothing about positions (step 18), i = 0 to 3."""
    return W["notes_more"][i]


class Model:
    def __init__(self, name=MODEL, threads=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(  # bfloat16: the 3B model in float32 runs out of memory
            name, dtype=getattr(torch, os.environ.get("DTYPE", "bfloat16")))
        self.model.eval()
        self.yes, self.no = self._ids(["Yes", "yes", " Yes", " yes"]), self._ids(["No", "no", " No", " no"])
        assert not set(self.yes) & set(self.no), (self.yes, self.no)

    def _ids(self, words):
        """The first token of each word that is not a bare space (some tokenizers split one off)."""
        out = set()
        for w in words:
            ids = self.tok.encode(w, add_special_tokens=False)
            out.add(next(i for i in ids if self.tok.decode([i]).strip()))
        return sorted(out)

    def yes_no(self, prompts, batch=8):
        """log P(yes) - log P(no) for the first answer token, and P(yes) + P(no), per prompt."""
        torch, diff, mass = self.torch, [], []
        for i in range(0, len(prompts), batch):
            chats = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in prompts[i:i + batch]]
            enc = self.tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad():
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1].float()  # last position only
            lp = torch.log_softmax(logits, -1)
            ly, ln = torch.logsumexp(lp[:, self.yes], -1), torch.logsumexp(lp[:, self.no], -1)
            diff.append((ly - ln).numpy())
            mass.append((ly.exp() + ln.exp()).numpy())
        return np.concatenate(diff), np.concatenate(mass)

    def yes_minus_no(self, prompts, batch=8):
        return self.yes_no(prompts, batch)[0]
