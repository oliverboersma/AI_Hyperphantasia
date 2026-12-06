"""The row task in text, for a small open language model (step 14 of docs/REVIEW_PLAN.md).

Five people stand in a row. The prompt states the four adjacent pairs ("Ana stands directly to the
left of Ben."), shuffled or in left-to-right order, and optionally a hint ("Hint: Ana is in
position 3."). Then one question, answered yes or no, read from the next-token logits with no
chain of thought:
  behaviour  "Is Ana to the left of Cal?"
  report     "Is Ana in position 3?"
Positions are 1 to 5 in the text and ranks 0 to 4 in the code.
"""

import os
from dataclasses import dataclass

import numpy as np

N = 5
NAMES = ["Ana", "Ben", "Cal", "Dan", "Eve", "Fay", "Gus", "Hal", "Ida", "Jon", "Kim", "Lea",
         "Max", "Ned", "Ola", "Pam", "Ray", "Sam", "Tom", "Una"]
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")  # 1.5B was at chance (step 14)


@dataclass
class Puzzle:
    order: list          # names, left to right
    premises: list       # premise sentences, in the order shown

    def rank(self, name):
        return self.order.index(name)


def puzzle(rng, in_order=False):
    order = [str(v) for v in rng.choice(NAMES, size=N, replace=False)]
    prem = [f"{order[i]} stands directly to the left of {order[i + 1]}." for i in range(N - 1)]
    if not in_order:
        prem = [prem[i] for i in rng.permutation(N - 1)]
    return Puzzle(order, prem)


def listed_reversed(p):
    """The same puzzle with its premises listed from right to left (same wording)."""
    return Puzzle(p.order, [f"{p.order[i]} stands directly to the left of {p.order[i + 1]}."
                            for i in reversed(range(N - 1))])


def listed_in_order(p):
    """The same puzzle with its premises listed from left to right."""
    return Puzzle(p.order, [f"{p.order[i]} stands directly to the left of {p.order[i + 1]}."
                            for i in range(N - 1)])


def text(p, question, hint=None, note=None):
    lines = ["Five people stand in a row, side by side. Positions are counted from the left, 1 to 5.",
             *p.premises]
    if hint is not None:
        lines.append(f"Hint: {hint[0]} is in position {hint[1] + 1}.")
    if note is not None:
        lines.append(note)
    lines.append(f"Question: {question} Answer with only yes or no.")
    return "\n".join(lines)


def behaviour_q(u, v):
    return f"Is {u} to the left of {v}?"


def report_q(x, k):
    return f"Is {x} in position {k + 1}?"


class Model:
    def __init__(self, name=MODEL, threads=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(  # bfloat16: the 3B model in float32 runs out of memory
            name, dtype=getattr(torch, os.environ.get("DTYPE", "bfloat16")))
        self.model.eval()
        ids = lambda words: sorted({self.tok.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes, self.no = ids(["Yes", "yes", " Yes", " yes"]), ids(["No", "no", " No", " no"])

    def yes_minus_no(self, prompts, batch=8):
        """log P(yes) - log P(no) for the first answer token, one value per prompt."""
        torch, out = self.torch, []
        for i in range(0, len(prompts), batch):
            chats = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                                  add_generation_prompt=True) for p in prompts[i:i + batch]]
            enc = self.tok(chats, return_tensors="pt", padding=True)
            with torch.no_grad():
                logits = self.model(**enc).logits[:, -1].float()
            lp = torch.log_softmax(logits, -1)
            out.append((torch.logsumexp(lp[:, self.yes], -1) - torch.logsumexp(lp[:, self.no], -1)).numpy())
        return np.concatenate(out)
