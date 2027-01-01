"""Read and edit the residual stream of an open-weight causal language model (CPU or GPU)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Edit:
    """Add ``delta`` [B, T, d] to the output of block ``layer`` (1 = after the first block)."""
    layer: int
    delta: torch.Tensor


class LM:
    def __init__(self, path: str, threads: int | None = None, random_init: bool = False):
        if threads:
            torch.set_num_threads(threads)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        if random_init:
            from transformers import AutoConfig
            torch.manual_seed(0)
            self.model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(path), dtype=torch.bfloat16)
        else:
            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16)
        self.model.eval().to(self.device)
        self.blocks = self.model.model.layers
        self.n_layers, self.d = len(self.blocks), self.model.config.hidden_size
        self._edits: list[Edit] = []
        for i, b in enumerate(self.blocks):
            b.register_forward_hook(self._hook(i + 1))

    def _hook(self, layer):
        def fn(_, __, out):
            h = out[0] if isinstance(out, tuple) else out
            hit = False
            for e in self._edits:
                if e.layer == layer and e.delta.shape[1] == h.shape[1]:      # the prompt, not later generated tokens
                    h, hit = h + e.delta.to(h.dtype).to(h.device), True
            if hit:
                return (h, *out[1:]) if isinstance(out, tuple) else h
        return fn

    # ------------------------------------------------------------------ text
    def chat(self, turns: list[tuple[str, str]] | str, open_reply: str = "") -> str:
        """Chat-formatted prompt, thinking disabled, ending where the assistant starts to speak."""
        if isinstance(turns, str):
            turns = [("user", turns)]
        msgs = [{"role": r, "content": c} for r, c in turns]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                            enable_thinking=False) + open_reply

    def batch(self, prompts):
        e = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False,
                     return_offsets_mapping=True)
        off = e.pop("offset_mapping").numpy()
        return {k: v.to(self.device) for k, v in e.items()}, off

    @staticmethod
    def span(off: np.ndarray, start: int, end: int) -> np.ndarray:
        """Token mask for characters [start, end) of one prompt."""
        return (off[:, 1] > start) & (off[:, 0] < end) & (off[:, 1] > off[:, 0])

    # --------------------------------------------------------------- forward
    @torch.no_grad()
    def hidden(self, prompts, layers, bs=16):
        """Yield (index, offsets [T,2], {layer: [T, d] float32}) for every prompt."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            e, off = self.batch([prompts[i] for i in ids])
            hs = self.model.model(**e, output_hidden_states=True).hidden_states
            hs = {l: self._resid(hs, l).float().cpu().numpy() for l in layers}
            for r, i in enumerate(ids):
                yield i, off[r], {l: hs[l][r] for l in layers}

    def _resid(self, hs, l):
        return hs[l]   # the last entry is after the final norm; callers stay below it

    def first_ids(self, option: str) -> list[int]:
        forms = {option, option[0].upper() + option[1:], " " + option, " " + option[0].upper() + option[1:]}
        return sorted({self.tok.encode(f, add_special_tokens=False)[0] for f in forms})

    def _set(self, ids, off, edits):
        per = {}
        for r, i in enumerate(ids):
            for layer, delta in edits(i, off[r]) or ():
                per.setdefault(layer, torch.zeros(len(ids), off.shape[1], self.d))[r] += torch.as_tensor(delta)
        self._edits = [Edit(l, v) for l, v in per.items()]

    @torch.no_grad()
    def write(self, prompts, edits=None, max_new_tokens=40, bs=12):
        """Greedy continuation, with the edit applied to the prompt only."""
        out = []
        for s in range(0, len(prompts), bs):
            ids = list(range(s, min(s + bs, len(prompts))))
            e, off = self.batch([prompts[i] for i in ids])
            if edits is not None:
                self._set(ids, off, edits)
            try:
                g = self.model.generate(**e, max_new_tokens=max_new_tokens, do_sample=False,
                                        pad_token_id=self.tok.pad_token_id)
            finally:
                self._edits = []
            out += self.tok.batch_decode(g[:, e["input_ids"].shape[1]:], skip_special_tokens=True)
        return [t.strip() for t in out]

    @torch.no_grad()
    def choose(self, prompts, options, edits=None, bs=16):
        """Log-probability of each option's first token. ``edits(i, offsets) -> [(layer, [T,d])]``."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            e, off = self.batch([prompts[i] for i in ids])
            self._edits = []
            if edits is not None:
                self._set(ids, off, edits)
            try:
                lp = self.model(**e, logits_to_keep=1).logits[:, -1].float().log_softmax(-1).cpu()
            finally:
                self._edits = []
            for r, i in enumerate(ids):
                res[i] = np.array([float(lp[r, self.first_ids(o)].logsumexp(0)) for o in options[i]])
        return res
