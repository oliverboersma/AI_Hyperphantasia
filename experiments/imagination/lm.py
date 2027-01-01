"""A language model whose states (the output of each layer, at any token) can be read and changed."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class LM:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).eval()
        self.layers, self.edit, self.keep = self.m.model.layers, None, None
        for i, l in enumerate(self.layers):
            l.register_forward_hook(lambda mod, x, y, i=i: self._at(i, y))

    def _at(self, i, y):
        h = y[0] if isinstance(y, tuple) else y
        if self.edit and i in self.edit:
            h = self.edit[i](h)
        if self.keep is not None and i in self.keep_layers:
            self.keep[i] = h
        return (h, *y[1:]) if isinstance(y, tuple) else h

    def chat(self, story, question):
        """Token ids, and the token positions of the story, the question, and the end of the prompt (from the first token after the question on)."""
        t = self.tok.apply_chat_template([dict(role="user", content=f"{story}\n\n{question}")], tokenize=False, add_generation_prompt=True)
        e = self.tok(t, add_special_tokens=False, return_offsets_mapping=True)
        s, q = t.index(story), t.index(question)
        where = lambda a, b: [i for i, (x, y) in enumerate(e.offset_mapping) if y > a and x < b and y > x]
        return dict(ids=e.input_ids, text=t, spans=e.offset_mapping, story=where(s, s + len(story)), question=where(q, q + len(question)), end=where(q + len(question), len(t)),
                    at=lambda sub, last=True: where(*((lambda p: (p, p + len(sub)))((t.rindex if last else t.index)(sub)))))

    def run(self, prompts, edit=None, keep=(), size=16):
        """Log-probabilities of the next token [B, V] (float32), and {layer: [list of [T, d] per prompt]} for the layers in ``keep``.

        ``edit``: {layer: function(hidden [B, T, d], rows, shift [B])} where position p of prompt b sits at shift[b] + p."""
        out, kept = [], {k: [] for k in keep}
        for i in range(0, len(prompts), size):
            b = prompts[i:i + size]
            n = max(len(p["ids"]) for p in b)
            shift = [n - len(p["ids"]) for p in b]
            pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
            ids = torch.tensor([[pad] * s + p["ids"] for s, p in zip(shift, b)])
            att = torch.tensor([[0] * s + [1] * len(p["ids"]) for s, p in zip(shift, b)])
            self.keep, self.keep_layers = ({}, set(keep)) if keep else (None, ())
            self.edit = {l: (lambda h, f=f: f(h, range(i, i + len(b)), shift)) for l, f in edit.items()} if edit else None
            with torch.no_grad():
                out.append(self.m(input_ids=ids, attention_mask=att, logits_to_keep=1).logits[:, -1].float().log_softmax(-1).numpy())
            for k in keep:
                kept[k] += [h[s:].float().numpy() for s, h in zip(shift, self.keep[k])]
            self.edit = self.keep = None
        return np.concatenate(out), kept

    def many(self, prompts, E, edits, score, keep=(), size=16):
        """Each prompt is read once up to its last E tokens; those are then run under every edit.

        edits: {name: None or {layer: function(h [B, E, d] float32, rows) -> h}}. score(log-probabilities [B, V], rows) -> [B, ...] is all that is kept.
        Returns {name: [N, ...]} and, from the run with no edit, {layer: [N, E, d]}."""
        out, kept = {k: [None] * len(prompts) for k in edits}, {k: [None] * len(prompts) for k in keep}
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]["ids"]))
        for i in range(0, len(order), size):
            rows = order[i:i + size]
            ids = [prompts[r]["ids"] for r in rows]
            n = max(map(len, ids))
            x = torch.tensor([[pad] * (n - len(a)) + a for a in ids])
            att = torch.tensor([[0] * (n - len(a)) + [1] * len(a) for a in ids])
            pos = (att.cumsum(1) - 1).clamp(min=0)
            self.edit = self.keep = None
            with torch.no_grad():
                past = self.m(input_ids=x[:, :-E], attention_mask=att[:, :-E], position_ids=pos[:, :-E], use_cache=True, logits_to_keep=1).cache
                for name, edit in edits.items():
                    self.edit = {l: (lambda h, f=f: f(h.float(), rows).to(h.dtype)) for l, f in edit.items()} if edit else None
                    self.keep, self.keep_layers = ({}, set(keep)) if keep and not edit else (None, ())
                    lp = self.m(input_ids=x[:, -E:], attention_mask=att, position_ids=pos[:, -E:], cache=past, use_cache=True, logits_to_keep=1).logits[:, -1].float().log_softmax(-1).numpy()
                    past.crop(-E)
                    for r, v in zip(rows, score(lp, rows)):
                        out[name][r] = v
                    for k in (self.keep or ()):
                        for r, h in zip(rows, self.keep[k].float().numpy()):
                            kept[k][r] = h
                    self.edit = self.keep = None
        return {k: np.stack(v) for k, v in out.items()}, {k: np.stack(v) for k, v in kept.items()}


    def ask(self, stories, questions, score, edit=None, size=3, raw=False):
        """Every story is read once (under the edit, if there is one), and then asked all of its questions, each on its own. Only the story is edited.

        questions[i]: the questions of story i, the same number for all. edit: {layer: function(h [B, T, d] float32, rows, shift) -> h}, where token p of
        story b sits at shift[b] + p. raw: the questions are all the text that follows the story, further turns included. score(log-probabilities [V], story, question number) is all that is kept. Returns [stories, questions]."""
        mark = self.tok.apply_chat_template([dict(role="user", content="@@")], tokenize=False, add_generation_prompt=True)
        before, after = mark.split("@@")
        enc = lambda t: self.tok(t, add_special_tokens=False).input_ids
        pad, out = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id, []
        for i in range(0, len(stories), size):
            rows = list(range(i, min(i + size, len(stories))))
            ids, r = [enc(before + stories[b]) for b in rows], len(questions[0])
            n = max(map(len, ids))
            shift = [n - len(a) for a in ids]
            x, att = torch.tensor([[pad] * s + a for s, a in zip(shift, ids)]), torch.tensor([[0] * s + [1] * len(a) for s, a in zip(shift, ids)])
            self.keep, self.edit = None, {l: (lambda h, f=f: f(h.float(), rows, shift).to(h.dtype)) for l, f in edit.items()} if edit else None
            with torch.no_grad():
                past = self.m(input_ids=x, attention_mask=att, position_ids=(att.cumsum(1) - 1).clamp(min=0), use_cache=True, logits_to_keep=1).cache
                self.edit = None
                past.batch_repeat_interleave(r)
                q = [enc(t if raw else "\n\n" + t + after) for b in rows for t in questions[b]]                       # padded on the right; the last real token is read
                w = max(map(len, q))
                y = torch.tensor([a + [pad] * (w - len(a)) for a in q])
                att = torch.cat([att.repeat_interleave(r, 0), torch.tensor([[1] * len(a) + [0] * (w - len(a)) for a in q])], 1)
                h = self.m.model(input_ids=y, attention_mask=att, position_ids=(att.cumsum(1) - 1).clamp(min=0)[:, n:], cache=past, use_cache=True).last_hidden_state
                lp = self.m.lm_head(h[torch.arange(len(q)), torch.tensor([len(a) - 1 for a in q])]).float().log_softmax(-1).numpy()
            del past
            out += [[score(lp[j * r + k], b, k) for k in range(r)] for j, b in enumerate(rows)]
        return out

    def rest(self, *turns):
        """Everything after the story in a longer talk: the first question, a reply, a question, ... ending where the model is to speak."""
        t = [dict(role="user" if i % 2 == 0 else "assistant", content=("@@\n\n" if i == 0 else "") + x) for i, x in enumerate(turns)]
        return self.tok.apply_chat_template(t, tokenize=False, add_generation_prompt=True).split("@@")[1]

    def story(self, stories, keep, pool=None, size=16):
        """The states of the stories' tokens, nothing asked: {layer: list of [T, d]} (layer -1: the word embeddings), and the character span of every token.

        pool(states [T, d], story, spans): what to keep of each, if not everything (it saves memory)."""
        before = self.tok.apply_chat_template([dict(role="user", content="@@")], tokenize=False, add_generation_prompt=True).split("@@")[0]
        P = []
        for t in stories:
            e = self.tok(before + t, add_special_tokens=False, return_offsets_mapping=True)
            P.append(dict(ids=e.input_ids, spans=[(a - len(before), b - len(before)) for a, b in e.offset_mapping]))
        kept, pool = {k: [] for k in keep}, pool or (lambda h, i, spans: h)
        for i in range(0, len(P), size):
            for k, H in self.run(P[i:i + size], keep=[k for k in keep if k >= 0], size=size)[1].items():
                kept[k] += [np.array(pool(h, i + j, P[i + j]["spans"])) for j, h in enumerate(H)]
        if -1 in keep:
            E = self.m.model.embed_tokens.weight.detach()
            kept[-1] = [np.array(pool(E[p["ids"]].float().numpy(), i, p["spans"])) for i, p in enumerate(P)]
        return kept, [p["spans"] for p in P]


def put(values, where):
    """An edit that overwrites: values[row] is [P, d], where[row] the positions."""
    def f(h, rows, shift):
        h = h.clone()
        for j, r in enumerate(rows):
            if values[r] is not None and len(where[r]):
                h[j, [shift[j] + p for p in where[r]]] = torch.as_tensor(values[r], dtype=h.dtype)
        return h
    return f


def add(values, where):
    """An edit that adds: values[row] is [d] or [P, d]."""
    def f(h, rows, shift):
        h = h.clone()
        for j, r in enumerate(rows):
            if values[r] is not None and len(where[r]):
                h[j, [shift[j] + p for p in where[r]]] += torch.as_tensor(values[r], dtype=h.dtype)
        return h
    return f
