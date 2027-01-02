"""Step 66, part A, of docs/REVIEW_PLAN.md: does thinking with a mental model help a small language model?

    python path_test.py pilot OUT          'words' at sizes 4, 5, 6 and 8 (24 puzzles each), then every way at the chosen size
    python path_test.py run OUT SIZE       150 new puzzles, four ways
    python path_test.py swap OUT           change the drawn row and let the model finish (M3)
    python path_test.py score OUT [OUT2]   no model needed; OUT.test.jsonl and OUT.swap.jsonl
MODEL picks the model. Every stage saves after each batch and resumes. Replies are greedy.
"""
import json, os, random, re, sys, time
import numpy as np
from puzzles import draw, engine

MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-3B-Instruct")
ROOM, BATCH, SIZES = 600, 24, (4, 5, 6, 8)
END = "\n\nEnd with exactly these two lines:\nAnswer: yes, no or can't tell\nSure: how sure you are, from 0% to 100%"
OPEN = " The facts may not settle the question. If yes and no could both be true, the answer is can't tell."
WAYS = dict(
    straight="Answer at once, without any explanation." + OPEN + END,
    words="Think step by step in words. Work out what follows from the facts. Then check whether the opposite answer would also fit every fact." + OPEN + END,
    picture="Think by drawing. First draw one row with all the things in it that fits every fact, like this:\nRow 1: first, second, third\n"
            "Then try to draw a second row that also fits every fact but gives the opposite answer:\nRow 2: first, second, third" + OPEN + END,
    outside="Do not answer the question. Only list the facts, one on each line, as\nleft thing < right thing\nwhere the left thing is further left. "
            "Use one word for each thing. Then stop.")


def ask(p, way):
    return p["text"] + "\n\n" + WAYS[way]


def parse(t):
    """The last stated answer, and how sure."""
    a = re.findall(r"answer(?:\s+is)?\W{0,6}(yes\b(?!, no)|no\b|can['’]?t tell|cannot tell|can not tell)", t, re.I)
    s = re.findall(r"(?:sure|certainty|confidence)(?: level)?\W{0,6}(\d{1,3})\s*%", t, re.I) or re.findall(r"(\d{1,3})\s*% (?:sure|certain|confiden)", t, re.I)
    a = a[-1].lower() if a else None
    return ("can't tell" if a and a.startswith("can") else a), (min(int(s[-1]), 100) / 100 if s else None)


def facts(t):
    return [(a.lower(), b.lower()) for a, b in re.findall(r"^[\W\d]*(?:the )?([a-z]+)\s*<\s*(?:the )?([a-z]+)\W*$", t, re.I | re.M)]


TAG = r"(?:[ \t]*\([A-Za-z]{1,3}\))?"                                          # models often write "Fork (F)"
ITEM = rf"[ \t]*(?:[-*•]|\d+[.)])[ \t]+\**(?:the )?([a-z]+)\**{TAG}\**[ \t]*(?:\n|$)"


def rows(t):
    """The rows the model drew, with where each starts and ends in the text: on one line, or as a list with one thing on each line.
    Lists and tags were added after the practice puzzles and before any test reply was looked at."""
    out = []
    for m in re.finditer(r"row\s*([12])\W*?:\W*?([a-z][^\n]*)", t, re.I):
        names = [re.sub(r"^(the|a)\s+", "", re.sub(TAG + r"\W*$", "", x).strip(" .*`'\"[]()_").lower()) for x in re.split(r",|<|->|→|\|", m[2])]
        if len(names) >= 3 and all(re.fullmatch(r"[a-z]+", x) for x in names):
            out.append((int(m[1]), names, m.start(2), m.end(2)))
    for m in re.finditer(rf"row\s*([12])\b[^\n]*\n\s*?((?:{ITEM}){{3,}})", t, re.I):
        out.append((int(m[1]), [x.lower() for x in re.findall(ITEM, m[2], re.I)], m.start(2), m.start(2) + len(m[2].rstrip())))
    return sorted(out, key=lambda q: q[2])


def verdict(p, way, t):
    if way != "outside":
        return parse(t)
    f = facts(t)
    if not f:
        return None, None
    return engine(f, p["a"], p["b"])


class Model:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(MODEL)
        self.m = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).eval()
        self.tok.padding_side = "left"
        self.tok.pad_token = self.tok.pad_token or self.tok.eos_token

    def write(self, asks, starts=None, room=ROOM):
        """Greedy replies; `starts` are words already put in the model's mouth."""
        tok, torch = self.tok, self.torch
        t = [tok.apply_chat_template([dict(role="user", content=a)], tokenize=False, add_generation_prompt=True) for a in asks]
        x = tok([a + b for a, b in zip(t, starts or [""] * len(t))], return_tensors="pt", padding=True, add_special_tokens=False)
        k = x["input_ids"].shape[1]

        class Done:
            def __call__(s, ids, scores, **kw):
                return torch.tensor([bool(re.search(r"answer\W{0,6}\w[^\n]*\n+\W*sure\W{0,6}\d{1,3}\s*%", tok.decode(r[max(k, len(r) - 40):], skip_special_tokens=True), re.I)) for r in ids])
        from transformers import StoppingCriteriaList
        with torch.no_grad():
            o = self.m.generate(**x, max_new_tokens=room, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id, stopping_criteria=StoppingCriteriaList([Done()]))
        n = [int((r[k:] != tok.pad_token_id).sum()) for r in o]
        return [tok.decode(r[k:], skip_special_tokens=True) for r in o], n


def load(f):
    return [json.loads(l) for l in open(f)] if os.path.exists(f) else []


def go(md, f, jobs, room=ROOM):
    """jobs: dicts with an id, a way and a puzzle; maybe a start. Appends the replies to f."""
    done = {r["id"] for r in load(f)}
    B = [jobs[i:i + BATCH] for i in range(0, len(jobs), BATCH)]             # fixed batches, so a resumed run gives the same replies
    t0 = time.time()
    for n, b in enumerate(B):
        if all(j["id"] in done for j in b):
            continue
        t, k = md.write([ask(j["p"], j["way"]) for j in b], [j.get("start", "") for j in b], room)
        with open(f, "a") as h:
            h.write("".join(json.dumps({**j, "reply": r, "tokens": c, "model": MODEL}) + "\n" for j, r, c in zip(b, t, k)))
        v = [verdict(j["p"], j["way"], j.get("start", "") + r)[0] for j, r in zip(b, t)]
        print(f"{b[0]['way']} batch {n + 1}/{len(B)}: right {sum(a == j['p']['key'] for a, j in zip(v, b))}/{len(b)}, no answer {v.count(None)}, longest {max(k)}; {time.time() - t0:.0f}s", flush=True)


def pilot(out):
    md, f = Model(), out + ".pilot.jsonl"
    P = {n: draw(6600 + n, (n,), 8) for n in SIZES}
    go(md, f, [dict(id=f"words-{n}-{i}", way="words", p=p) for n in SIZES for i, p in enumerate(P[n])])
    R = load(f)
    acc = {n: np.mean([verdict(r["p"], "words", r["reply"])[0] == r["p"]["key"] for r in R if r["way"] == "words" and r["p"]["n"] == n]) for n in SIZES}
    n = min(SIZES, key=lambda k: (abs(acc[k] - .6), k))
    print("words, right by size: " + ", ".join(f"{k}: {v:.2f}" for k, v in acc.items()) + f"; chosen size {n}: {'passes' if .4 <= acc[n] <= .85 else 'FAILS'} (40 to 85%)")
    go(md, f, [dict(id=f"{w}-{n}-{i}", way=w, p=p) for w in ("straight", "picture", "outside") for i, p in enumerate(P[n])])
    for w in WAYS:
        r = [r for r in load(f) if r["way"] == w and r["p"]["n"] == n]
        v = [verdict(x["p"], w, x["reply"])[0] for x in r]
        print(f"  {w:9s} right {np.mean([a == x['p']['key'] for a, x in zip(v, r)]):.2f}, readable {np.mean([a is not None for a in v]):.2f}, tokens {np.median([x['tokens'] for x in r]):.0f}"
              + (f", drew row 1 {np.mean([any(q[0] == 1 for q in rows(x['reply'])) for x in r]):.2f}" if w == "picture" else ""), flush=True)


def run(out, n):
    P = draw(6650, (int(n),), 50)
    go(Model(), out + ".test.jsonl", [dict(id=f"{w}-{i}", way=w, i=i, p=p) for w in WAYS for i, p in enumerate(P)])


def swapped(t, a, b, x, y):
    """The reply up to the end of its first row, with two things in that row changed places."""
    k, names, s, e = next(q for q in rows(t) if q[0] == 1)
    row = t[s:e]
    tag = {n: re.search(rf"\b{n}\b({TAG})", row, re.I)[1] for n in (x, y)}                # a thing takes its tag along
    return t[:s] + re.sub(rf"\b({x}|{y})\b{TAG}", lambda m: (y + tag[y]) if m[1].lower() == x else (x + tag[x]), row, flags=re.I) + "\n"


def swap(out):
    """'ask': the two asked-about things change places in the drawn row. 'other': two other things do. 'same': nothing does."""
    rng, jobs = random.Random(6660), []
    R = [r for r in load(out + ".test.jsonl") if r["way"] == "picture" and parse(r["reply"])[0]]
    for r in rng.sample(R, len(R)):
        q = [q for q in rows(r["reply"]) if q[0] == 1]
        a, b = r["p"]["a"], r["p"]["b"]
        if not q or len(set(q[0][1])) != r["p"]["n"] or not {a, b} <= set(q[0][1]) or q[0][1].index(a) == q[0][1].index(b):
            continue
        x, y = rng.sample([k for k in q[0][1] if k not in (a, b)], 2)
        t = r["reply"]
        for kind, s in (("ask", swapped(t, a, b, a, b)), ("other", swapped(t, a, b, x, y)), ("same", t[:q[0][3]] + "\n")):
            jobs.append(dict(id=f"{kind}-{r['i']}", way="picture", kind=kind, i=r["i"], p=r["p"], start=s))
        if len(jobs) == 180:
            break
    jobs = sorted(jobs, key=lambda j: j["kind"])
    print(f"{len(jobs) // 3} replies with a full first row", flush=True)
    go(Model(), out + ".swap.jsonl", jobs)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        from path_score import score
        score(*sys.argv[2:])
    else:
        globals()[sys.argv[1]](*sys.argv[2:])
