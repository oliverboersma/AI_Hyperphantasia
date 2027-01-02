"""Step 76 of docs/REVIEW_PLAN.md: does the memory palace help a learner to remember a process?

    python memory.py check               no model: the material, the three ways of study, their length
    python memory.py learn OUT WAY SEED  WAY is list, told or palace; study, with six exams from memory on the way; saves and resumes
    python memory.py gate OUT            no model: is the list neither too easy nor too hard?
    python memory.py score OUT           no model

A learner (Phi-4-mini with a fresh add-on) studies 60 made-up processes. The text is then gone: at the exam it hears only the name and has to recite how the process goes.
Every way of study gets the same number of words to learn from, so a short list is seen more often than a long route.
"""
import json, os, random, re, sys, time

import numpy as np

from own import loss_of
from path_test import load
from pupils import Pupil
from hyperphantasia import PhantasiaLoop
from hyperphantasia.backends.offline import OfflineBackend

WAYS, SMOKE = ("list", "told", "palace"), bool(os.environ.get("SMOKE"))
N, PRACTICE, EXAM = 8, 24, 36
STUDY, DRILL, EXAMS, LR, WARM, KEEP = 1250, 90, (2, 4, 6) if SMOKE else (24, 48, 72, 96, 144, 216), 3e-4, 10, 12              # tokens to learn per step, from study and from practice questions; the steps after which an exam is held
DO = dict(cut="cut", wash="washed", paint="painted", fold="folded", heat="heated", weigh="weighed", mark="marked", tie="tied", polish="polished", soak="soaked", crush="crushed", label="labelled",
          bend="bent", dry="dried", stack="stacked", drill="drilled", grease="greased", wrap="wrapped", scrub="scrubbed", trim="trimmed", count="counted", oil="oiled", press="pressed", rinse="rinsed")
WHAT = "rope lamp board wire stone sheet pipe brush cloth plate wheel strap tile spring basket hook ribbon panel tube bolt cork blade cable frame".split()
A, B = "vel dor mik tas ron pel gam lor sut nev bri kal fen hob zan wil".split(), "mar tin osk ule ard ben ita orn eck um".split()


def material(seed):
    rng, out = random.Random(7600 + seed), []
    names = rng.sample([a + b for a in A for b in B], PRACTICE + EXAM)
    for i, name in enumerate(names):
        S = [(v, w) for v, w in zip(rng.sample(list(DO), N), rng.sample(WHAT, N))]
        out.append(dict(name=name.capitalize(), exam=i >= PRACTICE, steps=[f"{v} the {w}" for v, w in S], leaves=[f"{DO[v]} {w}" for v, w in S]))
    return out


def study(p, way):
    """The engine writes the route, as `python -m hyperphantasia` shows it. The other two say the same process with less."""
    C = [s.capitalize() for s in p["steps"]]
    if way == "list":
        return "\n".join(f"{i + 1}. {s}." for i, s in enumerate(C))
    need = ["nothing"] + p["leaves"][:-1]
    if way == "told":
        return "\n".join(f"{i + 1}. {s}. Needs {need[i]}; leaves {p['leaves'][i]}." for i, s in enumerate(C))
    text = "Process: " + p["name"] + "\n" + "\n".join(f"{i + 1}. {s} — " + (f"needs: {need[i]}; " if i else "") + f"makes: {p['leaves'][i]}" for i, s in enumerate(C)) + f"\nGoal: {p['leaves'][-1]}"
    im = PhantasiaLoop().think(OfflineBackend().envision(text))
    return re.sub(r"^ +", "", next(c for c in im.channels if c.name == "palace").rendering, flags=re.M)


def ask(p, i, j=None, rng=None):
    if j is None:
        return f"In the {p['name']} process, what comes right after \"{p['steps'][i]}\"?", p["steps"][i + 1]
    a, b = rng.sample((i, j), 2)
    return f"In the {p['name']} process, which comes first: \"{p['steps'][a]}\" or \"{p['steps'][b]}\"?", p["steps"][min(i, j)]


def questions(p, seed):
    rng = random.Random(f"{p['name']} {seed}")
    P = [(i, j) for i in range(N) for j in range(i + 1, N)]
    return [("order", j - i, *ask(p, i, j, rng)) for i, j in rng.sample(P, 12)] + [("next", 1, *ask(p, i)) for i in range(N - 1)]


def check():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct")
    M = material(1)
    print(len(M), "processes;", len({p["name"] for p in M}), "names; exam questions", sum(len(questions(p, 1)) for p in M if p["exam"]))
    for w in WAYS:
        n = [len(tok(study(p, w)).input_ids) for p in M]
        print(f"\n{w}: {np.mean(n):.0f} tokens, so each process is studied about {EXAMS[-1] * STUDY / np.mean(n) / len(M):.0f} times\n{study(M[30], w)[:700]}")
    for q in questions(M[30], 1)[::4]:
        print(q)


def learn(out, way, seed):
    os.environ["ONEDNN_PRIMITIVE_CACHE_CAPACITY"] = "16"
    import ctypes, torch
    trim, seed = ctypes.CDLL("libc.so.6").malloc_trim, int(seed)
    f, ck = f"{out}.{way}.{seed}.exam.jsonl", f"{out}.{way}.{seed}.keep.pt"
    done = {r["at"] for r in load(f)}
    if len(done) == len(EXAMS):
        return
    M, u = material(seed), Pupil(seed=760 + seed)
    tok = u.tok
    lesson = lambda q, a: (len(e := tok(u.chat(q), add_special_tokens=False).input_ids), e + tok(a + "<|end|>", add_special_tokens=False).input_ids)
    texts = [lesson(f"How does the {p['name']} process go?", study(p, way)) for p in M]

    def stream(make, room, rng):
        """Batches of about `room` learned tokens; everything once before anything twice."""
        todo = []
        while True:
            b, n = [], 0
            while n < room:
                if not todo:
                    todo = make()
                    rng.shuffle(todo)
                b.append(todo.pop())
                n += len(b[-1][1]) - b[-1][0]
            yield b
    r1, r2 = random.Random(seed), random.Random(seed + 50)
    drill = lambda: [lesson(q, a) for p in M if not p["exam"] for i in range(N) for q, a in ([ask(p, i)] if i < N - 1 else []) + [ask(p, *sorted(r2.sample(range(N), 2)), r2)]]
    one, two = stream(lambda: list(texts), STUDY, r1), stream(drill, DRILL, r2)
    par = [q for q in u.m.parameters() if q.requires_grad]
    opt, s0, t0, L = torch.optim.AdamW(par, lr=LR, weight_decay=0.0), 0, time.time(), []
    if os.path.exists(ck):
        k = torch.load(ck)
        u.put(k["addon"]), opt.load_state_dict(k["opt"])
        s0 = k["step"]
        print(f"{way} {seed}: going on from step {s0}", flush=True)
    last = s0
    for s in range(EXAMS[-1] + 1):
        if s in EXAMS and s >= s0 and s not in done:
            exam(u, M, way, seed, s, f)
        if s == EXAMS[-1]:
            break
        both = [next(one), next(two)]                                                     # drawn also when skipped, so that going on gives the same lessons
        if s < s0:
            continue
        for g in opt.param_groups:
            g["lr"] = LR * min(1, (s + 1) / WARM)
        for B in both:
            B.sort(key=lambda b: len(b[1]))
            G = [[]]
            for b in B:
                if G[-1] and len(b[1]) * (len(G[-1]) + 1) > 1000:
                    G.append([])
                G[-1].append(b)
            total = sum(len(b[1]) - b[0] for b in B)
            for g in G:
                n = max(len(b[1]) for b in g)
                x = torch.tensor([b[1] + [tok.pad_token_id] * (n - len(b[1])) for b in g])
                y = torch.tensor([[-100] * b[0] + b[1][b[0]:] + [-100] * (n - len(b[1])) for b in g])
                m = torch.tensor([[1] * len(b[1]) + [0] * (n - len(b[1])) for b in g])
                w = 1.0 if B is both[0] else 0.3
                L.append((B is both[0], float(loss_of(u, x, m, y, total / w, torch)) / w))
                trim(0)
        torch.nn.utils.clip_grad_norm_(par, 1.0)
        opt.step(), opt.zero_grad()
        if (s + 1) % KEEP == 0 or s + 1 in EXAMS:
            torch.save(dict(addon=u.addon(), opt=opt.state_dict(), step=s + 1), ck + ".tmp")
            os.replace(ck + ".tmp", ck)
            n = s + 1 - last
            print(f"{way} {seed} step {s + 1}/{EXAMS[-1]}: loss per token in study {sum(l for k, l in L if k) / n:.3f}, in practice questions {sum(l for k, l in L if not k) / n:.3f}; {time.time() - t0:.0f}s", flush=True)
            L, last = [], s + 1
    torch.save(u.addon(), f"{out}.{way}.{seed}.addon.pt")
    os.remove(ck)


def exam(u, M, way, seed, at, f):
    """Recite every process that was only studied. At the last exam also the questions, answered at once and after the learner's own recital."""
    torch, tok, t0 = u.torch, u.tok, time.time()
    tok.padding_side = "left"

    def write(asks, size, room):
        out = []
        for i in range(0, len(asks), size):
            x = tok(asks[i:i + size], return_tensors="pt", padding=True, add_special_tokens=False)
            with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
                o = u.m.generate(**x, max_new_tokens=room, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)[:, x["input_ids"].shape[1]:]
            out += [tok.decode(z, skip_special_tokens=True).strip() for z in o]
        return out
    E = [p for p in M if p["exam"]][::12 if SMOKE else 1]
    how = lambda p: f"How does the {p['name']} process go?"
    told = write([u.chat(how(p)) for p in E], 12, 20 + max(len(tok(study(p, way)).input_ids) for p in E))
    out = [dict(process=p["name"], kind="recite", steps=p["steps"], reply=r) for p, r in zip(E, told)]
    if at == EXAMS[-1]:
        Q = [dict(process=p["name"], kind=k, apart=d, q=q, a=a, told=r) for p, r in zip(E, told) for k, d, q, a in questions(p, seed)]
        out += [dict({k: v for k, v in r.items() if k != "told"}, mode="at once", reply=z) for r, z in zip(Q, write([u.chat(r["q"]) for r in Q], 48, 10))]
        after = [u.chat(how(next(p for p in E if p["name"] == r["process"]))) + r["told"] + "<|end|>" + u.chat(r["q"]) for r in Q]
        out += [dict({k: v for k, v in r.items() if k != "told"}, mode="after reciting", reply=z) for r, z in zip(Q, write(after, 24, 10))]
    with open(f, "a") as h:
        h.write("".join(json.dumps(dict(r, way=way, seed=seed, at=at)) + "\n" for r in out))
    say = lambda k, m: np.mean([right(r) for r in out if r["kind"] == k and r.get("mode") == m])
    R = np.array([recall(r) for r in out if r["kind"] == "recite"]).mean(0)
    print(f"{way} {seed} exam at {at}: recited order {R[0]:.3f}, next {R[1]:.3f}"
          + "".join(f"; {m}: order {say('order', m):.3f}, next {say('next', m):.3f}" for m in ("at once", "after reciting") if at == EXAMS[-1]) + f"; {time.time() - t0:.0f}s", flush=True)


def recall(r):
    """Of all 28 pairs of steps, the share recited in the right order; of the 7 neighbours, the share recited one right after the other. Only the first thing to do on each numbered line counts."""
    S = []
    for l in r["reply"].lower().split("\n"):
        m = re.match(r"\s*\d+\.\s*(?:at the [a-z ]+: )?([a-z]+ the [a-z]+)", l)
        if m and m[1] not in S:
            S.append(m[1])
    at = [S.index(s) if s in S else None for s in r["steps"]]
    P = [(i, j) for i in range(N) for j in range(i + 1, N)]
    return (sum(at[i] is not None and at[j] is not None and at[i] < at[j] for i, j in P) / len(P),
            sum(at[i] is not None and at[i + 1] == at[i] + 1 for i in range(N - 1)) / (N - 1))


def right(r):
    return r["reply"].lower().strip(' ".') == r["a"]


def flip(x, y, n=20000):
    """One-sided: is x higher than y? The two ways are swapped process by process, by chance."""
    d = x - y
    g = np.random.default_rng(7605).integers(0, 2, (n, len(d))) * 2 - 1
    return d.mean(), (1 + ((g * d).mean(1) >= d.mean() - 1e-12).sum()) / (n + 1)


def rows(out, *kinds):
    import glob
    return [r for f in sorted(glob.glob(out + ".*.exam.jsonl")) for r in load(f) if r["kind"] in kinds]


def gate(out):
    v = np.mean([recall(r)[0] for r in rows(out, "recite") if r["way"] == "list" and r["seed"] == 1])
    print(f"gate: the list learner recites {v:.3f} of the order, mean of the exams; allowed 0.10 to 0.90", flush=True)
    sys.exit(not .1 <= v <= .9)


def score(out):
    R, Q = rows(out, "recite"), rows(out, "order", "next")
    seeds, at = sorted({r["seed"] for r in R}), sorted({r["at"] for r in R})
    keys = sorted({(r["seed"], r["process"]) for r in R})
    G = {(r["way"], r["at"], r["seed"], r["process"]): recall(r) for r in R}
    V = {w: np.array([[G[w, s, *q] for s in at] for q in keys]) for w in WAYS}               # process, exam, (order, next)
    print(f"{len(keys)} processes in {len(seeds)} runs")
    for k, name in enumerate(("order", "next")):
        for w in WAYS:
            print(f"  recited {name:6s}{w:7s} all exams {V[w][:, :, k].mean():.3f} | " + ", ".join(f"after {s}: {V[w][:, i, k].mean():.3f}" for i, s in enumerate(at))
                  + " | runs " + ", ".join(f"{V[w][[q[0] == s for q in keys], :, k].mean():.3f}" for s in seeds))
    A = {}
    for r in Q:
        A.setdefault((r["way"], r["kind"], r["mode"], r["seed"], r["process"]), []).append(right(r))
    ans = lambda w, k, m: np.array([np.mean(A[w, k, m, *q]) for q in keys])
    for k in ("order", "next"):
        for w in WAYS:
            print(f"  last exam, {k:6s}{w:7s} " + ", ".join(f"{m} {ans(w, k, m).mean():.3f}" for m in ("at once", "after reciting")))
    mean = lambda w, k: V[w][:, :, k].mean(1)
    T = {"M1 the route beats the list on order": flip(mean("palace", 0), mean("list", 0)), "M2 the route beats the list on next": flip(mean("palace", 1), mean("list", 1)),
         "M3 the route beats the same facts without the route on order": flip(mean("palace", 0), mean("told", 0)),
         "M4 order questions: answering after reciting beats answering at once": flip(*(np.mean([ans(w, "order", m) for w in WAYS], 0) for m in ("after reciting", "at once")))}
    alive = True
    for i, k in enumerate(sorted(T, key=lambda k: T[k][1])):
        alive = alive and T[k][1] < .05 / (len(T) - i)
        print(f"  {k}: {T[k][0]:+.3f}, p = {T[k][1]:.2g}: {'holds' if alive else 'fails'}")


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
