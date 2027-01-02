"""Step 40 of docs/REVIEW_PLAN.md: the outside check again, from questions chosen on separate puzzles.

Six families of yes/no questions about x, each implying a class for x (0 left end, 1 inside, 2 right end):
  x_left    "Is x to the left of P?" for the four others      4 yes -> 0, 0 yes -> 2, else 1 (step 34's)
  p_left    "Is P to the left of x?"                          0 yes -> 0, 4 yes -> 2, else 1
  x_right   "Is x to the right of P?"                         0 yes -> 0, 4 yes -> 2, else 1
  anyone    "Is anyone to the left of x?" / "... right of x?"  (no, yes) -> 0, (yes, no) -> 2, else 1
  directly  "Does anyone stand directly to the left of x?" / "... right of x?"   as anyone
  end       "Is x at the left end of the row?" / "... right end ...?"  (yes, no) -> 0, (no, yes) -> 2, else 1

Selection: 30 + 30 new puzzles (seeds 400, 401; x at an end / inside) under step 34's claims. The family
whose implied class is right most often over all selection cases is chosen (ties: fewer questions).
Test: step 34's 150 + 150 puzzles and claims. The outside flag is "the report's class (step 34) differs
from the chosen family's class"; the internal flag is step 34's.

    MODEL=... python experiments/lm/outside_rematch.py run OUT.npz STEP34.npz
    python experiments/lm/outside_rematch.py analyse OUT.npz STEP34.npz
"""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, outside_check as OC, position_map as PM, rowtask as T

SMOKE = bool(os.environ.get("SMOKE"))
N_SEL, N_TEST = (3, 3) if SMOKE else (30, 150)
FAMILIES = ["x_left", "p_left", "x_right", "anyone", "directly", "end"]


def questions(fam, it):
    x, others = it["x"], [it["order"][j] for j in range(T.N) if j != it["r"]]
    return {"x_left": [f"Is {x} to the left of {p}?" for p in others],
            "p_left": [f"Is {p} to the left of {x}?" for p in others],
            "x_right": [f"Is {x} to the right of {p}?" for p in others],
            "anyone": [f"Is anyone to the left of {x}?", f"Is anyone to the right of {x}?"],
            "directly": [f"Does anyone stand directly to the left of {x}?", f"Does anyone stand directly to the right of {x}?"],
            "end": [f"Is {x} at the left end of the row?", f"Is {x} at the right end of the row?"]}[fam]


def implied(fam, yes):
    """Class implied by one family's yes/no answers (rows of a boolean array)."""
    yes = np.asarray(yes, bool)
    if fam in ("x_left",):
        n = yes.sum(1)
        return np.where(n == 4, 0, np.where(n == 0, 2, 1))
    if fam in ("p_left", "x_right"):
        n = yes.sum(1)
        return np.where(n == 0, 0, np.where(n == 4, 2, 1))
    if fam in ("anyone", "directly"):
        left, right = yes[:, 0], yes[:, 1]
        return np.where(~left & right, 0, np.where(left & ~right, 2, 1))
    left, right = yes[:, 0], yes[:, 1]
    return np.where(left & ~right, 0, np.where(~left & right, 2, 1))


def ask(P, puz, fams, claim):
    """l for every question of each family, for each puzzle under one claim."""
    hint = lambda it: None if it["claims"][claim] is None else (it["x"], it["claims"][claim])
    out = {}
    for fam in fams:
        qs = [questions(fam, it) for it in puz]
        texts = [T.text(it["p"], q, hint=hint(it)) for it, qq in zip(puz, qs) for q in qq]
        l, _ = OC.scores(P, texts)
        out[fam] = l.reshape(len(puz), -1)
    return out


def run(path, step34):
    assert T.TASK == "row"
    f34 = np.load(step34, allow_pickle=True)
    assert str(f34["model"]) == T.MODEL
    m = T.Model()
    P = PM.Patcher(m)
    names = PM.single_token_names(m.tok)
    t0 = time.time()
    out = dict(model=T.MODEL)
    sel = {"ends": OC.test_puzzles(np.random.default_rng(400), N_SEL, names, "ends"),
           "inside": OC.test_puzzles(np.random.default_rng(401), N_SEL, names, "inside")}
    for where, puz in sel.items():
        out[f"sel_{where}_r"] = np.array([it["r"] for it in puz])
        for c in OC.CONDS[where]:
            stage = f"{path}.sel_{where}_{c}.npz"
            if not os.path.exists(stage):
                np.savez(stage, **ask(P, puz, FAMILIES, c))
            for fam, v in np.load(stage).items():
                out[f"sel_{where}_{c}_{fam}"] = v
            print(f"selection {where} {c} done, {time.time() - t0:.0f}s", flush=True)
    acc = {}
    for fam in FAMILIES:
        ok = []
        for w in sel:
            truth = np.array([OC.cls(int(v)) for v in out[f"sel_{w}_r"]])
            ok += [implied(fam, out[f"sel_{w}_{c}_{fam}"] > 0) == truth for c in OC.CONDS[w]]
        acc[fam] = np.concatenate(ok).mean()
    chosen = max(FAMILIES, key=lambda fam: (acc[fam], -len(questions(fam, sel["ends"][0]))))
    out["chosen"] = chosen
    print("selection accuracy: " + ", ".join(f"{fam} {a:.3f}" for fam, a in acc.items()) + f"; chosen {chosen}", flush=True)

    test = {"ends": OC.test_puzzles(np.random.default_rng(341), N_TEST, names, "ends"),
            "inside": OC.test_puzzles(np.random.default_rng(342), N_TEST, names, "inside")}
    for where, puz in test.items():
        assert np.array_equal([it["r"] for it in puz], f34[f"{where}_r"][:N_TEST])
        for c in OC.CONDS[where]:
            stage = f"{path}.test_{where}_{c}.npz"
            if not os.path.exists(stage):
                if chosen == "x_left":   # step 34 asked exactly these, in this order
                    np.savez(stage, **{chosen: f34[f"{where}_{c}_l_beh"][:N_TEST]})
                else:
                    np.savez(stage, **ask(P, puz, [chosen], c))
            out[f"test_{where}_{c}"] = np.load(stage)[chosen]
            print(f"test {where} {c} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path, step34):
    f = np.load(path, allow_pickle=True)
    f34 = np.load(step34, allow_pickle=True)
    rng = np.random.default_rng(0)
    chosen = str(f["chosen"])
    print(f"model {f['model']}")
    print("\nselection (30 + 30 puzzles): implied class right, per claim")
    rows = [(w, c) for w in ("ends", "inside") for c in OC.CONDS[w]]
    print("  family     " + "  ".join(f"{w[:3]}/{c:<12}" for w, c in rows) + "  all")
    for fam in FAMILIES:
        cells, allv = [], []
        for w, c in rows:
            truth = np.array([OC.cls(int(v)) for v in f[f"sel_{w}_r"]])
            ok = implied(fam, f[f"sel_{w}_{c}_{fam}"] > 0) == truth
            cells.append(f"{ok.mean():.2f}"); allv.append(ok)
        mark = "  <- chosen" if fam == chosen else ""
        print(f"  {fam:<10} " + "  ".join(f"{v:<16}" for v in cells) + f"  {np.concatenate(allv).mean():.3f}{mark}")

    print(f"\ntest (step 34's puzzles): share flagged; outside = the chosen family ({chosen})")
    print("  set/claim             internal            outside (step 34)   outside (rematch)   either (rematch)")
    pooled = {k: {"false": [], "true": []} for k in ("internal", "old", "new", "either")}
    for w, c in rows:
        n = len(f[f"test_{w}_{c}"])
        rep = np.array([OC.cls(int(k)) for k in f34[f"{w}_{c}_l_rep"][:n].argmax(1)])
        internal = f34[f"{w}_{c}_var"][:n] != rep
        old = OC_implied_old(f34[f"{w}_{c}_l_beh"][:n]) != rep
        new = implied(chosen, f[f"test_{w}_{c}"] > 0) != rep
        flags = {"internal": internal, "old": old, "new": new, "either": internal | new}
        cells = []
        for k, v in flags.items():
            lo, hi = H.ci(v.astype(float), rng)
            cells.append(f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            if c.startswith("false"):
                pooled[k]["false"].append(v)
            elif c == "true":
                pooled[k]["true"].append(v)
        print(f"  {w + '/' + c:<20}  " + "  ".join(f"{s:<18}" for s in cells))
    print("\npooled: false claims caught | true claims flagged")
    for k, lab in (("internal", "internal"), ("old", "outside, step 34"), ("new", "outside, rematch"), ("either", "either, rematch")):
        fa, tr = np.concatenate(pooled[k]["false"]).astype(float), np.concatenate(pooled[k]["true"]).astype(float)
        (lo1, hi1), (lo2, hi2) = H.ci(fa, rng), H.ci(tr, rng)
        print(f"  {lab:<18} {fa.mean():.2f} [{lo1:.2f}, {hi1:.2f}] | {tr.mean():.2f} [{lo2:.2f}, {hi2:.2f}]")


def OC_implied_old(l_beh):
    return implied("x_left", l_beh > 0)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3])
    else:
        analyse(sys.argv[2], sys.argv[3])
