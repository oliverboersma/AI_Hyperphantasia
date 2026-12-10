"""Step 41 of docs/REVIEW_PLAN.md: rows of seven. Is the variable a rank, or local premise features?

In a row of five, x's rank can be read from short chains: an end has no neighbour on one side, and
an inside rank follows from whether x's neighbours are ends. In a row of seven, ranks 2, 3 and 4
(positions 3 to 5) look the same for one and two steps along the premises: x and both neighbours
each have neighbours on both sides. Telling them apart needs a chain of three premises or more.

700 puzzles (seed 410), seven people, x at each rank 100 times, premises in random order, no hint.
One prompt per puzzle, "Is x in position 1?"; the residual at x's question token is kept at every
layer. A reading (the project's standard: scaled ridge classifier) is scored by 5-fold accuracy
  ranks 2-4   x at rank 2, 3 or 4 only (chance 1/3)
  all         all seven ranks (chance 1/7)
  ends        end or not
and with shuffled labels at L* for ranks 2-4. The model's report: on 210 puzzles (30 per rank),
"Is x in position k?" for all seven k; its place is the k with the highest l.

    ROW_N=7 MODEL=... python experiments/lm/rows_of_seven.py run OUT.npz
    ROW_N=7 python experiments/lm/rows_of_seven.py analyse OUT.npz
"""
import os, sys, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, inside_reading as I, outside_check as OC, position_map as PM, rowtask as T

SMOKE = bool(os.environ.get("SMOKE"))
PER_RANK, REPORT_PER_RANK = (3, 1) if SMOKE else (100, 30)


def puzzles(rng, names):
    out = []
    for i in range(PER_RANK * T.N):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = i % T.N
        out.append(dict(p=T.Puzzle(order, shown), x=order[r], r=r))
    return out


def run(path):
    assert T.TASK == "row" and T.N == 7, "set ROW_N=7"
    m = T.Model()
    P = PM.Patcher(m)
    P.which = list(range(len(P.layers)))
    tok, torch = m.tok, m.torch
    puz = puzzles(np.random.default_rng(410), PM.single_token_names(tok))
    t0 = time.time()
    stage = f"{path}.resid.npz"
    if not os.path.exists(stage):
        texts = [T.text(it["p"], T.report_q(it["x"], 0)) for it in puz]
        hs, ls = [], []
        for i in range(0, len(texts), PM.BATCH):
            cs, xs = texts[i:i + PM.BATCH], [it["x"] for it in puz[i:i + PM.BATCH]]
            enc = H.encode(tok, cs)
            w = enc["input_ids"].shape[1]
            cols = torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in (PM.sites(tok, c, x) for c, x in zip(cs, xs))])
            l, store = P.record(enc)
            rows = torch.arange(len(cs))
            hs.append(np.stack([store[L][rows, cols].float().numpy() for L in P.which], 1).astype(np.float16))
            ls.append(l)
            if (i // PM.BATCH) % 20 == 0:
                print(f"recorded {i + len(cs)} of {len(texts)}, {time.time() - t0:.0f}s", flush=True)
        np.savez(stage, h=np.concatenate(hs), l0=np.concatenate(ls))
    print(f"residuals done, {time.time() - t0:.0f}s", flush=True)
    stage = f"{path}.report.npz"
    if not os.path.exists(stage):
        sub = [it for it in puz[:REPORT_PER_RANK * T.N]]
        texts = [T.text(it["p"], T.report_q(it["x"], k)) for it in sub for k in range(T.N)]
        l, _ = OC.scores(P, texts)
        np.savez(stage, l_rep=l.reshape(len(sub), T.N))
    print(f"report done, {time.time() - t0:.0f}s", flush=True)
    r = np.load(f"{path}.resid.npz")
    np.savez(path, model=T.MODEL, layer=OC.LAYERS[T.MODEL], r=np.array([it["r"] for it in puz]),
             l0=r["l0"], l_rep=np.load(stage)["l_rep"])
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def cv(X, y, seed=0):
    folds = StratifiedKFold(3 if SMOKE else 5, shuffle=True, random_state=seed)
    return cross_val_score(I.decoder(), X, y, cv=folds).mean()


def analyse(path):
    f = np.load(path, allow_pickle=True)
    h = np.load(f"{path}.resid.npz")["h"].astype(np.float32)
    r, Ls = f["r"], int(f["layer"])
    n, nl = h.shape[0], h.shape[1]
    mid = np.isin(r, [2, 3, 4])
    print(f"model {f['model']}: rows of seven, {n} puzzles ({n // T.N} per rank), {nl} layers; L* = {Ls}")
    print("\nlayer   ranks 2-4 (chance 0.33)   all seven (chance 0.14)   end or not")
    best = (0, -1)
    for L in range(0, nl, 1 if nl <= 40 else 2):
        a_mid = cv(h[mid, L], r[mid])
        a_all = cv(h[:, L], r)
        a_end = cv(h[:, L], np.isin(r, [0, T.N - 1]).astype(int))
        best = max(best, (a_mid, L))
        mark = "  <- L*" if L == Ls else ""
        print(f"  {L:>3}   {a_mid:.3f}                     {a_all:.3f}                     {a_end:.3f}{mark}")
    shuf = np.random.default_rng(1).permutation(r[mid])
    print(f"\nat L*: ranks 2-4 with shuffled labels {cv(h[mid, Ls], shuf):.3f}")
    print(f"best layer for ranks 2-4: {best[1]} ({best[0]:.3f})")
    from sklearn.model_selection import cross_val_predict
    pred = cross_val_predict(I.decoder(), h[mid, Ls], r[mid], cv=StratifiedKFold(3 if SMOKE else 5, shuffle=True, random_state=0))
    cm = np.array([[np.mean(pred[r[mid] == a] == b) for b in (2, 3, 4)] for a in (2, 3, 4)])
    print("at L*, ranks 2-4, share predicted as 2 / 3 / 4:\n" + "\n".join(
        f"  rank {a}: " + "  ".join(f"{v:.2f}" for v in row) for a, row in zip((2, 3, 4), cm)))
    rep = f["l_rep"]
    rr = r[:len(rep)]
    hat = rep.argmax(1)
    print(f"\nthe model's report (highest l over seven places), {len(rep)} puzzles:")
    print("  right, per rank: " + "  ".join(f"{k}: {(hat[rr == k] == k).mean():.2f}" for k in range(T.N)))
    sel = np.isin(rr, [2, 3, 4])
    print(f"  ranks 2-4: right {(hat[sel] == rr[sel]).mean():.2f}; predicted 2-4 at all {np.isin(hat[sel], [2, 3, 4]).mean():.2f}")


if __name__ == "__main__":
    {"run": run, "analyse": analyse}[sys.argv[1]](sys.argv[2])
