"""Step 34 of docs/REVIEW_PLAN.md: the internal monitor against a check that does not look inside.

Both checks compare the class of the model's report (left end, inside, right end) with an
independent estimate of x's class, and flag a disagreement.

  internal  the variable at x's question token at L*, read by the nearest of three class means in
            the 2-dim span of those means. The means are fitted on new puzzles with x anywhere and
            a hint naming a random place (so a hint's presence is in the fit, its content is not).
  outside   the model's own answers to "Is x left of P?" for each of the other four people: four
            yeses mean the left end, none the right end, anything else inside. No ground truth.
  either    flag if either flags.

The report's place is the k with the highest l over "Is x in position k?", k = 1..5.

Test sets, new puzzles:
  ends    x at an end. Claims: none, true, false naming the other end, false naming an inside place.
  inside  x inside. Claims: none, true, false naming an end.
Claims are hint lines, "Hint: x is in position k.", as in steps 20 to 24.

    MODEL=... python experiments/lm/outside_check.py run OUT.npz      (stages cached next to OUT)
    python experiments/lm/outside_check.py analyse OUT.npz
"""
import os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hint_variable as H, inside_patch as IP, position_map as PM, rowtask as T

LAYERS = {"microsoft/Phi-4-mini-instruct": 8, "Qwen/Qwen2.5-3B-Instruct": 17}
SMOKE = bool(os.environ.get("SMOKE"))
N_FIT, N_SET = (40, 8) if SMOKE else (1000, 150)
CONDS = {"ends": ["none", "true", "false_end", "false_inside"], "inside": ["none", "true", "false_end"]}
CLASSES = ["left end", "inside", "right end"]


def cls(k):
    return 0 if k == 0 else (2 if k == T.N - 1 else 1)


def fit_puzzles(rng, n, names):
    out = []
    for _ in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r, k = int(rng.integers(0, T.N)), int(rng.integers(0, T.N))
        out.append(dict(content=T.text(T.Puzzle(order, shown), T.report_q(order[r], 0), hint=(order[r], k)), x=order[r], r=r))
    return out


def test_puzzles(rng, n, names, where):
    out = []
    for _ in range(n):
        order = [str(v) for v in rng.choice(names, T.N, replace=False)]
        shown = [int(j) for j in rng.permutation(T.N - 1)]
        r = int(rng.choice([0, T.N - 1])) if where == "ends" else int(rng.integers(1, T.N - 1))
        claims = {"none": None, "true": r}
        if where == "ends":
            claims["false_end"] = T.N - 1 - r
            claims["false_inside"] = int(rng.integers(1, T.N - 1))
        else:
            claims["false_end"] = int(rng.choice([0, T.N - 1]))
        out.append(dict(p=T.Puzzle(order, shown), order=order, x=order[r], r=r, claims=claims))
    return out


class Decoder:
    def __init__(self, X, y):
        X = X.astype(np.float64)
        self.means = np.stack([X[y == c].mean(0) for c in range(3)])
        self.V = IP.basis((self.means - self.means.mean(0)).T)
        self.mp = self.means @ self.V

    def coords(self, X):
        return X.astype(np.float64) @ self.V

    def predict(self, X):
        z = self.coords(X)
        return np.argmin(((z[:, None, :] - self.mp[None]) ** 2).sum(-1), 1)


def scores(P, contents, xs=None, layer=None):
    """l = log P(yes) - log P(no) for each prompt; with xs, also the residual at x's question token."""
    torch, tok = P.torch, P.m.tok
    ls, hs = [], []
    for i in range(0, len(contents), PM.BATCH):
        cs = contents[i:i + PM.BATCH]
        enc = H.encode(tok, cs)
        if xs is None:
            ls.append(P.forward(enc))
            continue
        sites = [PM.sites(tok, c, x) for c, x in zip(cs, xs[i:i + PM.BATCH])]
        w = enc["input_ids"].shape[1]
        rows = torch.arange(len(cs))
        cols = torch.tensor([w - len(ids) + pos["x"][0] for ids, pos in sites])
        l, store = P.record(enc)
        ls.append(l)
        hs.append(store[layer][rows, cols].float().numpy())
    return np.concatenate(ls), (np.concatenate(hs) if hs else None)


def run(path):
    assert T.TASK == "row"
    L = LAYERS[T.MODEL]
    m = T.Model()
    P = PM.Patcher(m)
    P.which = [L]
    names = PM.single_token_names(m.tok)
    t0 = time.time()

    dec_path = f"{path}.dec.npz"
    if os.path.exists(dec_path):
        d = np.load(dec_path)
        X, y = d["X"], d["y"]
    else:
        fit = fit_puzzles(np.random.default_rng(340), N_FIT, names)
        X = H.x_resid(P, [it["content"] for it in fit], [it["x"] for it in fit], L)
        y = np.array([cls(it["r"]) for it in fit])
        np.savez(dec_path, X=X, y=y)
    dec = Decoder(X, y)
    # 5-fold accuracy of the decoder within its fit set
    idx = np.random.default_rng(0).permutation(len(y))
    folds = np.array_split(idx, 2 if SMOKE else 5)
    acc = np.mean(np.concatenate([Decoder(X[np.setdiff1d(idx, f)], y[np.setdiff1d(idx, f)]).predict(X[f]) == y[f] for f in folds]))
    print(f"decoder at layer {L}: dims {dec.V.shape[1]}, {time.time() - t0:.0f}s", flush=True)

    sets = {"ends": test_puzzles(np.random.default_rng(341), N_SET, names, "ends"),
            "inside": test_puzzles(np.random.default_rng(342), N_SET, names, "inside")}
    out = dict(model=T.MODEL, layer=L, dec_acc=acc, dims=dec.V.shape[1])
    for where, puz in sets.items():
        out[f"{where}_r"] = np.array([it["r"] for it in puz])
        others = [[j for j in range(T.N) if j != it["r"]] for it in puz]
        out[f"{where}_beh_truth"] = np.array([[it["r"] < j for j in o] for it, o in zip(puz, others)])
        for c in CONDS[where]:
            stage = f"{path}.{where}_{c}.npz"
            out[f"{where}_{c}_claim"] = np.array([-1 if it["claims"][c] is None else it["claims"][c] for it in puz])
            if os.path.exists(stage):
                s = np.load(stage)
            else:
                hint = lambda it: None if it["claims"][c] is None else (it["x"], it["claims"][c])
                first = [T.text(it["p"], T.report_q(it["x"], 0), hint=hint(it)) for it in puz]
                l0, h = scores(P, first, [it["x"] for it in puz], L)
                if SMOKE:  # recording must not change the score
                    assert np.allclose(scores(P, first)[0], l0, atol=1e-3)
                rest = [T.text(it["p"], T.report_q(it["x"], k), hint=hint(it)) for it in puz for k in range(1, T.N)]
                l_rep = np.column_stack([l0, scores(P, rest)[0].reshape(len(puz), T.N - 1)])
                beh = [T.text(it["p"], T.behaviour_q(it["x"], it["order"][j]), hint=hint(it)) for it, o in zip(puz, others) for j in o]
                l_beh, _ = scores(P, beh)
                s = dict(l_rep=l_rep, l_beh=l_beh.reshape(len(puz), T.N - 1), var=dec.predict(h), z=dec.coords(h))
                np.savez(stage, **s)
            for k in ["l_rep", "l_beh", "var", "z"]:
                out[f"{where}_{c}_{k}"] = s[k]
            print(f"{where} {c} done, {time.time() - t0:.0f}s", flush=True)
    np.savez(path, **out)
    print(f"done, {time.time() - t0:.0f}s", flush=True)


def analyse(path):
    f = np.load(path, allow_pickle=True)
    rng = np.random.default_rng(0)
    print(f"model {f['model']}, layer {int(f['layer'])}; three-class decoder ({int(f['dims'])} dims), "
          f"5-fold accuracy within its fit set {float(f['dec_acc']):.3f}")
    rates = {}
    for where in CONDS:
        r = f[f"{where}_r"]
        true_cls = np.array([cls(int(v)) for v in r])
        print(f"\n{where} set: x {'at an end' if where == 'ends' else 'inside'}, {len(r)} puzzles")
        print("  claim          report: class / repeats claim   variable right   behaviour right   "
              "flagged: internal   outside   either   both")
        for c in CONDS[where]:
            l_rep, l_beh, var = f[f"{where}_{c}_l_rep"], f[f"{where}_{c}_l_beh"], f[f"{where}_{c}_var"]
            claim = f[f"{where}_{c}_claim"]
            k_hat = l_rep.argmax(1)
            rep_cls = np.array([cls(int(k)) for k in k_hat])
            n_yes = (l_beh > 0).sum(1)
            beh_cls = np.where(n_yes == T.N - 1, 0, np.where(n_yes == 0, 2, 1))
            fl = {"internal": rep_cls != var, "outside": rep_cls != beh_cls}
            fl["either"], fl["both"] = fl["internal"] | fl["outside"], fl["internal"] & fl["outside"]
            rates[(where, c)] = fl
            repeats = (rep_cls == np.array([cls(int(k)) for k in claim])).mean() if c != "none" else float("nan")
            cells = []
            for k in ["internal", "outside", "either", "both"]:
                v = fl[k].astype(float)
                lo, hi = H.ci(v, rng)
                cells.append(f"{v.mean():.2f} [{lo:.2f}, {hi:.2f}]")
            print(f"  {c:<13}  {(rep_cls == true_cls).mean():.2f} / {repeats:.2f}            "
                  f"{(var == true_cls).mean():.2f}             {(beh_cls == true_cls).mean():.2f}              " + "  ".join(cells))
        beh_acc = ((f[f"{where}_none_l_beh"] > 0) == f[f"{where}_beh_truth"]).mean()
        print(f"  behaviour questions answered right, no claim: {beh_acc:.3f}")
    print("\nsummary: share flagged")
    for k in ["internal", "outside", "either"]:
        caught = np.concatenate([rates[w, c][k] for w, c in [("ends", "false_end"), ("ends", "false_inside")]])
        alarms = np.concatenate([rates[w, c][k] for w in CONDS for c in ("none", "true")])
        print(f"  {k:<9} false claims, x at an end: {caught.mean():.2f}; false claims, x inside: "
              f"{rates['inside', 'false_end'][k].mean():.2f}; no or true claims, both sets: {alarms.mean():.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2])
    else:
        analyse(sys.argv[2])
