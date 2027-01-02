"""The battery: behaviour, representation, causation, timing.

1. Behaviour       Does it answer questions that need premises composed? Is it
                   invariant to how the premises are shuffled and phrased?
2. Representation  Can each letter's rank be read linearly from the
                   activations, better than from an untrained copy of the same
                   network and better than from surface counts alone?
3. Causation       Transplant activations from a world where the answer is
                   different. Does the answer follow the transplanted world?
                   Transplant *only* the rank probe's pattern subspace (where
                   the activations vary with rank): does that suffice, compared
                   with a random subspace of the same size? The probe's weight
                   subspace is transplanted too, for comparison (version 1 of
                   the detector used it; see probes.py for why it misleads).
4. Timing          Does a whole-scene representation exist at the "scene" site
                   (after the premises, before the question), or only at the
                   positions of the letters asked about?
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import probes
from . import world as W
from .subjects import Patch, Subject

N_EVAL = 5  # evaluate on 5-letter worlds: ranks 0..4


@dataclass
class Evidence:
    subject: str
    behaviour: dict = field(default_factory=dict)
    probes: dict = field(default_factory=dict)      # (layer, role) -> {"acc", "untrained", "surface", "chance"}
    tracing: dict = field(default_factory=dict)     # (layer, role) -> transfer rate under a scene counterfactual
    # layer -> {"full", "rank" (weight subspace), "random", "dims", "pattern", "pattern_random",
    # "pattern_dims"} at role X
    subspace: dict = field(default_factory=dict)
    # layer -> the controls of version 3 for the pattern subspace at role X (see controls())
    controls: dict = field(default_factory=dict)


def _problems(seed, n, count):
    rng = np.random.default_rng(seed)
    return [W.sample(rng, n) for _ in range(count)]


# ---------------------------------------------------------------- behaviour
def behaviour(subject: Subject, seed: int = 11, count: int = 3000, n: int = N_EVAL, chain: int = 2) -> dict:
    probs = _problems(seed, n, count)
    pred, _ = subject.run(probs)
    truth = W.labels(probs)
    ok = pred == truth
    comp = np.array([p.needs_composition() and p.chain() >= chain for p in probs])
    adj = np.array([p.adjacent() for p in probs])
    rng = np.random.default_rng(seed + 1)
    base = probs[:600]
    variants = [[W.reshuffle(p, rng) for p in base] for _ in range(4)]
    outs = np.stack([subject.run(v)[0] for v in variants])
    long = _problems(seed + 2, W.MAX_N, 1000)
    return {
        "accuracy": float(ok.mean()),
        "composition": float(ok[comp].mean()),
        "stated_pairs": float(ok[adj].mean()),
        "shuffle_consistency": float((outs == outs[0]).all(axis=0).mean()),
        "longer_worlds": float((subject.run(long)[0] == W.labels(long)).mean()),
    }


# ----------------------------------------------------------- representation
def _rank_targets(probs, role):
    if role == "X":
        return np.array([p.rank[p.query[0]] for p in probs])
    if role == "Y":
        return np.array([p.rank[p.query[1]] for p in probs])
    raise ValueError(role)


def _surface(probs, role):
    rows = []
    for p in probs:
        letter = p.query[0] if role == "X" else p.query[1]
        rows.append(W.surface_features(p)[letter])
    return np.array(rows)


def _scene_probe(acts, probs, seed, n=N_EVAL, fit=probes.fit):
    """Per-letter probes reading every letter's rank from the scene site."""
    scores, weights = [], []
    for letter in range(W.LETTERS):
        idx = [i for i, p in enumerate(probs) if letter in p.rank]
        if len(idx) < 100:
            continue
        y = np.array([probs[i].rank[letter] for i in idx])
        pr = fit(acts[idx], y, n, seed)
        scores.append(pr.acc)
        weights.append(len(idx))
    return float(np.average(scores, weights=weights))


def _scene_surface(probs, seed, n=N_EVAL, fit=probes.fit):
    scores, weights = [], []
    for letter in range(W.LETTERS):
        idx = [i for i, p in enumerate(probs) if letter in p.rank]
        if len(idx) < 100:
            continue
        X = np.array([W.surface_features(probs[i])[letter] for i in idx])
        y = np.array([probs[i].rank[letter] for i in idx])
        scores.append(fit(X, y, n, seed).acc)
        weights.append(len(idx))
    return float(np.average(scores, weights=weights))


def representation(subject: Subject, control: Subject | None, seed: int = 21, count: int = 6000, n: int = N_EVAL, fit=probes.fit):
    probs = _problems(seed, n, count)
    _, acts = subject.run(probs)
    _, cacts = control.run(probs) if control else (None, {})
    out, fitted = {}, {}
    surface_xy = {r: fit(_surface(probs, r), _rank_targets(probs, r), n, seed).acc for r in ("X", "Y")}
    surface_scene = _scene_surface(probs, seed, n, fit)
    for (layer, role), a in acts.items():
        if role == "ANS":
            continue
        if role == "scene":
            acc = _scene_probe(a.reshape(len(a), -1), probs, seed, n, fit)
            ctrl = _scene_probe(cacts[(layer, role)].reshape(len(a), -1), probs, seed, n, fit) if control else None
            surf = surface_scene
        else:
            y = _rank_targets(probs, role)
            pr = fit(a.reshape(len(a), -1), y, n, seed)
            fitted[(layer, role)] = pr
            acc = pr.acc
            ctrl = fit(cacts[(layer, role)].reshape(len(a), -1), y, n, seed).acc if control else None
            surf = surface_xy[role]
        out[(layer, role)] = {"acc": acc, "untrained": ctrl, "surface": surf, "chance": 1 / n}
    return out, fitted


# ----------------------------------------------------------------- causation
def _pairs(seed, count, make_cf, n=N_EVAL):
    rng = np.random.default_rng(seed)
    base, cf = [], []
    while len(base) < count:
        p = W.sample(rng, n)
        c = make_cf(p, rng)
        if c is not None:
            base.append(p)
            cf.append(c)
    return base, cf


def tracing(subject: Subject, seed: int = 31, count: int = 800, n: int = N_EVAL) -> dict:
    """Interchange intervention: transplant a whole site from a world with the other answer."""
    base, cf = _pairs(seed, count, W.scene_counterfactual, n)
    _, cacts = subject.run(cf)
    target = W.labels(cf)
    out = {}
    for (layer, role), vals in cacts.items():
        pred, _ = subject.run(base, Patch(layer, role, vals))
        out[(layer, role)] = float((pred == target).mean())
    return out


def subspace(subject: Subject, fitted: dict, seed: int = 41, count: int = 800, n: int = N_EVAL) -> dict:
    """Move only x (y keeps its rank). Transplant all of x's site, only its rank subspace, or a random one."""
    base, cf = _pairs(seed, count, W.rank_counterfactual, n)
    _, cacts = subject.run(cf)
    target = W.labels(cf)
    rng = np.random.default_rng(seed)
    out = {}
    for layer in subject.layers:
        key = (layer, "X")
        if key not in cacts or key not in fitted:
            continue
        vals = cacts[key]
        d = vals.shape[-1]
        U = fitted[key].subspace()
        R = probes.random_subspace(d, U.shape[1], rng)
        P = fitted[key].pattern
        RP = probes.random_subspace(d, P.shape[1], rng)
        res = {"dims": int(U.shape[1]), "pattern_dims": int(P.shape[1])}
        for name, proj in (("full", None), ("rank", U @ U.T), ("random", R @ R.T),
                           ("pattern", P @ P.T), ("pattern_random", RP @ RP.T)):
            pred, _ = subject.run(base, Patch(layer, "X", vals, proj))
            res[name] = float((pred == target).mean())
        out[layer] = res
    return out


DRAWS = 20


def controls(subject: Subject, fitted: dict, seed: int = 51, count: int = 800, n: int = N_EVAL) -> dict:
    """Version 3: is it x's rank that the pattern subspace carries, or does any change there break the answer?

    Only x moves, and the pattern subspace at x's site is transplanted. Reported per layer:
    follows      answers that follow the other world; site: the same for the whole site
    random       the same for random subspaces of equal dimension, each change rescaled per puzzle to
                 the size of the pattern's own change; mean of 20 draws
    same_wrong   wrong answers after the same transplant from a world where x has another place but
                 the answer is the same; base_wrong: wrong answers with no transplant
    stay         questions about two letters that did not move: answers that stay as they were when the
                 whole site is transplanted
    share        change in log-odds towards the other world's answer, as a share of swapping the whole
                 input; share_site and share_random likewise for the whole site and the random draws
    """
    base, cf = _pairs(seed, count, W.rank_counterfactual, n)
    sbase, scf = _pairs(seed + 1, count, W.same_answer_counterfactual, n)
    rng = np.random.default_rng(seed + 2)
    ubase, ucf = zip(*(W.unmoved_counterfactual(W.sample(rng, n), rng) for _ in range(count)))
    ubase, ucf = list(ubase), list(ucf)

    def run(probs, patch=None):
        pred, acts = subject.run(probs, patch)
        odds = subject.logodds if subject.logodds is not None else 2.0 * pred - 1.0
        return pred, acts, np.asarray(odds, dtype=np.float64)

    _, a0, o0 = run(base)
    _, a1, o1 = run(cf)
    spred, s0, _ = run(sbase)
    _, s1, _ = run(scf)
    upred, _, _ = run(ubase)
    _, u1, _ = run(ucf)
    target, sign = W.labels(cf), 2.0 * W.labels(cf) - 1.0
    whole = float((sign * (o1 - o0)).mean())
    out = {}
    for layer in subject.layers:
        key = (layer, "X")
        if key not in a1 or key not in fitted:
            continue
        P = fitted[key].pattern
        full = a1[key] - a0[key]
        part = full @ (P @ P.T)
        size = np.linalg.norm(part, axis=-1, keepdims=True)

        def moved(change):
            pred, _, odds = run(base, Patch(layer, "X", (a0[key] + change).astype(np.float32)))
            return float((pred == target).mean()), float((sign * (odds - o0)).mean()) / whole

        draws = []
        for _ in range(DRAWS):
            R = probes.random_subspace(full.shape[-1], P.shape[1], rng)
            r = full @ (R @ R.T)
            draws.append(moved(r * size / np.maximum(np.linalg.norm(r, axis=-1, keepdims=True), 1e-9)))
        (follows, share), (site, share_site), draws = moved(part), moved(full), np.array(draws)
        change = (s1[key] - s0[key]) @ (P @ P.T)
        same, _, _ = run(sbase, Patch(layer, "X", (s0[key] + change).astype(np.float32)))
        kept, _, _ = run(ubase, Patch(layer, "X", u1[key]))
        out[layer] = {"follows": follows, "site": site, "random": float(draws[:, 0].mean()), "random_sd": float(draws[:, 0].std(ddof=1)),
                      "same_wrong": float((same != W.labels(sbase)).mean()), "base_wrong": float((spred != W.labels(sbase)).mean()),
                      "stay": float((kept == upred).mean()), "share": share, "share_site": share_site,
                      "share_random": float(draws[:, 1].mean())}
    return out


def examine(subject: Subject, control: Subject | None = None, quick: bool = False, n: int = N_EVAL, chain: int = 2, fit=probes.fit) -> Evidence:
    """``n``: letters per world. ``chain``: the composed questions that count need at least this many facts in a row.
    ``fit``: the reader. Version 4 is ``n=7, chain=3, fit=probes.fit_means``; see verdict.py."""
    scale = 0.25 if quick else 1.0
    ev = Evidence(subject.name)
    ev.behaviour = behaviour(subject, count=int(3000 * scale), n=n, chain=chain)
    ev.probes, fitted = representation(subject, control, count=int(6000 * scale), n=n, fit=fit)
    ev.tracing = tracing(subject, count=int(800 * scale), n=n)
    ev.subspace = subspace(subject, fitted, count=int(800 * scale), n=n)
    ev.controls = controls(subject, fitted, count=int(800 * scale), n=n)
    return ev


V4 = dict(n=7, chain=3, fit=probes.fit_means)
