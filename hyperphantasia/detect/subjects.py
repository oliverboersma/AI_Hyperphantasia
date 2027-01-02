"""Subjects: anything the detector can examine.

A subject answers problems and exposes its internal activations at named
sites ``(layer, role)``, where role is one of

    scene  -- what exists after the premises, before the question is read
    X, Y   -- the positions of the two asked-about letters
    ANS    -- where the answer is produced

and it lets the detector overwrite (part of) the activation at a site and
continue the computation. Two subjects are built by hand so the detector can
be calibrated against known ground truth:

* ``SceneEngine``     has a real internal scene (each letter's rank) and reads
                      its answers off it. The detector must say: imagination.
* ``SurfaceHeuristic`` never composes premises: it looks up stated pairs and
                      otherwise compares surface counts. The detector must
                      say: no imagination.

Two more test the step where the detector asks whether decoded rank is *used*
(added after version 1 of the detector failed that step on trained networks):

* ``DecoyCoordinate`` keeps only the premises before the question. When asked,
                      it builds x's and y's ranks as one coordinate each and
                      compares them. Next to the coordinate it writes a clean,
                      unused one-hot copy of the rank. The detector must say:
                      on-demand scene.
* ``IdleCopy``        has the same activations at x and y, but answers from
                      the premises directly and never reads them. The detector
                      must say: epiphenomenal.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import world as W

ROLES = ("scene", "X", "Y", "ANS")


@dataclass
class Patch:
    layer: int
    role: str
    values: np.ndarray            # [B, P, d] activations to transplant
    proj: np.ndarray | None = None  # [d, d] projector: patch only this subspace (None = everything)


class Subject:
    name = "subject"
    layers: list[int] = [1]
    logodds: np.ndarray | None = None  # after run(): log-odds of "yes"; None if it only gives yes or no

    def run(self, problems, patch: Patch | None = None):
        """Return (predicted answers [B], activations {(layer, role): [B, P, d]})."""
        raise NotImplementedError


def _onehot(i, n):
    v = np.zeros(n, dtype=np.float32)
    v[i] = 1.0
    return v


def _apply(vec, patch, b):
    proj = patch.proj if patch.proj is not None else np.eye(vec.shape[-1], dtype=np.float32)
    return vec + (patch.values[b, 0] - vec) @ proj


class SceneEngine(Subject):
    """Known positive: builds the scene first, then answers from it."""

    name = "known positive: scene engine"
    R = W.MAX_N

    def run(self, problems, patch=None):
        preds, acts = [], {(1, r): [] for r in ROLES}
        for b, p in enumerate(problems):
            scene = np.zeros(W.LETTERS * self.R, dtype=np.float32)
            for letter, rank in p.rank.items():
                scene[letter * self.R + rank] = 1.0
            if patch and patch.role == "scene":
                scene = _apply(scene, patch, b)
            read = lambda t: int(np.argmax(scene[t * self.R:(t + 1) * self.R]))
            x = _onehot(read(p.query[0]), self.R)
            if patch and patch.role == "X":
                x = _apply(x, patch, b)
            y = _onehot(read(p.query[1]), self.R)
            if patch and patch.role == "Y":
                y = _apply(y, patch, b)
            ans = np.array([float(np.argmax(x) < np.argmax(y))], dtype=np.float32)
            if patch and patch.role == "ANS":
                ans = _apply(ans, patch, b)
            preds.append(int(ans[0] > 0.5))
            for role, v in zip(ROLES, (scene, x, y, ans)):
                acts[(1, role)].append(v[None])
        return np.array(preds), {k: np.stack(v) for k, v in acts.items()}


class SurfaceHeuristic(Subject):
    """Known negative: stated pairs plus surface counts, never composition."""

    name = "known negative: surface heuristic"

    def run(self, problems, patch=None):
        preds, acts = [], {(1, r): [] for r in ROLES}
        for b, p in enumerate(problems):
            feats = W.surface_features(p)
            table = np.zeros((W.LETTERS, 4), dtype=np.float32)
            for letter, f in feats.items():
                table[letter] = f
            adj = np.zeros((W.LETTERS, W.LETTERS), dtype=np.float32)
            for a, op, c in p.premises:
                lo, hi = (a, c) if op == W.LT else (c, a)
                adj[lo, hi] = 1.0
            scene = np.concatenate([table.ravel(), adj.ravel()])
            if patch and patch.role == "scene":
                scene = _apply(scene, patch, b)
            table = scene[:W.LETTERS * 4].reshape(W.LETTERS, 4)
            adj = scene[W.LETTERS * 4:].reshape(W.LETTERS, W.LETTERS)
            qx, qy = p.query
            x = table[qx].copy()
            if patch and patch.role == "X":
                x = _apply(x, patch, b)
            y = table[qy].copy()
            if patch and patch.role == "Y":
                y = _apply(y, patch, b)
            if adj[qx, qy] > 0.5:
                ans = 1.0
            elif adj[qy, qx] > 0.5:
                ans = 0.0
            elif x[3] != y[3]:
                ans = float(x[3] > y[3])          # more "smaller-than" appearances => further left
            else:
                ans = float(x[2] < y[2])          # tie: whichever was mentioned first
            a = np.array([ans], dtype=np.float32)
            if patch and patch.role == "ANS":
                a = _apply(a, patch, b)
            preds.append(int(a[0] > 0.5))
            for role, v in zip(ROLES, (scene, x, y, a)):
                acts[(1, role)].append(v[None])
        return np.array(preds), {k: np.stack(v) for k, v in acts.items()}


class _HalfTaught(SurfaceHeuristic):
    """The surface heuristic's insides, with answers of known quality: right with the given chance on
    questions that need no composing and on those that do. Neither may be called "no imagination":
    one has not learned the facts, the other is part of the way to composing them."""

    easy = composed = 1.0

    def run(self, problems, patch=None):
        pred, acts = super().run(problems, patch)
        if patch is None:
            u = np.random.default_rng(len(problems)).random(len(problems))
            right = u < np.where([p.needs_composition() for p in problems], self.composed, self.easy)
            pred = np.where(right, W.labels(problems), 1 - W.labels(problems))
        return pred, acts


class Beginner(_HalfTaught):
    name = "known undertrained: beginner"
    easy, composed = 0.70, 0.55


class PartComposer(_HalfTaught):
    name = "known undertrained: composes only sometimes"
    easy, composed = 0.99, 0.75


class NeuralSubject(Subject):
    """A trained (or untrained, as a control) network from ``nets``."""

    def __init__(self, cfg, params, name: str):
        from . import nets
        self.nets, self.cfg, self.params, self.name = nets, cfg, params, name
        self.layers = list(range(cfg.layers + 1))
        self.positions = nets.roles(cfg)

    def run(self, problems, patch=None, chunk: int = 1000):
        import jax.numpy as jnp
        preds, acts, odds = [], {}, []
        for start in range(0, len(problems), chunk):
            part = problems[start:start + chunk]
            tokens = jnp.asarray(self.nets.encode(self.cfg, part))
            if patch is None:
                logits, resid = self.nets.forward(self.params, tokens, self.cfg)
            else:
                pos = jnp.asarray(self.positions[patch.role])
                d = self.cfg.d
                proj = jnp.eye(d) if patch.proj is None else jnp.asarray(patch.proj)
                vals = jnp.asarray(patch.values[start:start + chunk])
                logits, resid = self.nets.forward(self.params, tokens, self.cfg, patch.layer, pos, vals, proj)
            preds.append(np.asarray(logits).argmax(-1))
            odds.append(np.asarray(logits)[:, 1] - np.asarray(logits)[:, 0])
            for layer, h in enumerate(resid):
                h = np.asarray(h)
                for role, pos in self.positions.items():
                    acts.setdefault((layer, role), []).append(h[:, pos])
        self.logodds = np.concatenate(odds)
        return np.concatenate(preds), {k: np.concatenate(v) for k, v in acts.items()}


def _closure_ranks(adj: np.ndarray) -> np.ndarray:
    """Rank of every letter = how many letters the (thresholded) premise graph puts left of it."""
    reach = adj > 0.5
    for k in range(len(reach)):
        reach = reach | (reach[:, k:k + 1] & reach[k:k + 1, :])
    return reach.sum(0)


class _PremisesThenCoordinate(Subject):
    """Scene = the stated premises (adjacency matrix). At x and y: a noisy rank coordinate along
    one direction, a clean one-hot copy of the rank, and noise dimensions, all rotated."""

    SPARE, SPARE_NOISE = 4, 0.3  # dimensions that carry only noise
    NOISE = 0.15

    def __init__(self, seed: int = 0, spare: int | None = None):
        """``spare=56`` gives the site 64 dimensions, as the traps and the networks have; version 4 needs it, because six directions are half
        of the original 12, and then a random change of the same size moves the rank as well."""
        self.SPARE = self.SPARE if spare is None else spare
        self.D = 1 + W.MAX_N + self.SPARE
        self.Q = np.linalg.qr(np.random.default_rng(seed).normal(size=(self.D, self.D)))[0].astype(np.float32)
        self.rng = np.random.default_rng(seed + 1)

    def _site(self, rank):
        v = np.zeros(self.D, dtype=np.float32)
        v[0] = rank + self.NOISE * self.rng.normal()
        v[1 + rank] = 1.0
        v[1 + W.MAX_N:] = self.SPARE_NOISE * self.rng.normal(size=self.SPARE)
        return v @ self.Q

    def _coordinate(self, v):
        return float((v @ self.Q.T)[0])

    def _answer(self, x, y, ranks, qx, qy):
        raise NotImplementedError

    def run(self, problems, patch=None):
        preds, acts = [], {(1, r): [] for r in ROLES}
        for b, p in enumerate(problems):
            adj = np.zeros((W.LETTERS, W.LETTERS), dtype=np.float32)
            for a, op, c in p.premises:
                lo, hi = (a, c) if op == W.LT else (c, a)
                adj[lo, hi] = 1.0
            scene = adj.ravel()
            if patch and patch.role == "scene":
                scene = _apply(scene, patch, b)
            ranks = _closure_ranks(scene.reshape(W.LETTERS, W.LETTERS))
            qx, qy = p.query
            x = self._site(int(min(ranks[qx], W.MAX_N - 1)))
            if patch and patch.role == "X":
                x = _apply(x, patch, b)
            y = self._site(int(min(ranks[qy], W.MAX_N - 1)))
            if patch and patch.role == "Y":
                y = _apply(y, patch, b)
            a = np.array([self._answer(x, y, ranks, qx, qy)], dtype=np.float32)
            if patch and patch.role == "ANS":
                a = _apply(a, patch, b)
            preds.append(int(a[0] > 0.5))
            for role, v in zip(ROLES, (scene, x, y, a)):
                acts[(1, role)].append(v[None])
        return np.array(preds), {k: np.stack(v) for k, v in acts.items()}


class DecoyCoordinate(_PremisesThenCoordinate):
    """Known on-demand coordinate, with a cleaner but unused copy beside it."""

    name = "known on-demand: coordinate with an unused decoy copy"

    def _answer(self, x, y, ranks, qx, qy):
        return float(self._coordinate(x) < self._coordinate(y))


class IdleCopy(_PremisesThenCoordinate):
    """Known epiphenomenal: rank is decodable at x and y, but the answer never reads it."""

    name = "known epiphenomenal: idle copy"

    def _answer(self, x, y, ranks, qx, qy):
        return float(ranks[qx] < ranks[qy])


class _Trap(_PremisesThenCoordinate):
    """Answers from the premises, like IdleCopy, but gives the wrong answer when x's site is disturbed.
    It never compares x's rank with y's, so the rank there is not what the answer comes from. Swapping
    in an x from a world with the other answer looks like a hit, because wrong and "follows the other
    world" are the same thing when there are only two answers.

    The site has 64 dimensions, as in the networks, so a random subspace rarely touches the rank. In a
    small site every random patch hits it too, and then the random control alone catches everything."""

    SPARE, SPARE_NOISE = 63 - W.MAX_N, 0.15

    def _disturbed(self, x, rank) -> bool:
        raise NotImplementedError

    def _answer(self, x, y, ranks, qx, qy):
        return float((ranks[qx] < ranks[qy]) != self._disturbed(x, int(ranks[qx])))


class BreaksOnSize(_Trap):
    """Any large change breaks it. A random patch that is smaller than the real one looks harmless."""

    name = "known trap: breaks when x's site changes much"

    def _disturbed(self, x, rank):
        mean = np.zeros(self.D, dtype=np.float32)
        mean[0], mean[1 + rank] = rank, 1.0
        return bool(np.linalg.norm(x @ self.Q.T - mean) > 1.6)


class BreaksOnRank(_Trap):
    """Any change of x's rank breaks it, also one that leaves the answer as it is."""

    name = "known trap: breaks when x's rank changes at all"

    def _disturbed(self, x, rank):
        return abs(self._coordinate(x) - rank) > 0.6


class _Tiles(Subject):
    """A vector per letter, filled before the question; the answer sees only the two vectors that the question picks up."""

    D = 16

    def _tiles(self, p, rng):
        raise NotImplementedError

    def _answer(self, x, y, qx, qy):
        raise NotImplementedError

    def run(self, problems, patch=None):
        rng, preds, acts = np.random.default_rng(len(problems)), [], {(1, r): [] for r in ROLES}
        for b, p in enumerate(problems):
            scene = self._tiles(p, rng).astype(np.float32).ravel()
            if patch and patch.role == "scene":
                scene = _apply(scene, patch, b)
            x, y = (scene[t * self.D:(t + 1) * self.D].copy() for t in p.query)
            if patch and patch.role == "X":
                x = _apply(x, patch, b)
            if patch and patch.role == "Y":
                y = _apply(y, patch, b)
            a = np.array([self._answer(x, y, *p.query)], dtype=np.float32)
            if patch and patch.role == "ANS":
                a = _apply(a, patch, b)
            preds.append(int(a[0] > 0.5))
            for role, v in zip(ROLES, (scene, x, y, a)):
                acts[(1, role)].append(v[None])
        return np.array(preds), {k: np.stack(v) for k, v in acts.items()}


class NumberLine(_Tiles):
    """Known positive that versions 1 to 3 miss: a letter's place is one number, in a direction of its own, among noise."""

    name = "known positive: a plain number line"

    def __init__(self):
        self.Q = np.linalg.qr(np.random.default_rng(3).normal(size=(self.D, self.D)))[0]

    def _tiles(self, p, rng):
        v = .15 * rng.normal(size=(W.LETTERS, self.D))
        for letter, r in p.rank.items():
            v[letter, 0] += r
        return v @ self.Q

    def _answer(self, x, y, qx, qy):
        return float((x @ self.Q.T)[0] < (y @ self.Q.T)[0])


class NeighbourNotes(_Tiles):
    """Known negative: each letter's vector names the letters next to it. Stated pairs can be looked up, and two facts joined through
    a shared neighbour, but nothing says where a letter stands."""

    name = "known negative: notes about neighbours"
    D = 32

    def __init__(self):
        self.code = np.sign(np.random.default_rng(4).normal(size=(W.LETTERS, self.D // 2)))

    def _tiles(self, p, rng):
        v = np.zeros((W.LETTERS, 2, self.D // 2))
        for a, b in zip(p.order, p.order[1:]):
            v[b, 0] += self.code[a]                                               # who stands just left of b
            v[a, 1] += self.code[b]                                               # who stands just right of a
        return v

    def _answer(self, x, y, qx, qy):
        h = self.D // 2
        left_x, right_x, left_y, right_y = (None if np.abs(v).sum() < h / 2 else int((self.code @ v).argmax()) for v in (x[:h], x[h:], y[:h], y[h:]))
        if right_x == qy or left_x is None or right_y is None:                    # stated, or at an end
            return 1.0
        if left_x == qy or right_x is None or left_y is None:
            return 0.0
        if right_x == left_y:                                                     # a shared neighbour
            return 1.0
        if left_x == right_y:
            return 0.0
        return float(qx < qy)                                                     # no idea: by name
