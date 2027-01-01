"""Turn evidence into a verdict, with thresholds fixed before looking at results.

Version 2 changes one thing. To decide whether decoded rank is *used*, version 1 transplanted the
span of the rank probe's weights. Those weights also cancel noise and correlated features, so in
trained networks they pointed away from the direction the answer uses, and version 1 called them
"epiphenomenal" (experiments/readers/probe_vs_used.py). Version 2 transplants the probe's pattern
subspace instead: where the activations vary with rank. Thresholds are unchanged.

Version 3 splits "no imagination". Failing the composition gate says nothing about imagination in a
subject that has not learned the task. "No imagination" now needs a subject that knows the stated
pairs and is still at chance on questions that need composing. Every other failure of the gate is
"not trained enough", and no verdict about imagination is given. Version 3 also asks more before it
calls decoded rank *used*: see ``_passes`` and ``battery.controls``.

Version 4 changes what is measured and no threshold (``battery.V4``). Its reader takes the nearest class mean, because the older one
cannot see the middle of a plain number line. And it uses worlds of seven letters, where only questions that need a chain of three
facts or more count as composing: two facts can be joined by comparing notes ("we both stand next to M") without any picture.
Two known subjects stand for these two faults: ``NumberLine`` and ``NeighbourNotes``.
"""

from __future__ import annotations

from dataclasses import dataclass

from .battery import Evidence

COMPOSE_OK = 0.90        # behaviour: questions needing composition
STATED_OK = 0.95         # version 3: ... below that gate, "no imagination" needs stated pairs known ...
COMPOSE_CHANCE = 0.60    # ... and composed questions near chance (0.50); otherwise "not trained enough"
DECODE_ABS = 0.80        # representation: probe accuracy ...
DECODE_MARGIN = 0.20     # ... and margin over the best control (untrained net, surface counts)
TRANSFER_OK = 0.80       # causation: transplant makes the answer follow the other world
SUBSPACE_OK = 0.70       # transplanting only the rank subspace suffices ...
SUBSPACE_MARGIN = 0.40   # ... and beats a random subspace of the same size by this much
SAME_ANSWER_MAX = 0.10   # version 3: moving x without changing the answer may add this many wrong answers ...
STAY_OK = 0.90           # ... questions about letters that did not move must keep this many answers ...
SHARE_OK = 0.50          # ... and the part must give this share of the whole input's change in log-odds

VERDICTS = {
    "standing scene": "Imagination in the mechanism: a model of the whole scene exists before the "
                      "question is read, and the answer is produced from it.",
    "on-demand scene": "Imagination on demand: there is no standing model of the scene, but when the "
                       "question arrives the positions of the asked-about items are built and used.",
    "epiphenomenal": "Scene information is present but idle: it can be decoded, yet editing it does "
                     "not change the answer. Something else does the work.",
    "something else": "Something else: the questions are answered correctly, but no scene "
                      "representation that this detector can find is used (it may compare relations "
                      "directly, or encode positions non-linearly).",
    "no imagination": "No working imagination: questions that need premises combined are not "
                      "answered, so behaviour is explained by stated pairs and surface statistics.",
    "not trained enough": "No verdict about imagination: the subject has not learned the task well enough "
                          "for its insides to say anything.",
}


@dataclass
class Verdict:
    label: str
    text: str
    reasons: list[str]


def _decodable(p) -> bool:
    controls = [c for c in (p["untrained"], p["surface"]) if c is not None]
    return p["acc"] >= DECODE_ABS and p["acc"] - max(controls, default=p["chance"]) >= DECODE_MARGIN


VERSION = 3


def _used(s: dict, version: int) -> tuple[float, float, int, str]:
    """(transplant score, random-subspace score, dims, what was transplanted)."""
    if version == 1 or "pattern" not in s:
        return s["rank"], s["random"], s["dims"], "probe-weight"
    return s["pattern"], s["pattern_random"], s["pattern_dims"], "probe-pattern"


def _passes(c: dict) -> dict[str, bool]:
    """Version 3's requirements for "the answer is produced from x's rank", at one layer."""
    return {"follows the other world": c["follows"] >= SUBSPACE_OK,
            "beats random changes of the same size": c["follows"] - c["random"] >= SUBSPACE_MARGIN,
            "harmless when the answer is the same": c["same_wrong"] - c["base_wrong"] <= SAME_ANSWER_MAX,
            "leaves unmoved letters alone": c["stay"] >= STAY_OK,
            "carries the log-odds": c["share"] >= SHARE_OK}


def judge(ev: Evidence, version: int = VERSION) -> Verdict:
    b = ev.behaviour
    reasons = [f"composition accuracy {b['composition']:.2f} (threshold {COMPOSE_OK})"]
    if b["composition"] < COMPOSE_OK and version >= 3 and (
            b["stated_pairs"] < STATED_OK or b["composition"] > COMPOSE_CHANCE):
        reasons.append(f"stated pairs {b['stated_pairs']:.2f} (known from {STATED_OK}); composition is near chance "
                       f"up to {COMPOSE_CHANCE}")
        return Verdict("not trained enough", VERDICTS["not trained enough"], reasons)
    if b["composition"] < COMPOSE_OK:
        return Verdict("no imagination", VERDICTS["no imagination"], reasons)

    scene_sites = [k for k, p in ev.probes.items() if k[1] == "scene" and _decodable(p)]
    standing = [k for k in scene_sites if ev.tracing.get(k, 0) >= TRANSFER_OK]
    if scene_sites:
        best = max(scene_sites, key=lambda k: ev.probes[k]["acc"])
        reasons.append(f"whole scene decodable before the question at layer {best[0]} "
                       f"(probe {ev.probes[best]['acc']:.2f})")
    if standing:
        k = max(standing, key=lambda k: ev.tracing[k])
        reasons.append(f"transplanting that scene site makes the answer follow the other world "
                       f"{ev.tracing[k]:.0%} of the time (layer {k[0]})")
        return Verdict("standing scene", VERDICTS["standing scene"], reasons)

    used = {layer: _used(s, version) for layer, s in ev.subspace.items()}
    causal_x = [layer for layer, (score, rand, _, _) in used.items()
                if score >= SUBSPACE_OK and score - rand >= SUBSPACE_MARGIN
                and _decodable(ev.probes[(layer, "X")])]
    if version >= 3 and ev.controls:
        near = [layer for layer, c in ev.controls.items() if _decodable(ev.probes[(layer, "X")]) and c["follows"] >= SUBSPACE_OK]
        causal_x = [layer for layer in near if all(_passes(ev.controls[layer]).values())]
        for layer in near:
            c = ev.controls[layer]
            failed = [k for k, ok in _passes(c).items() if not ok]
            reasons.append(f"controls at layer {layer}: random changes of the same size {c['random']:.0%}; wrong after a same-answer "
                           f"transplant {c['same_wrong']:.0%} (without: {c['base_wrong']:.0%}); unmoved letters keep {c['stay']:.0%}; "
                           f"{c['share']:.0%} of the whole input's log-odds" + (f"; FAILS: {', '.join(failed)}" if failed else ""))
    if causal_x:
        layer = max(causal_x, key=lambda l: used[l][0])
        score, rand, dims, what = used[layer]
        reasons.append(f"rank of the asked-about letter is decodable at layer {layer} "
                       f"(probe {ev.probes[(layer, 'X')]['acc']:.2f})")
        reasons.append(f"transplanting only the {dims}-dimensional {what} subspace moves the answer "
                       f"{score:.0%} of the time, versus {rand:.0%} for a random subspace")
        if scene_sites:
            reasons.append("the scene site holds the information but the answer is not read from it")
        return Verdict("on-demand scene", VERDICTS["on-demand scene"], reasons)

    if scene_sites or any(_decodable(p) for k, p in ev.probes.items() if k[1] in ("X", "Y")):
        reasons.append("decodable rank information exists, but the answer does not come from it by the tests above")
        return Verdict("epiphenomenal", VERDICTS["epiphenomenal"], reasons)
    reasons.append("no site carries decodable rank information beyond the controls")
    return Verdict("something else", VERDICTS["something else"], reasons)
