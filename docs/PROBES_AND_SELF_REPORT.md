# Probes and self-reports: two readers, one question

## Why they are the same problem

A linear probe and a model's self-report are both **readers**. Each produces a claim about an
internal variable without being the computation that uses it. Two variables matter:

* **V**, what the reader reports: the variable it decodes, or the one the model says it is using.
* **U**, what the behaviour depends on, found by intervention: change it and the answer changes.

A reader is a trustworthy monitor only if it tracks **U**. Accuracy on ordinary inputs does not
show that, because V and U usually agree on ordinary inputs. Two failures are possible:

* **Reading the wrong thing.** The reader tracks a copy that the behaviour ignores. A probe on that
  copy reports "fine" while the model does something else. A self-report built from that copy is
  confabulation: a plausible story, produced from a copy rather than from the process that runs.
* **Missing what is used.** The behaviour runs on a variable the reader cannot see. That is what
  the introspection page claimed for Claude ("access without awareness"). Our re-analysis found the
  claim came from statistical errors, but the failure mode is real in principle.

One test covers both readers. Intervene on U and check that the reader moves with it. Then
intervene on the readable-but-unused part and check that the reader does not move, while the
behaviour stays the same. That is the design this project already uses for the networks. The only
change is pointing it at a reader instead of at the answer.

This matters for safety because probe-based monitors (for deception, for example) and elicited
self-reports (chain of thought, introspection) are both proposed as ways to watch models. Both
fail in the same way when what can be read is not what is used.

## What the existing results already say

| Reader | Variable it reads | Coupled to what is used? | Source |
|---|---|---|---|
| Linear rank probe, plain 7-letter network, x's site | rank, 0.81–0.82 accuracy (5-letter worlds) | **No.** Transplanting the probe's subspace moves the answer 1–2% of the time. Alignment search finds a 1-dimensional coordinate that carries 65% (82% in the middle-weighted network). | `results/plain7*/`, `das_plain7*.out.txt` |
| Linear probe, Phantasm Slots network | positions, non-linearly 0.83 | **No.** The answer reads 8 of 384 dimensions. The readable copy sits in the other 376, and swapping it alone moves the answer 19% of the time. | docs/INTERPRETATION.md, alignment search on the slots |
| Network's own answer to "is x at position k?" (a jointly trained self-report) | x's coordinate | **Yes.** The directions used for left-of and for position questions overlap 0.89 to 0.93. Setting the left-of coordinate makes the network report position 0. | `das_plain_pos.out.txt` |
| Claude's verbal report in the self-test | "a line of symbols, no picture" | **Unknown.** Nothing checks it against the mechanism. | docs/IMAGINATION_DETECTOR.md, section 10 |
| Claude's report in Sauers (2025) | "no memory of the string" | **The report was accurate.** The claimed hidden access did not survive re-analysis. | `experiments/introspection_reanalysis/` |

So the project already has a decoupled external reader (the probe), a coupled internal reader (the
position answers), and an untested verbal one. That is the start of a controlled comparison.

## Reasoning about the imagination detector

**What it does well.**

* **Calibration.** It is calibrated on subjects whose internals are known. The surface heuristic
  is the important one: a transplant-only test would call it imaginative, so the detector has to
  earn its "no imagination".
* **Fixed thresholds.** Its thresholds were written down before any results.
* **Interventions plus controls.** It asks for causal evidence, not decoding alone, and compares
  against an untrained copy and against surface counts.

**What is wrong with it.** Its most important flaw is the subject of this plan.

1. **The detector is itself a probe-based monitor, and it misreads the network.** To ask whether
   rank is used, it transplants the subspace found by its linear rank probe. In the 7-letter
   networks that subspace moves the answer 1–2% of the time, so the verdict is "epiphenomenal:
   decodable but idle". But alignment search finds a one-dimensional coordinate that carries most
   of the answer. Setting it places x at the ends 80–94% of the time (95–100% in the
   middle-weighted network). The network does use an
   on-demand coordinate. The verdict describes the probe, not the network. That is the
   "reading the wrong thing" failure, inside our own instrument.
2. **Its calibration does not cover this case.** The two calibration subjects are a scene engine
   and a surface heuristic. Neither has a small used code next to a large readable copy, which is
   what two of the trained networks turned out to have. A third calibration subject should be
   built that way, and the detector should have to call it "used", not "epiphenomenal".
3. **Its test bed hides the coarse line.** In 5-letter worlds, 90% of questions can be answered
   without composing, and a line with five levels (end, next to an end, inside) is a complete line
   there. The 7-letter tests showed the same networks guessing on inner pairs. The verdict should
   be computed on the largest worlds, split by question type, with inner-pair tests such as ranks
   2 and 4.
4. **Alignment search has its own illusion.** A learned subspace can move the answer through a
   direction the model does not use in normal operation (Makelov et al., 2023). Our coordinate
   passes two basic checks: it varies with rank in unpatched runs (rank correlation −0.82), and
   setting it moves the answer the way rank predicts. A formal check is still owed.
5. **"Imagination" is a strong word for what it can detect.** It can detect a representation of
   order that is built, decodable and causally used, and say whether it exists before the
   question (standing) or is built when asked (on demand). It cannot detect imagery as
   experienced. "Standing versus on demand, and how much is built" is the claim it can support.

**What the detector's results amount to.** Trained networks compose on demand and build only as
much of the line as they need: the ends, then their neighbours, then nothing finer at this depth.
That is a clean result in a crowded area: the transitive-inference paper the reviewer cited
(Geerts et al., 2025) and the world-model probing work overlap with it. The detector's most
useful output turned out to be its own failure: an accurate probe that is decoupled from the
variable in use. That failure is the bridge to the new direction.

## The research question

**When does a reader of a model's internal state track the variable the model actually uses?**
And does that depend on how the reader was made: trained from outside, trained jointly with the
task, or trained into the model after the fact?

Three readers, all on the same networks and all scored by the same interventions:

| Reader | How it is made | Expected | Why it is interesting |
|---|---|---|---|
| A. External probe | A linear map fitted to frozen activations | Decoupled when a readable copy is more decodable than the used code (already seen) | The standard monitoring tool |
| B. Joint self-report | The network answers report questions ("is x at position k?") during training | Coupled (already seen: overlap 0.89–0.93) | Reports that grow with the skill |
| C. Trained-in self-report | Fine-tune a network that learned only the task to also answer report questions | **Unknown** | Like training a model to introspect: does it learn to read the variable it uses, or build a new readable copy that is accurate but decoupled? |

**Metrics.**

* **Accuracy.** Report accuracy on ordinary inputs.
* **Coupling.** The share of interventions on U (the alignment-search coordinate) that change the
  report as U predicts.
* **Leakage.** The share of interventions on the readable-but-unused part that change the report
  while the answer stays the same. A faithful reader scores zero.

The crux is to show a reader that is **accurate but decoupled**, and to find what training choices
produce one. Reader C is where the outcome is open, and it is the one most like current practice
(training models to explain or report on themselves).

**Variants.**

* **C1.** Fine-tune everything.
* **C2.** Fine-tune only the last layers.
* **C3.** Fine-tune with the report questions placed so that they can see only the readable copy.

C3 is the cleanest case for decoupling.

**Positioning (to read).**

* Probing and causality: Elazar et al. (2021), amnesic probing; Belinkov (2022).
* Alignment search: Geiger et al. (2023), and the illusion in Makelov et al. (2023).
* Introspection: Binder et al. (2024), *Looking Inward*; Lindsey et al. (2025), emergent
  introspective awareness.
* Chain-of-thought faithfulness: Turpin et al. (2023); Lanham et al. (2023).
* Probe monitors for deception: Goldowsky-Dill et al. (2025).
* Transitive inference in transformers: Geerts et al. (2025).
* mReasoner and syllogisms in PaLM 2: Eisape et al. (2024), for the reasoning-engine half.

This list is from memory and should be checked before citing.

## Working mode

You build, I review. `docs/EXERCISES.md` sets up the pieces in order: behaviour, probes,
patching, alignment search, then the first new measurement (how much of the used direction the
probe can see), then readers B and C. Each exercise has an answer key from results already in the
repository. The scripts in `experiments/detector_followups/` are worked solutions, so attempt each
exercise before opening them.
