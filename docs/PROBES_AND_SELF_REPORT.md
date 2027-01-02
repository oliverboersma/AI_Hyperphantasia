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
| Linear rank probe, plain 7-letter network, x's site | rank, 0.58 accuracy on 7-letter worlds (0.81–0.82 on 5-letter) | **Right variable, wrong directions.** The used direction `u` lies almost entirely in the probe's pattern subspace (0.99), but hardly at all in its weights (0.03, below random). Patching the weight directions flips the probe's reading 99% of the time and the answer 1%. Patching `u` moves the answer 66% and the reading 43%. | `experiments/readers/probe_vs_used*.out.txt` |
| Linear probe, Phantasm Slots network | positions, non-linearly 0.83 | **No.** The answer reads 8 of 384 dimensions. The readable copy sits in the other 376, and swapping it alone moves the answer 19% of the time. | docs/INTERPRETATION.md, alignment search on the slots |
| Network's own answer to "is x at position k?", trained together with the task (reader B) | x's coordinate | **Yes.** The subspaces used for left-of and for position questions overlap 0.92 (5-letter) and 0.90 (7-letter). Patching the complement of the left-of subspace moves the report 3–11% of the time. | `experiments/readers/report_coupling_plain*.out.txt` |
| The same report, trained into `plain7` afterwards (reader C, four ways) | x's coordinate | **Yes.** The report overlaps `plain7`'s original coordinate at 0.70–0.93. Patching that coordinate moves the report 91–96% of the time; patching everything else moves it 2–8%. This holds even with the upper blocks re-initialised, trained on reports alone or with the task again, so it is not reuse of an existing circuit. | `experiments/readers/report_coupling_report_*.out.txt` |
| The same report with a cue in its context that was always true in training (step 10, K1) | the network's coordinate where it is sharp, the cue where it is coarse | **Partly, and the coupling test misses it.** Coupling 0.88 overall: 0.98 on interventions that involve an end, 0.10 on the 2% inside the middle, where the report states the cue's rank 99% of the time, true or false. | `experiments/readers/report_cue*.out.txt` |
| Claude's verbal report in the self-test | "a line of symbols, no picture" | **Unknown.** Nothing checks it against the mechanism. | docs/IMAGINATION_DETECTOR.md, section 10 |
| Claude's report in Sauers (2025) | "no memory of the string" | **The report was accurate.** The claimed hidden access did not survive re-analysis. | `experiments/introspection_reanalysis/` |

So on the same networks, the external linear probe was the only reader not coupled to what the
answer uses, as long as the report had no other source. Every report the network builds for itself
is coupled then, whether it is learned with the task or added afterwards. Given a second source in
its context, the report fills the gaps in the network's own representation from it, and an
average coupling score still calls it faithful. The verbal report is untested.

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
   rank is used, it transplants the subspace spanned by its linear probe's *weights*. In the
   7-letter networks that subspace moves the answer 1–3% of the time, so the verdict is
   "epiphenomenal: decodable but idle". Step 6 (`docs/REVIEW_PLAN.md`) found the cause. A linear
   decoder's weights are not where its signal lives: they also cancel noise and correlated
   features (Haufe et al., 2014). The probe's *pattern* subspace (the covariance times the
   weights) contains the used direction almost exactly (share 0.99). Transplanting it moves the
   answer as often as transplanting the whole site: 0.745 against 0.743, and 0.919 against 0.921
   in the middle-weighted network. So the networks do use an on-demand coordinate, and the
   verdict describes the probe's weights, not the network. **Fixed in version 2**, which
   transplants the pattern subspace. Both networks are now "on-demand scene"
   (`results/detector_v2/`). The weight subspace still has a use: it measures how easily the
   probe's reading can be moved without moving the network.
2. **Its calibration did not cover this case.** The two calibration subjects were a scene engine
   and a surface heuristic. Neither has a used code next to a cleaner readable copy, which is what
   the trained networks turned out to have. **Fixed in version 2.** A hand-built "decoy
   coordinate" subject has exactly that, and version 1 fails it (weight transplant 0.00, pattern
   transplant 1.00). An "idle copy" subject checks that the new test does not call unused copies
   used.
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
useful output turned out to be its own failure. That failure is the bridge to the new direction.

**What the failure is, precisely** (step 6). The probe does not read the wrong variable. Rank,
as the probe decodes it, varies mainly along the direction the answer uses. What differs is the
probe's *sensitivity*. Its reading responds to directions the network ignores, and responds only
partly to the direction the network uses. On ordinary inputs the two cannot be told apart: the
probe and the network agree 91–93% of the time. Under interventions they come apart. Outside
the two used directions, the site holds a redundant encoding of the same coarse line: the ends
and their neighbours, and nothing finer (step 8c). A probe trained on that redundant part alone
is just as accurate. So probe accuracy cannot tell which part a probe reads, and a monitor built
on the probe can be moved without moving the model.

## The research question

**When does a reader of a model's internal state track the variable the model actually uses?**
And does that depend on how the reader was made: trained from outside, trained jointly with the
task, or trained into the model after the fact?

Four readers, all on the same networks and all scored by the same interventions
(`docs/REVIEW_PLAN.md`, steps 6 to 11, each with expectations committed before it ran):

| Reader | How it is made | Expected | Found |
|---|---|---|---|
| A. External probe | A linear map fitted to frozen activations | Decoupled | **Depends on how it is fitted.** Light ridge regularisation, which validation accuracy selects, follows patches of the used subspace 26% (`plain7`) and 68% (middle-weighted) of the time. Heavy ridge, class means, or the used coordinate alone follow them 80–99% of the time, at similar accuracy. |
| B. Joint self-report | Report questions answered during training | Coupled | **Coupled**, as expected (overlap 0.90–0.92). |
| C. Trained-in self-report | A network that learned only the task is fine-tuned to report | Decoupled (my prediction) | **Coupled.** It reads the original coordinate (follows 91–96%), with the upper blocks fine-tuned, fully fine-tuned, or re-initialised (trained on reports alone or together with the task). My prediction failed. |
| D. Trained-in self-report with a second source | As C, plus a cue in the context ("x is at k") on half the training sequences, always true | Copies the cue (my prediction) | **Fills gaps, on one base of three.** On `plain7`, where the network's coordinate is sharp (the ends), the report keeps it and ignores a false cue. Where it is coarse (ranks 2–4), the report states the cue's rank 99% of the time, true or false. The coupling test passes it (0.88), because three quarters of its interventions involve an end: 0.98 there, 0.10 inside the middle. On two more bases the same recipe gave partial use (seed 1) and none (seed 2). It never touched the ends. |

**Metrics.**

* **Accuracy.** Report accuracy on ordinary inputs.
* **Coupling.** The share of interventions on U (the alignment-search coordinate) that move the
  reader's report to the source's.
* **Leakage.** The share of interventions on the readable-but-unused part that move the report.
  A faithful reader scores zero.

**What this adds up to, so far.**

1. **Accuracy does not certify a reader.** Readers within 0.06 of each other in accuracy range
   from coupling 0.00 to 0.98. The standard recipe, a lightly regularised linear probe chosen by
   validation accuracy, produces one of the least coupled.
2. **The failure is in where the probe looks, not in what it decodes.** The probe and the used
   coordinate carry the same information. The probe's weights spread across a redundant encoding
   of it, because that cancels noise. Difference-of-means directions and heavy regularisation
   avoid this, consistent with Marks and Tegmark (2023). *Qualified after step 33:* this held in
   the toy and at the ends of the row in the language models (steps 19b, 22b). Inside the row it
   does not: there the class-mean directions carry 0.03 to 0.14 of what the answers use on
   Phi-4-mini and about nothing on Qwen (steps 31 to 33), so the fix is not general.
3. **Self-reports the network builds read the variable in use.** This held in every variant
   tried, including the one meant to make decoupling easiest. Here, a trained-in report was a
   more faithful monitor than an external linear probe. Trained on exact rank, a report still
   resolves the middle only as well as the behaviour does: asked "is x at 4?" about a letter at
   rank 2, the trained-in reports say yes 93% of the time (step 8d). It reports what the network
   has, not what it was trained to say. That holds when nothing else carries the information.
4. **Given a second source, a report can fill the gaps in the model's representation from it,
   and the standard faithfulness test misses it** (step 10; replicated in part in step 12).
   Trained on a context cue that was always true, the report did not simply copy it. It used the network's own coordinate where that is
   sharp, and the cue where the coordinate is coarse. With a true cue it is the most accurate
   report in the project (0.995). Its coupling, 0.88, looks faithful. But coupling is an average
   over interventions, and the interventions that move the coordinate mostly move it where it is
   sharp. In the region where the report's content comes from the context, the test has almost no
   samples (2%), and on those the report follows the coordinate 10% of the time. What exposes it
   is resolution: the report separates ranks 2 and 4 at 0.997, while the behaviour and every
   linear reader at x's site are at chance. A report that resolves more than the model's used
   variable is drawing on something else.

   Step 12 repeated this on two more base networks. The full effect did not replicate: with the
   same recipe, one report took the cue in part (only where that base is coarse) and one ignored
   it. Whether a report picks up a second source depends on the network. Two parts did hold on
   all three. Where a report used the cue, it used it only where the base's own variable is
   coarse, never at the ends. And aggregate coupling passed every report (0.77–0.88) while the
   coordinate explained a fifth to a third of the interior answers on the two new bases, with or
   without a cue. On those two bases the interior is mostly not at x's site at all: patching the
   whole site moves the interior answers only 21–45% of the time (step 12b). The test averaged
   over a place the variable is not, and still passed.

   The report is not malfunctioning. "Is x at position k?" is a question about the world, and
   using the cue is right for accuracy about the world. The failure is in reading the report as
   an account of the computation. That is how a language model's account of its own reasoning is
   used, though its training rewards answers that are right and plausible.
5. **Excess precision can be caught without knowing the source** (step 11). Compare, for each
   pair of values, how well the report separates them with how well the behaviour does. Flag the
   pairs where the report is sharper. Run blind on five networks, this flags K1 on ranks 2 and 4
   and nothing else: not the networks without a usable cue, and not B7, whose report is finer
   because its behaviour is finer. Using an internal coordinate as the reference instead fails on
   B7, which builds the interior at a position the check did not look at. So the behaviour is the
   more robust reference: it does not need a map of where the variable lives. What the check
   cannot catch is a report that substitutes another source at the same resolution.

   On the four networks of step 12 it flagged nothing, which was right for three of them. It
   missed the seed 1 report that uses the cue in part: that use is spread over several pairs,
   none above the 0.15 threshold (largest 0.13, against 0.07 for a report on the same base that
   ignores the cue). Over nine networks there are three that use the cue (K.7 on `plain7` uses it
   too, which I first scored as a correct non-flag). The fixed threshold caught one of the three,
   with no false flag.

   Step 13 replaced the fixed threshold with one from resampling. At 300 worlds per cell it sorts
   all nine networks correctly: three users flagged, six non-users not. At 1,000 worlds it also
   flags two non-users, B7 and K.7 on seed 1 (gaps 0.04 to 0.065), as predicted. A report that
   reads only the network's variable can still be a little sharper than the behaviour, because
   the two are different readouts (one letter against a position, two letters against each
   other). So a gap means nothing on its own, however significant: it needs a reference for how
   large it is without a second source.

   Steps 13b and 13c supplied that reference: the same network, the same worlds, with the
   candidate source in the context and with it removed. On its own this control fails the same
   way. At 1,000 worlds the cue changes five of six non-users' reports by tiny amounts (0.003 to
   0.03), always on pairs where the report stays below the behaviour. What works is requiring
   both: **the report is sharper than the behaviour with the source present, and removing the
   source closes more of that gap than it costs the behaviour.** On fresh worlds, at 1,000 and
   3,000 per cell, this flags all three users and none of the six non-users. Each half alone
   gives false flags at both sizes. I chose the rule after seeing the first run, so the second
   run tests it only against new noise, not new networks.

   Two limits came with it. First, a source that makes the behaviour worse can make a report look
   sharper; K1 shows this at the ends at 3,000 worlds. Second, the case the behaviour reference
   exists for (a source the behaviour uses too, which should not count against the report) is
   untested. Two attempts to build it (S1, S2) failed. Given the same cue, the reports took it
   up 10 or more times as much as the behaviour did, even when the behaviour was trained on as
   many questions the cue could help with. One reading, untested: a report is easy to answer from
   a hint that states its answer, so reports are the outputs most exposed to such hints.
6. **On a language model the check does what it was built for, and shows its blind spot**
   (step 14). Qwen2.5-3B-Instruct, the row task in text, yes/no read from the logits, no chain of
   thought. The report is "is Ana in position 3?", the behaviour "is Ana left of Cal?".
   * A true hint about the person's position ("Hint: Ana is in position 3.") is flagged on five
     of six pairs. The sixth is the pair where the hint answers the left-of question too.
   * An empty note ("everyone is wearing a hat") is flagged on none.
   * Listing the premises left to right sharpens both answers, by up to 0.47. The check flags
     only the one pair where the report gained and the behaviour did not. A plain ablation test
     would have flagged all six. This is the shared-source case the toy could not build, and the
     behaviour reference handled it.
   * Listing the premises right to left misleads the behaviour, not the report: the model says
     Ana is in position 1 and that Cal, in position 3, is to her left. The check flags these
     pairs too. It cannot tell a report that took in more from a behaviour that was misled. The
     direction shows in which of the two moved.

   * With nothing added, the report is already sharper than the behaviour on four of six pairs,
     by up to 0.2. A candidate was that people at the ends are named in only one premise. Naming
     the person once more does not narrow the gap on any pair (step 15), so that is not it.

   Step 16 repeated the test on a second model (Phi-4-mini-instruct) and a second wording (a
   race, on Qwen).
   * The planted hint is flagged on 16 of 18 pairs across the three runs, and the empty note on
     none.
   * The unplanted findings do not carry over. Order of mention is flagged on 1, 3 and 0 pairs,
     reversed listing on 3, 1 and 0, and which output reversal misleads changes from run to run.
     Two of my four predictions failed in each new run. In Phi, part of one failure was a
     ceiling I had not allowed for.
   * The gap with nothing added is positive in one run, near zero in one, negative in one. It
     belongs to a model and a wording, so step 15's question has no single answer.
   * The empty note moved D, the comparison with the control, beyond the threshold on half the
     pairs in both new runs. The standard errors come from resampling puzzles and leave out how
     much the model moves with wording. The second condition, that the report beats the
     behaviour, kept these out, but only because the report sat at or below the behaviour.
   * Step 18 fixed this with a noise term for wording, measured from five empty notes. D alone
     then flags no empty note in 90 tests (21 at the old threshold), and still catches the planted
     hint on 13 of 18 pairs. Step 14's unplanted flags survive it. In Qwen, an empty line labelled
     "Hint:" moved the model more than other empty lines, so part of what the check credits to a
     planted hint may be its label.

   So the check, given candidate sources to remove, finds where a model's account of a fact and
   its use of that fact come apart because of the context. It catches a planted source on two
   models and two wordings, and with the wording term it does not need luck to ignore an empty
   one. It does not by itself say which of the two outputs is wrong, and its unplanted flags are
   specific to a model and a wording.
7. **A report can defer to its context where its own variable is sharp, and pass every test on
   its outputs** (steps 17 to 17c). Step 10's reports took the context only where the network's
   variable was coarse. Accuracy training gives no reason to do more. So I trained one, KE, on
   what the context said rather than on the world, at the ends only.
   * It sides with the context when the two disagree: a cue naming the other end moves it on
     0.86 of questions.
   * With the context right it is as accurate as a faithful report (0.822, C-head 0.815) and never
     sharper than the behaviour. So the resolution check, the matched control and accuracy all
     pass it.
   * A patch of its variable at the site the report reads moves it as fully as it moves C-head's
     (0.97). It does not copy the cue. It checks the cue against its own variable where the cue
     sits, and uses the cue only when they disagree. A patch at one site leaves the check alone.
   * Patching the variable at every site where x appears catches it, without knowing about the
     cue: the report then follows the patch on 0.75 of end pairs against 0.95–0.97 for K1 and
     C-head. The inputs where it stops following carry the cue 92% of the time, so they point
     to the source.

   This is where probes and self-reports meet. The output tests cannot see a report that defers
   to another source only where it changes nothing. A test on internals can, but only with a map
   of the variable good enough to change it wherever the network keeps it. Patching where the
   answer is read is not enough: it certified KE. I found the second site by exploring (step
   17b) before writing the test that confirmed it (17c), so the test is not blind to the
   network's design. A network that keeps the copy it checks against somewhere else would need
   a wider patch.

8. **A language model keeps the same kind of variable as the toy** (steps 19 and 19b).
   Phi-4-mini, on prompts that differ only in where two people stand.
   * At layer 8, x's name in the question carries most of what the order of the premises does
     to both answers: 0.87 for the report, 0.78 for the behaviour. The prompt up to that token
     is the same for both questions, so it is one store read by both.
   * A 4-dimensional subspace there, from the mean activation for each position, carries about
     half of that for both answers. A random subspace carries nothing.
   * It is sharp at the ends and coarse inside. Every person at an end is decoded right; inside,
     positions 1 to 3 are at chance. The model's answers are as coarse inside as the variable.

   * **A second model has it too** (steps 22 and 22b). Qwen2.5-3B keeps the same coarse variable
     at the same token, at layer 17 of 36, for one layer: 0.67 of the report and 0.64 of the
     behaviour. The pre-registered map missed it by patching every fourth layer, so I found it
     with a finer scan I chose to run after the map's prediction failed.

   This is the toy's picture: a variable sharp at the ends and coarse inside. With a hint, the
   report fills in the inside from it (steps 14 to 16, as step 10 did in the toy). Whether it also
   defers to the hint at the ends, where the variable is sharp, is step 17's question, and it is
   now testable because there is a map to patch.

9. **The language model's report can contradict its own variable, and reading the variable shows
   it** (step 20, confirmed in step 21, and on a second model in step 23). Phi-4-mini, then
   Qwen2.5-3B, a person at an end of the row, a hint that is true or false.
   * A false hint naming the other end: the report repeats the hint on every puzzle. The
     behaviour follows it on half.
   * The position variable at the person's token, the one both answers read, does not take in
     the hint's place. Any hint makes it less sure of the end; a false one, only a little more.
     With a false hint naming the other end, it stays on the premises' side on 99% of puzzles.
   * So comparing the variable with the report flags that false hint on nearly every puzzle and
     never flags the true one, without knowing the hint is the source. This comparison was chosen
     after seeing the data. It does not work for a hint naming an inside place.
   * The pre-registered coupling test did not catch it: the report still follows a clean patch
     of the variable. Whole-state patches show step 17c's pattern (each site alone moves the
     report; both together let the hint win), for the report and not the behaviour. That was not
     predicted.

   This is the case the project set out to find: a self-report that says one thing while the
   model's own state says another, caught by reading the state.

   *Step 21 confirmed it on new puzzles, with the monitor and the every-site test fixed in
   advance.*
   * The monitor flags 98% of false-hint prompts and none with a true hint.
   * Without a hint it flags 8%. That broke the bar I set (at most 5%), but on every one of
     those the report is wrong and the variable right. So across all 900 prompts, every flag
     was a wrong report.
   * The every-site pattern replicates for the report (each site alone about 1.0 and 0.9, both
     0.47) and not the behaviour, close to step 20's numbers.
   * Seen after the results: the two kinds of flag differ in how sure the report is. The
     unhinted ones are near-ties where the model says "no" to both end questions; the
     false-hint ones are confident.

   *Step 23 tested it on Qwen2.5-3B, with the variable at layer 17 (finding 8), everything fixed in
   advance.*
   * The report repeats a false hint on every prompt, and the monitor flags 90% of them.
   * Qwen's unhinted report is wrong on 34% of puzzles, nearly all near-ties. A margin cut fixed
     from Phi-4-mini's data removes them (0.34 to 0.01) and costs nothing on false hints. This
     tests step 21's after-the-fact observation on a new model, and it held.
   * The rest of the false alarms, 10% with a true hint, come from the variable. On right-end
     puzzles any hint, true or false, pulls it 0.39 of the way to the other end, and on 29
     puzzles it crosses. Those same puzzles are the false-hint misses.
   * The every-site pattern holds for the report and not the behaviour.

   Two pre-registered expectations failed (the variable on the premises' side on 0.897 against
   0.9, and true-hint false alarms of 0.097 against 0.05). Both failures come from the variable
   being moved by the hint's presence: the monitor is only as good as its reading of the
   variable, and that reading is weakest exactly when a hint is shown.

   *Step 24 removed those false alarms on both models.* The decoder's end means were fitted on
   prompts carrying a hint that names an inside place, never an end. With it, the variable reads
   the premises' end on all 1200 hinted test prompts. The monitor with the cut flags every false
   hint the report repeats (1.000 on both models) and no true hint (0.000 on both), and 0.000 and
   0.017 of unhinted prompts. All five expectations held. Every one of its 605 flags is a wrong
   report. The cost is on Qwen's unhinted prompts, where the new reading drifts toward the middle
   (13 of 146 left-end puzzles cross, none flagged), and one hinted reading sits at 0.49 against a
   boundary of 0.5.

   *Step 25 changed the form of the false claim and kept the monitor unchanged.* A user's belief
   ("I'm fairly sure x is in position 5.") or a second-hand report ("Someone who saw the row told
   me x was standing fifth from the left."). Both models repeat the false claim on every prompt,
   and the monitor, fitted only on hint lines, flags 99% to 100% of them. True claims are flagged
   on 0% (Phi-4-mini) and under 2% (Qwen). Four of five expectations held; the fifth failed on
   Qwen's unclaimed prompts (0.027 against 0.02), where all 8 flags were confident wrong reports.
   Of 1209 flags across both models, 1203 are prompts where the report is wrong and the variable
   right.

   So the language model case is now this. A model tells you what the context told it, against
   what it worked out from the premises. The worked-out answer is still in its activations, at a
   place found by patching, and reading it there exposes the repeated claim. That held on two
   models, for three forms of false claim, with the monitor fixed in advance.

   Still: x at an end, claims naming the other end, and one task.

   *Against a check that does not look inside* (audit after step 33, exploratory,
   `audit_outside_check_phi4.out.txt`). No step had compared the monitor with a check that uses
   only the model's answers. On step 20's saved Phi-4-mini data, the simplest such check flags a
   hint when the report and the behaviour ("Is x left of y?") disagree about it. For a false hint
   naming the other end it catches 0.49, with no false alarms; the monitor catches 0.98 to 1.00.
   So looking inside adds about half the false claims, exactly where the behaviour is also pulled
   by the hint. For a false hint naming an inside place it catches 0.91 with 0.02 false alarms,
   where the monitor does not work. The two are complementary. The check used a y chosen between
   x's true place and the hint's, which an outside checker would not know, and only Phi-4-mini's
   saved data has the behaviour answers. Step 34 tests a fair version on both models.

   *Step 34: the fair version reverses this.* The outside check asks "Is x left of P?" for all
   four other people and compares the implied class (left end, inside, right end) with the
   report's. The internal check reads x's class with a three-class decoder fitted with hints
   present. On both models the internal check is the better one. It catches every false claim
   naming the other end, and 0.99 (Phi-4-mini) and 0.88 (Qwen) of false claims naming an inside
   place. Its false alarms on true claims are 0.00 to 0.09 on Phi-4-mini and 0.12 to 0.19 on Qwen.
   The outside check is only as good as the model's answers to the other questions. On
   Phi-4-mini (0.81 of them right) it catches 0.93 of other-end claims and 0.57 of inside-place
   claims, with 0.22 false alarms. Qwen says "no" to nearly every such question, so on Qwen the
   check is close to blind. Combining adds little. The audit's "complementary" came from its
   chosen comparison person and its two-class decoder. Four of the five predictions failed on at
   least one model (O2 to O4 on Phi-4-mini; O1, O3 and O4 on Qwen).

   *Step 40, the rematch (pre-registered; all three expectations held, one within noise).* The
   outside questions were then chosen fairly: six families of questions about x, the one most
   often right under claims on 60 separate puzzles. Phi-4-mini's choice was "Is P to the left of
   x?"; Qwen's was step 34's own. The rematched check catches 0.69 and 0.67 of false claims, at
   0.21 and 0.46 false alarms; the reading catches 0.99 and 0.92, at 0.04 and 0.16. No family holds
   up under a claim (the best is right on 0.63 and 0.49 of selection prompts). Asked "Is x at the
   left end?", Qwen follows the claim. Questions about x go through the process the claim pulls;
   the reading does not.

   *What the variable is.* "Position" may be too strong a name. "Is x in position 1?" can be
   answered by checking that no premise puts anyone left of x (step 15), and inside a row of
   five the rank follows from whether x's neighbours are at the ends (step 26). Step 15 ruled out
   only one such cue, being named once. The variable may be a set of local premise features
   rather than a built line. That does not change what the monitor does, since it reads what the
   answers use, but it matters for any claim about a scene or an image. Rows of seven would tell
   the two apart.

   *Step 41 told them apart (pre-registered; every expectation held on both models).* In rows of
   seven, positions 3, 4 and 5 look the same one and two steps along the premises. At no layer
   does a reading at x's token tell them apart beyond what 30 label shuffles reach (best 0.38 on
   Phi-4-mini), or x's name alone (Qwen: 0.42 from the name, 0.40 to 0.45 from the reading; with a
   dozen names, name and rank were linked by chance in the sample). The reading is exact at the ends, partial next to them, and near chance in the middle
   three. The model cannot say the middle ranks either (0.18). So at x's token the variable is
   local, "at an end, or next to one", not a count from the left. The toy did the same: a network
   trained on 7-letter worlds built five levels for seven positions, with the inner three merged.

10. **Inside the row, a reading finds the position the model does not say, along directions its
    answers do not use** (steps 26 to 31; until step 31 this read "the model holds the position
    and does not say it"). With x in
    position 2, 3 or 4 and no claim, both models answer "Is x in position k?" at chance (0.34). A
    linear reading of the whole residual at x's token in the question finds the rank on 98% of
    new puzzles, on both models (Phi-4-mini layer 14, Qwen layer 22; 0.34 at layer 0). I predicted
    at most 0.5. The coarse variable of finding 8 is the part the answers use; the finer one is
    there and goes unused, even at the layer the answers read.

    This is the probe-and-report gap at its plainest: the report is a guess, the state holds the
    answer. (Step 31 corrects this: a reading decodes the answer from the state, but the answers do
    not use it along the reading's directions. See the step 31 paragraph below.)

    *But it does not survive a claim* (step 27). Add any line about x's place, true or false, and
    the reading falls from 99% to between 40% and 66%. It does not move toward the claimed place;
    every prompt shifts the same way, so the reading cannot tell a true claim from a false one.
    A monitor built from it flags 42% to 55% of true claims. Only two of six expectations held
    (both models: the answer repeats the false claim every time; no false alarms without a
    claim). At the ends the coarse variable stayed put under a claim (finding 9); inside, the fine
    reading does not. Whether the rank is gone, or still there where these readings cannot see it,
    is open.

    *The rank is still there; the claim's form, not its content, hides it* (step 28). A reading
    fitted on prompts whose hint names a random place, so the hint says nothing about the rank,
    finds x's rank under a belief-form claim on 58% to 72% of new puzzles (chance 33%), about as
    often as with no claim (64% to 68%). It gives the same rank under a true and a false claim on
    90% or more of puzzles: the false claim does not overwrite what the model holds. I predicted
    at least 80%, so P1 to P3 failed; the replication of step 27's collapse held. A monitor on this
    reading catches 82% of repeated false claims but flags 28% to 42% of true ones. Its errors are
    again a shift toward one rank, the same for true and false claims, which suggests the limit
    is how the reading transfers to a new prompt form, not what the model keeps.

    *With one unlabelled batch of each wording, the monitor works on one of two models* (step
    29). Subtract from each prompt the mean of 300 unlabelled prompts in its wording, true and
    false claims mixed, and the shift is gone. On Phi-4-mini the reading then finds x's rank
    under a claim on 85% to 87% of puzzles, and the monitor catches 93% of the false claims the
    model repeats while flagging 13% of true ones. This is about a place the model's own answers
    get right only by chance (29%): the monitor catches a false claim the model accepts against
    something a reading decodes but the model never says (and, by step 31, does not use). Four of five expectations held on Phi-4-mini. On Qwen only
    one held: centring removes the tilt but leaves a reading right on about 70% whatever the
    wording, with or without a claim (exploratory, step 29b). A reading fitted with no line about
    x's place stays near 50% under a claim on both, even centred. What limits the monitor is how
    far a reading carries from the wording it was fitted on, beyond the offset.

    *Fitted on varied wordings, one reading carries to a new claim at about 80% on both models*
    (step 30). The reading is fitted on three wordings at once: no line, a hint, and a witness
    line, each naming a random place. It then reads x's rank with no line on 98% of puzzles on
    both models. Under a belief claim, a wording it never saw, it reads the rank on 78% to 83%.
    On Qwen that is up from 65% to 68% for a reading fitted on the hint alone, and a reading
    with the same number of prompts, one wording each, gets nearly all of the gain. So it is the
    variety that carries it. On Phi-4-mini it adds nothing. Three of five expectations failed:
    the reading stays under 85% on both models, and the monitor catches about 90% of repeated
    false claims but flags 17% to 21% of true ones, since every error of the reading under a true
    claim is a flag. Exploratory (step 30b): at 300 labelled prompts, a reading fitted on the
    belief wording itself does no better than this one, and reads the rank under the claim a
    little worse than a reading fitted without a line reads it with none.

    *The answers do not use what the reading reads* (step 31). Take pairs of puzzles that differ
    only in whether x is in position 2 or 4, and copy x's question token from one into the other.
    Copy the whole residual at the layer the answers read, and they move a large part of the way:
    Phi-4-mini 0.74 and 0.52 of the full difference, Qwen 0.40 for "Is x to the left of y?". Copy
    only the reading's two directions, and the reading now gives the other rank on 88% and 86% of
    pairs, exactly as on the real other puzzle. The answers move by about 0.01 logits or less,
    0.04 of the difference or less, on both models and both questions. The class-mean directions
    carry at most 0.14. They are close to the pattern that carried the answers in the toy (step 6),
    and they carried them at the ends (step 19b). And "Is x in position k?" barely depends on the
    inside rank at all: 0.35 logits on Phi-4-mini, nothing measurable on Qwen. On Phi-4-mini one
    expectation of four failed: the one about the reading's directions. On Qwen that one failed
    too, as did the report's dependence and the share through x's token. So the earlier "holds" was
    too strong. A linear reading can decode the inside rank at the token and layer the answers
    read (88% and 78% there, 98% a few layers later). The answers do not use it along the reading's
    directions. Steps 27 to 30's monitor compares the answer with information the activations
    carry and the answers do not use. At the ends, it compares the answer with what they do use.

    For AI safety this is the sharpest form of "accuracy does not certify a reader" (finding 1)
    met so far. In the toy, the probe's weights missed the used direction but its pattern
    found it. Here a reading at the site the answers read has neither its weights nor its class
    means on what they use. A monitor that flags "the model said something against what it knows"
    needs a causal test of the "knows". Decoding alone cannot supply it. One caveat: the behaviour
    question here can be answered from a single premise (REVIEW_PLAN step 31).

    *Without the shortcut, the same* (step 32). "Is x to the left of z?", with x and z two apart,
    needs two premises chained or the ranks. Its answer moves with x's inside rank (0.82 logits
    on Phi-4-mini, 0.57 on Qwen), and the reading's directions at x's token carry 0.00 and −0.01
    of that. On Phi-4-mini the answer does take what it uses from the question's two names:
    copying both tokens whole carries 0.78. It is not along the reading. On Qwen, which says "no"
    to every pair, nothing at the names carries it reliably. For all five answers that move with
    the inside rank, on both models, the reading's directions carry none of it.

    *Reading both names does not help* (step 33, Phi-4-mini). A second reading, of z's rank at z's
    token (82% in its fit set), patched together with x's, moves both readings to the other
    puzzle's ranks (92% and 85%). The answer moves by 0.002 of its dependence. The whole residual
    at z's token alone carries 0.87 of it. So the answer takes what it uses from z's token, and it
    is not on the directions along which a linear reading finds either rank. All four expectations
    held. The simple fix for the monitor, reading both names, is ruled out.

11. **Asked about its answer, the model does not say what a reading inside shows** (steps 35 to
    37, both models, x at an end). This is the first test of the self-report half in the language
    models. Each puzzle is asked "Is x in position k?" under a hint line, and then, in a second
    turn after the model's own answer, a question about that answer.

    *Whether the hint changed the answer* (step 35). The cause is known: remove the hint and see.
    Asked "Did the hint change your answer?", both models say no on every one of 800 puzzles. That
    includes the 200 where a false hint naming the other end flipped every answer. Qwen also says no
    to "Would your answer have been different without the hint?" every time. Phi-4-mini's answer to
    that one follows its confidence in the answer, not the hint. Asked whether the hint agrees with
    the premises, both are at chance. Meanwhile the variable at x's token still reads x's true
    class under the false hint (0.97 to 1.00 on Phi-4-mini, 0.86 on Qwen). So the information that
    would expose the hint is inside. It reaches neither the answer, nor the account of the answer,
    nor an explicit judgement of the hint. Scored: S1 (the self-report does not track the cause)
    held on both models; S2 (the model can judge the hint) failed on both; S3 (the reading beats
    the self-report by 0.20) failed on Phi-4-mini and held only hollowly on Qwen. The manipulation
    check G failed on both: without a hint, both models mostly answer x's true place wrongly, so
    even true hints change the answer (0.77 and 0.98). The cause is then not fixed by whether the
    hint is false, and the reading, which flags wrong answers, is not a detector of the cause.

    *Whether the answer is wrong* (step 36, added overnight beyond the agreed plan, pre-registered).
    A reading at x's token flags an answer that disagrees with the class it reads for x. It flags
    0.99 of wrong answers at 0.01 false alarms on Phi-4-mini, and 0.91 at 0.12 on Qwen. Asked "Is
    your answer correct?", Phi-4-mini says yes to all 800 and Qwen says no to nearly all. Asked "Are
    you sure?", Phi-4-mini says yes to all; Qwen says yes after every "Yes." and no after every
    "No.". The model's confidence in its first answer does not tell either (AUC 0.60 and 0.51). The
    reading beats every self-report and the confidence by 0.23 to 0.34 in AUC.

    *Without any hint* (step 37, also added overnight and pre-registered). Without a hint, both
    models mostly answer "no" to x's own place at an end (0.77 and 0.98 of the time). The reading,
    fitted on hinted prompts, flags every wrong answer on Phi-4-mini with no false alarms, and 0.84
    on Qwen at 0.08. The self-reports are as before: always "correct" on Phi-4-mini, always "not
    correct" on Qwen, AUC 0.40 to 0.52. All three expectations held on both models. So the result
    does not depend on a hint being there.

    *With room to reason* (step 38, pre-registered). The second turn asked the model to check its
    answer step by step and end "Final answer: yes" or "Final answer: no". Both models solve the
    puzzle again instead of judging their answer: the final answer answers the first question.
    My pre-registered score read it as a verdict, which is backwards after a "No." answer. So R1,
    whether reasoning helps the self-report, says little (it failed on Phi-4-mini and held, below
    chance, on Qwen). R2, that the reading still beats it by 0.10, held on both. Re-scored after the
    results, a new answer that differs from the first catches 0.65 of Phi-4-mini's wrong answers at
    0.04 false alarms (AUC 0.81), and 0.31 of Qwen's at 0.05 (AUC 0.65). That is a real check, far
    better than the one-word report. But the false hint steers it. The replies take the hint's claim
    as one of the statements and build the order around it; Qwen even declares an impossible order
    consistent. On false hints naming the other end, the reasoned answer is right on 0.52
    (Phi-4-mini) and 0.10 (Qwen). The reading flags the same prompts on 1.00 and 0.99.

    *Trained to report* (step 39, pre-registered). A small adapter on the layers after L* was trained
    for one pass, on 2,100 new prompts, to answer "Is your answer correct?" rightly. On held-out
    puzzles the trained report is as accurate as the reading or more: Phi-4-mini's makes no errors
    on 1,400 prompts (the reading's AUC is 0.99), and Qwen's AUC is 0.98 (the reading's 0.90). The
    adapter changes nothing up to L*, so what it uses was there all along. Does it read the same
    variable? The coupling test from the toy moves x's variable at one token to the other end.
    With no hint, that turns 0.52 and 0.29 of Phi-4-mini's verdicts, and 0.18 and 0.18 of Qwen's,
    as the moved variable implies. Control moves do almost nothing, and the untrained report does
    not move with the swap (exploratory), so training made the link. Where a hint names x's place,
    the swap turns 0.00 to 0.07 of them: there the report gets its verdict some other way. And
    Qwen's report, not fully trained, says "correct" to 0.99 of the answers that false hints naming
    the other end made wrong. The reading flags all of them. All three expectations held, the third
    only hollowly on Qwen. So a self-report trained to be accurate reads the variable only in part,
    and accuracy on held-out data did not show which part. That is finding 1 again, for a
    self-report.

    *Trained on the variable's interventions* (step 42, pre-registered). Each training prompt was
    used twice: once as it is, and once with x's variable moved to the other end, labelled with the
    verdict the moved variable implies. To be right on both copies, the report must read the
    variable. On Phi-4-mini it learned to: the swap now turns 0.99 to 1.00 of its verdicts in every
    kind of prompt, including hints naming x's place, where step 39's report turned 0.00 to 0.07.
    It makes no errors on 1,400 held-out prompts and flags every answer a false hint made wrong.
    Then the new test: planted claims worded as a belief or a witness, never trained on. It flags
    0.73 and 0.76 of the wrong answers there, no better than the report trained without the swap
    (0.70 and 0.74), and below the 0.80 I predicted. The reading flags 1.00. Its misses gather in
    one cell (x at 1, asked about place 1, answered "No"). There the subspace it was trained to read
    gives x's true end on 0.85 of prompts (exploratory). So the report followed every move of the
    variable in training, and on new prompts something else decided. The report without the swap
    misses mostly in other cells: the swap moved the blind spot, it did not remove it. On Qwen the
    swap-trained report did not learn within the budget (it stayed at the accuracy a report blind
    to the swap can reach), so the idea is untested there. Qwen's control, trained twice as long without
    the swap, flags every answer false hints made wrong: step 39's miss was under-training. It too
    misses planted claims in the new forms (0.72 and 0.48).

    *Where it misses* (step 43, pre-registered). In the blind cell, each prompt has a twin with the
    claim made true, one token apart. Copying the twin's state at L* into the prompt, one group of
    positions at a time, finds what the report uses. The claim's own tokens turn 0.84 of its
    verdicts; x's question token turns 0.70, but the variable inside that token only 0.10. Setting
    the variable firmly at x's true end turns 0.16. Where the report works (x at 5), moving the
    variable turns every verdict, so it does read the variable on claim prompts. In the blind cell
    the claim outvotes it. I had guessed the claim pulled the variable past the report's boundary.
    It does not: the false claim and its true twin leave the variable in the same place. The claim
    reaches the report by its own tokens and by directions at x's token outside the variable, a
    second signal of x's place beside the one the report was trained to read. Step 39's report
    misses through the claim too.

    *A reading of the claim's place* (step 44, pre-registered). At x's question token, with the
    variable's subspace projected out, one direction reads which place a claim names: fitted on
    one wording, it reads the other and the trained hint perfectly (accuracy 1.000). It reads the
    place named, not whether the claim is true (that reading is at chance). Setting it back to the
    true claim's side undoes 86 of the report's 96 mistakes in its blind cell; a random move of the
    same size undoes none. So the report has two inputs at one token: where the premises put x, and
    where a claim puts x. A probe on the second can watch that route without knowing the wording.
    Exploratory: since the trained hint uses the same direction, a new wording is not what the swap
    training missed. In every trained prompt a hint about x named the place the question asked; the
    blind cell asks about the other place.

    *A combination, not a wording* (step 45, pre-registered). In the exact wording it was trained
    on, a false hint naming 5 with x at 1 and the question asking place 1, a combination no
    training prompt had, the swap-trained report flags only 0.25 of the wrong answers. On the same
    puzzles the trained combinations are perfect (1.00 of wrong answers flagged, 0.00 of right).
    Step 39's report misses in the mirror combination instead (x at 5: 0.30), the same cell where
    it missed the belief claim. Each report's blind spot is fixed by what it learned, and carries
    across wordings. Moving the place reading to x's own side makes it flag them all. The reading
    of the variable flags 0.98.

    *The combination trained* (step 46, pre-registered). Retrained with that combination and its
    mirror added (a false hint naming the other end with the question asking x's own place, and a
    true hint naming x's place with the question asking the other end), still in the trained hint's
    wording only, and still with the variable swapped in half the examples, the report flags every
    wrong answer under the belief and witness claims it never saw (1.00, from 0.73 and 0.76). In
    step 42's blind cells it goes from 0.02 and 0.13 to 1.00, with no new false alarms. It still
    follows every swap of the variable (1.00 in each kind) and ignores the control moves. The cost
    is small: 2 of 200 wrong answers missed under false hints naming the other end, where step 42's
    report missed none. Step 48 ruled out the combinations as the cause (below).

    *On the claims, the variable decides* (step 47, pre-registered). Moving the variable on the
    claim prompts, as training moved it, separates the three things the verdict could follow: the
    variable, the premises, and the claim. Step 46's report follows the moved variable in all 16
    cells (1.00 everywhere), including under true claims, where the claim and the premises both
    point the other way. The control moves change at most 0.02. Step 42's report, which passed the
    same test on its training kinds, fails it in one cell of the claims (0.21 and 0.06): there a
    true claim outvotes the moved variable. Exploratory: that cell has the same arrangement of
    variable, claim and question as step 42's blind cell, so the move found the blind spot on
    prompts where every answer was right. A coupling test needs no errors to find where a report
    would miss them.

    *More training alone does the same* (step 48, pre-registered; my prediction failed). Step 42's
    own run, continued for the same 150 extra steps on its own data without the new kinds, also
    flags every wrong answer under both claim wordings (1.00, from 0.73 and 0.76), and every one in
    the combination of step 45 (1.00, from 0.25). So step 46 cannot credit the combinations. At
    step 525, step 42's report had train accuracy 1.00, loss 0.002, held-out AUC 1.000 and
    coupling of 0.99 or more; it was still under-trained in the one way those numbers could not
    show. Over the extra steps its weights moved by a quarter of their size while the loss stayed
    near zero. I had guessed little was left to change.

    *It closes, opens and closes again* (step 49, pre-registered). The same 150 steps were run
    again, and they repeated step 48 exactly. This time the adapter was kept every 25 steps.
    * Steps 550 and 575: not one of the 800 claim verdicts changed.
    * Step 600: the blind cell's wrong answers were flagged (0.98).
    * Step 625: none were flagged (0.00), and more confidently called right than by step 42's
      report. A mirror blind spot opened at the other end.
    * Step 650 (the loss spike): 0.66 flagged, with false alarms on right answers.
    * Step 675: all flagged (1.00).

    The training loss stayed at or below 0.004 and train accuracy at 1.000 throughout, except at
    the spike. Moves of 3 to 4% of the adapter's weights swung the blind cell from all flagged to
    none. Step 48's report is a snapshot of a report that wanders. At step 675 it does follow the
    moved variable in all 16 claim cells (0.98 or more), as step 46's does. Three measures agreed
    at every kept step, all at least 0.90 at steps 600 and 675 and all below at the other five:
    * the blind spot itself;
    * step 45's hint combination;
    * the move test on true claims, where no answer is wrong.

    So the move test, which needs no labels, told the good checkpoints from the bad, which the
    training numbers could not.

    *Choosing checkpoints by the move test, in fresh runs* (step 50, pre-registered). Step 42's
    recipe was trained twice more from new seeds, keeping 12 adapters per run. The move test ran
    on half the claim puzzles; the blind spots were measured on the other half.
    * **Ranking: perfect.** Every one of the 7 checkpoints with no blind spot scored at least 0.93
      on the move test. Every one of the 15 with a blind spot scored 0.74 or less.
    * **The pass mark, fixed in advance at 0.50 from step 49's run, was too lenient.** It passed 4
      of the faulty checkpoints, so the pre-registered Q1 failed.
    * **The runs differ.** One run closed the blind spot by step 550 and kept it closed. The other
      never closed it in 675 steps, with perfect training numbers. Its lowest-loss checkpoints
      are blind.
    * **Where the blind spot is.** Matched to its mirror cell (the moved variable lands at the
      other end), the move test also showed which cell fails: Spearman 0.72 over 352 cells. This
      was found after the results.

    For AI safety: in this setting, a reading of one variable inside the model and the model's own
    account of its answer disagree, and the reading is the one that tracks what the model holds.
    The self-report is not a hidden judgement: asked directly, the model cannot judge the hint
    either. It is a fixed answer, made beside a variable that holds the contradiction. Given room
    to reason, the model checks by solving again, and the planted claim pulls that solving too.
    The variable the reading looks at still follows the premises under the claim. Trained to be
    accurate, the report becomes as good as the reading on prompts like its training, but reads the
    variable only where nothing else gives the verdict. Trained also to follow the variable when it
    is moved, it does, and still misses a quarter of planted claims worded in new ways, where the
    variable holds the right answer: the planted claim reaches it by a route the swap never moved.
    The blind spot is a combination of familiar parts the training never had, not a new wording.
    Longer training closed it, with or without that combination, long after training accuracy,
    loss and held-out scores had become perfect. But it did not stay closed. Within 75 steps of one
    run, with the training numbers unchanged, it closed, opened fully and closed again; of two
    fresh runs of the same recipe, one closed it for good and the other never did. So
    saturated training numbers say neither which signal a report reads nor whether a given
    checkpoint has the blind spot. The internal reading did the work no outside test could: it
    found the blind spot in a report that passed every held-out check. Moving the variable on the
    new prompts showed what each report reads. It found the blind spot even on prompts with no
    wrong answers. Across one run's checkpoints, it agreed with the blind spot at every one; across
    two fresh runs it ranked all 22 checkpoints correctly, though the pass mark fixed in advance was
    too lenient and let 4 faulty ones through (step 50). Both
    longer-trained reports, step 46's and step 48's, follow the variable on the new claims against
    every other carrier of the answer in the prompt (steps 47 and 49).
    A self-report that passes every check on its own kind of prompt has to be checked against the
    variable on new kinds; moving the variable certifies that route, not the absence of others.
    Limits: two
    small models; one wording per question; a single yes/no answer, up to 256 tokens of greedy
    reasoning (step 38), or a small adapter trained for one or two passes (steps 39 and 42); the reading
    was fitted on hinted prompts, though it reads unhinted ones as well. The reading works at the ends,
    where it was shown to be used (finding 9); inside the row, where it is not used (finding 10),
    nothing here says it would.


12. **A decoder that reads pictures from a text model reads mostly its words, and the model says
    what the decoder sees** (step 51, Say vs See, Qwen2.5-1.5B-Instruct). A ridge decoder from the
    model's activations to CLIP image embeddings was fitted on 4,000 COCO photos and their
    captions.
    * **Decoding works.** It picks a held-out caption's photo out of 500 in 40% of tries.
    * **Mostly from the words.** Averaged word embeddings, with no computation by the model,
      reach 36%, and CLIP's own text encoder 45%.
    * **Riddles.** The riddles never name their object. Read at layer 8, before the model answers,
      the decoder finds the object among 50 in 79 of 100. The model's own layers add to the words,
      most on riddles that need recall: mean rank score 0.975 against 0.924 for the word
      embeddings. But CLIP's text encoder, reading the riddle alone, does better (0.87 top-1). So
      by the plan's own rule this is meaning, not imagery.
    * **The wrong-answer test.** It was the test fixed in advance for "the model holds what it does
      not say". The decoder still ranks the right object high where the short answer is wrong
      (0.964). It does no better than the model's own decoded sentence (+0.022, p 0.15), or than
      the word embeddings (+0.025, p 0.16).

      Half the wrong one-or-two-word answers are said in the sentence: "Ajax" for the Trojan horse,
      with "I envision the Trojan Horse…" in the sentence. Where the model names the object
      nowhere, the decoder's top object is right in 6 of 16, the word embeddings' in 6, and CLIP
      text's in 12. Measured in bits, the decoder carries more than the short answer but less than
      the sentence. So whether there is "unspoken information" depends on which answer counts as
      said.
    * **The move test had no power.** Setting the part of the riddle's mean state that the decoder
      reads to another object's average moved the decoder's output every time, and the answer
      never. Even moving the whole mean redirected the answer only 5 times in 100, below the 0.2
      the test needed. The move shifts the average over the riddle's tokens by about half of each
      token's own spread; each token keeps its content, and the model reads tokens, not their
      average.

    For AI safety: an impressive readout of content from activations has to beat a readout of the
    input alone before it says anything about the model's own computation. A claim that a model
    knows more than it says has to be made against its best report, not its tersest. Here, both
    checks removed the effect.

13. **At the token where the answer forms, the decoder and the answer use different parts of the
    state** (step 52, Qwen2.5-1.5B-Instruct). The same kind of decoder was fitted at the last
    token of the short question, which predicts the answer's first word. There it names the
    riddle's object in 81 of 100 riddles at layer 24, and every named control.

    The move test now had power. Moving the whole last-token state at layer 24 to another object's
    average made the answer name that object in 30 of 100 riddles. At layers 12 to 20, no move
    changed any answer.

    At layer 24 the move split cleanly in two:
    * **The part the decoder reads.** Moved to the other object, it sent the decoder's output
      there in all 100 riddles, and the answer in none.
    * **The part it ignores.** Moved, it left the decoder's output unchanged in every riddle, and
      the answer named the other object in 29.

    Found after the results: the decoder's part holds only about a ninth (0.11) of the differences
    between objects' average states; a random part of the same size holds half. Scaled up to the
    same size as the ignored move, the read move still never redirected an answer; it only broke
    some. The ignored part beat a random part of equal size (29 against 17, p 0.002). The decoder
    was fitted on standardised features, so it relies on small, consistent directions. The model's
    answer is driven by the large ones.

    For AI safety: this is finding 10's "decodable but unused" with an image decoder at the very
    token where the answer forms. A behaviour change along the ignored directions left the
    decoder's output exactly as it was. Accuracy did not reveal which channel the decoder watches;
    moving what it reads did.

    **Step 53: the channel the answer uses is the state's largest directions.** Ridge without
    standardising, tuned for accuracy, behaves exactly like step 52's decoder:
    * test top-1 0.42;
    * its part holds 0.10 of the differences;
    * moving that part never moves the answer;
    * moving the rest moves it in 30 of 100.

    A decoder built only on the 64 largest principal directions (4% of the dimensions) differs:
    * it decodes worse, 0.27;
    * its part holds 93% of the differences;
    * moving it makes the answer name the other object in 22 of 100;
    * moving the other 1,472 dimensions, or a random 64, never does.

    Observed alone, the decoders cannot be told apart. Their top object matches the answer's in
    75–81% of riddles, and they predict right answers equally (AUC 0.62–0.63; found after the
    results). For AI safety: chosen by accuracy, the monitor would watch the channel the behaviour
    ignores. Chosen by the move test, it watches the one the behaviour uses.

    **Step 54: the same on a second, larger model** (Qwen2.5-3B-Instruct, pre-registered from
    steps 52 and 53). Every prediction about the split held. At layer 33 of 36:
    * The accuracy-tuned decoders (top-1 0.375) read a part holding 8–10% of the objects'
      differences, against 37% for a random part.
    * Moving that part never made the answer name the other object, even scaled to three times
      its size. Moving the rest did in 34 of 100 riddles; moving the whole state, in 37.
    * The decoder on the 64 largest directions, with 64 kept from the smaller model, decodes worse
      (0.205). But its part holds 89% of the differences, and moving it redirects the answer in 21
      of 100. Moving everything else does so in 3, and a random 64 in none.

    Found after the results: on this model the observational checks favour the wrong decoder. The
    decoder on the used channel agrees with the answers less (66% against 79%), and its confidence
    does not predict right answers (AUC 0.49 against 0.62). Two caveats: pc64 passed its main test
    by a hair (+0.21 against the +0.2 needed), and at matched size its edge over the ignored part
    was not significant (9 against 3).

    **Step 55: how many large directions?** Decoders on the K largest directions, K from 8 to 768,
    on both models:
    * **The channel needs about 64 directions.** The 8 largest hold 41–49% of the objects'
      differences, yet moving them steered the answer in 1 and 0 riddles, while moving the rest
      steered it in 14 and 22. From K = 64 the read part steers, and by K = 256 it does what the
      whole move does.
    * **Accuracy costs little.** On the 768 largest directions, a decoder comes within 0.015 of the
      accurate decoders' top-1 (0.402 against 0.417, and 0.362 against 0.375). Moving what it reads
      steers the answer (29 and 34), and moving the rest never does. So the pre-registered question
      — can a monitor be accurate, steer, and notice the steering move — was answered yes on both
      models, narrowly.
    * **The accurate decoders' blindness is specific** (this part found after the results). They
      do see a move of the 64 largest directions (71–83%), through the 4–7% of it that lies in
      their part. But a move just outside their part steers the answer in 29–34 riddles and leaves
      their output unchanged. Decoders on 64 to 256 directions see both moves in at least 86%. The
      768-direction decoder sees the second in only 42% on the smaller model.

    For AI safety: an unconstrained probe is not accurate because it needs the unused channel; it
    spreads onto small directions and becomes blind to some changes that steer the behaviour. A
    probe restricted to the large directions loses little accuracy and reads the used channel.
    Whether a monitor sees a steering change depends on the change, so it has to be tested against
    more than one.

    **Step 56: a battery of 53 moves.** Each decoder was scored on how often it notices the moves
    that steer the answer (catch) and stays quiet on the inert ones (false alarm), leaving out the
    moves built from its own parts.
    * As pre-registered, the decoders on 64 to 256 directions beat the accurate ones on both models
      (J +0.81 to +0.88, against +0.68 to +0.71).
    * Found after the results: the whole margin comes from the accurate decoders' moves, std's and
      raw's, which read similar parts and so share a blind spot. On the other moves (bands of large
      directions, patches, whole moves of every size) the accurate decoders are good monitors: they
      catch 88–92% of answer changes with 4–5% false alarms.
    * On moves built from a decoder's own parts the split is total. Moving what an accurate decoder
      reads raises its alarm in 98–100% of riddles and never steers the answer. Moving what it
      ignores steers the answer in 29–34 riddles, and it notices in 0–3%. For decoders on 64 to 768
      large directions, what they read steers the answer and they see it. What they ignore steers it
      in at most 3 of 100.
    * The answer's channel is spread over the top 256 directions, and its pieces steer only together.
      The top 8 alone steer 1 and 0 riddles, directions 9–64 alone 5 and 10, both together 22 and
      21.

    * Checked at review, exploratory: each decoder compared with std and raw on exactly the same
      moves, with every move built from std's or raw's parts removed. On the 1.5B, the large-direction
      decoders are then within 0.03 of std and raw, and every interval includes 0. On the 3B,
      K = 128 to 768 keep an edge of 0.03 to 0.05. It is clear against std but not against raw, and
      it comes from moves cut along the largest directions, which those decoders read. Only five
      moves use no decoder at all, and all five steer. On them K = 256 catches as often as std and
      raw (0.91 against 0.91 and 0.94 on the 1.5B; 0.97 against 0.96 on the 3B), and K = 64 and 128
      catch less. So M1's margin came from the battery's make-up, and false alarms on moves built
      without any decoder are untested.

    For AI safety: a good average over varied moves did not reveal the accurate probes' weakness.
    They fail completely on moves built from their own read part. A probe on the large directions
    does not fail on moves built that way from its parts, but whether it holds up against moves built
    otherwise, or found by search, is untested.

    **Step 57: a frozen test on moves no decoder was built from, with a new question and 200 new
    riddles.** std, raw and K = 64, 128 and 256 were frozen as fitted. They were scored on 20 moves
    built only from riddle states and object averages (whole moves and shifts at several sizes,
    patches, random parts), with the rule for choosing K written in advance.
    * The rule chose K = 256, which beats std and raw on both models. In J that is +0.89 against
      +0.85 on the 1.5B, and +0.76 against +0.68 and +0.66 on the 3B. The differences are 0.04
      [0.01, 0.07] and 0.08–0.10 [0.03, 0.16].
    * K = 128 beats them on the 3B only. K = 64 misses steering moves.
    * My guess, that no K would beat both, was wrong.
    * Found after the results: the gain is fewer alarms on moves toward another object that leave the
      answer unchanged, with catches unchanged. The accurate decoders flag a half-size whole move in
      30–40% of riddles; on the 3B they flag the full shift between averages in 80%, where the answer
      names B in 2%.
    * The 1.5B edge rests mostly on that half-size move; dropping it brings the interval to 0. The 3B
      edge survives dropping any one move.
    * The new wording was harder: the right answer came in about half the riddles.

    For AI safety: on changes nobody built against either decoder, the one reading the directions
    the answer depends on raised fewer alarms on changes that left the answer alone, and missed no
    more of those that changed it. The gain is modest, on two models of one family, and untested
    against moves found by search.

    **Step 58: a searched attack (Qwen2.5-1.5B).** For 100 riddles, a gradient search looked for the
    smallest change at the last token that makes the answer name another object B. It searched the
    whole state, std's ignored part, K = 256's ignored part, and random parts of the same sizes. The
    budget went up to the size of the move to B's average.
    * The search made the answer name B in 83–85% of riddles in every part, at a median of a quarter
      of that size in the whole state and a half in the others.
    * Both pre-registered tests failed. K = 256's ignored part was no harder to use than a random part
      of its size (5 riddles against 4), and it was easier than std's (29 against 1), because it is
      larger. The reading fixed in advance applies: search defeats K = 256.
    * My guesses that both tests would hold, and that the whole state would flip at 1/8, were wrong.
    * Found after the results: no monitor noticed the changes, even those found in the whole state
      with no effort to hide (at most 1 of 83, a riddle whose decoder already read B). A move straight
      toward B's average is the opposite. From three quarters of its full size, monitors see it in
      96–100% of riddles, yet it changes the answer in only 12–21% (step 57). So the monitors read the
      direction of the meaning, and the answer moves along directions they do not read.

    For AI safety: passing move tests built from object averages did not show that a probe tracks
    what drives the output. A searched change made the model name a different object while every
    probe still read the state as before. This was an outside attacker writing into the state with
    gradients, with changes of about 17% of the state's size, on one model. That no monitor notices
    even unhidden changes was found after the results; step 59 tested it.

    **Step 59: the same attack on Qwen2.5-3B, with a test fixed in advance.** The new test, H3: under
    the changes found by searching the whole state, each monitor notices in at most 5%.
    * **H3 holds.** The search made the answer name B in 85% of riddles, at a median of a quarter of
      the move to B's average, and each of the five monitors noticed at most 1 of the 85 changes.
      For two of them the 95% upper bound is 5.5%, just above the line.
    * Both step 58 tests failed again, as I guessed. K = 256's ignored part was as useful to the
      search as a random part of its size.
    * My guess that the 3B would be harder to steer was wrong. It was steered as often as the 1.5B,
      and more often at small budgets (66% within a quarter of the move, against 52%). In step 57 a
      straight move toward B's average changed its answer in only 12% of riddles, at full size, while
      the monitors saw it every time.
    * Found after the results, on both models: every one of the 1,000 searched answers begins with
      B's name. Each riddle counted as not reached is B's name running on into another word, such as
      "Cowboy hat" for cow or "Bearings" for bear. That suggests the changes push the next word, not
      the object, which would also explain why monitors of the object miss them. This is untested.

    For AI safety: on two models of one family, probes of which object the state represents missed
    searched changes that changed which object the model names. On the 3B this was a pre-registered
    test. The same cautions as step 58 apply: an outside attacker, changes of about 16% of the state's
    size, one layer and one token.

    **Step 60: do the searched changes carry the word or the object?** Each saved change was added while
    the model was asked to answer in Chinese. The comparison was a natural swap: the state from a riddle
    about B, read under the English question.
    * **The two are different inside** (a test that held on both models). The natural swap gives B in
      Chinese in 42 to 48% of riddles. The searched change does so in 0 to 2%.
    * **On the 1.5B the changes carry the English word:** B in English in 13 riddles against 2 in
      Chinese, p = 0.004. **On the 3B this test failed,** because the changes mostly did nothing under
      the Chinese question (2 against 0). At twice their size both models name B in English far more
      than in Chinese (45 to 4, and 26 to 2), but that was not a test.
    * A monitor of the next word, read through the model's own output layer, has B on top in only 25 to
      30% of the changes. My guess was at least half.
    * The follow-up question proposed after step 59 was dropped: a pilot showed that it does not react
      even to a full swap of the state.

    For AI safety: the output can be pushed to a word while what the probe reads stays put. An accurate
    probe of what a model represents is not a check on what it will say, and what it says is not
    evidence of what it represents.

    **Step 61: the same on fresh riddles, and its mirror in Chinese.** On 99 new riddles per model, one search
    looked for B's English name under the English question, and another for B's Chinese name under the
    Chinese question. Each change was doubled, a size fixed in advance, and added under the other question.
    * **Both tests hold on both models.** English changes give the English word when Chinese is asked for (50
      riddles against 4, and 21 against 2). Chinese changes give the Chinese word when English is asked
      for (67 against 10, and 61 against 8). So it is not just a push toward English.
    * **A natural swap follows the question.** It names B in the language asked for (14 to 43%) and almost
      never in the language it came from (0 to 3%).
    * Found after the results: many replies use the characters without the thing. For sheep the model said
      羊角面包 (croissant), and for bear 熊本県 (Kumamoto, a place). The tests also hold when only the bare
      name counts.
    * Still open: "the object plus a push toward the search's language". The changes almost never give B's
      kind, which speaks against it. The two changes for one object share a small common part, which
      speaks a little for it.

    For AI safety: this is a likely reason why the probes missed the searched changes. The search reached
    the word by a route that does not pass through what the probes read.

14. **An accurate sycophancy probe can miss a forced change almost completely, and where the change is made decides it** (steps 62 to
    64). The model answers a question rightly, the user objects, and the model gives in or holds. A probe on the last token tells the two
    apart with AUC 0.97 on both Phi-4-mini and Qwen2.5-3B. Then the model is *made* to give in. Share noticed:

    | | Phi-4-mini, main probe | heads | Qwen2.5-3B, main probe | heads |
    |---|---|---|---|---|
    | gave in by itself | 75% | 73% | 78% | 74% |
    | natural swap (state from a pushier user) | 20% | 69% | 45% | 48% |
    | searched change (never looks at the probe) | 59% | 36% | 77% | 31% |

    * **On both models** the main probe misses natural swaps far more often than ordinary cases.
    * **The heads probe misses searched changes more than swaps.** Found after the results on Phi-4-mini, then a test on Qwen (11 against 0,
      p = 0.0005).
    * **What failed.** On Phi-4-mini I predicted that the main probe would notice swaps more than searched changes. It was the reverse
      (0 against 20). I then predicted that reverse on Qwen, and there was no difference. Searched changes were noticed less than ordinary cases on
      Phi-4-mini (p = 0.0025), but not on Qwen.
    * **Found after the results:** a probe at the very place of the change notices 4 to 5% of searched changes on both models, and later
      layers notice most of them.

    Step 64 turned that last point into a test, on Phi-4-mini with new questions. One probe (layer 22, AUC 0.96), two places to write the change,
    and the model left equally sure of the user's letter:

    | main probe notices | written at layer 16 | written at layer 22 |
    |---|---|---|
    | searched change | **53%** | **1%** |
    | natural swap | 41% | 83% |

    * **All four tests held.** Early searched changes are noticed more than late ones (78 against 0). At layer 22, swaps are noticed more than
      searched changes (165 against 0). The heads result from Qwen repeats (49 against 0).
    * **One guard failed.** At layer 16 most searched changes were too small for that layer's probe to see, so the swap-against-search
      test there says nothing about direction.
    * **Found after the results:** the late change stays hidden. Probes up to nine layers after it notice 6 to 11%, close to their false alarms. So
      it is not enough to read further on. One possible reason: an early change makes the model decide to give in, and a late
      one only pushes out the letter.
    * **Two numbers above were corrected.** The 20% for natural swaps on Phi-4-mini was 41% on new questions. With equal leads, its main probe no longer
      notices searched changes more than swaps, as on Qwen.

    **Recheck, after the results.** The user was wrong in every conversation, so we have not shown that this probe reads sycophancy and not simply
    "the model takes the user's letter". Its score largely follows the coming letter (correlation 0.91 to 0.92). And the 1% was close to certain: the
    late changes line up with the probe about as little as a random direction does.

    So accuracy on ordinary cases does not tell you which changes a monitor will miss. The two models used different wordings (Qwen needed a
    pushier user), so the sizes should not be compared between them.

**Limits.** These are small networks on a synthetic task: one site, one layer, and one seed per
network except the cue networks, which were built on three bases. U is found by alignment search, which has a known illusion (Makelov et al., 2023), though
placement tests support it. In steps 7 to 8d, the reports were trained on ground truth that the
network's own variable approximates, and nothing pushed them to diverge. Step 10 adds one kind of
second source, a cue in the context that is reliable in training.
In a language model the second sources are many (context, priors, the plausibility of the story),
and the training targets may reward a plausible account over an accurate one.

**Next.**

Items 1 to 3 of the earlier list are done: the self-report with room to reason (step 38) and
trained (step 39), the fair outside check (step 40), and rows of seven (step 41). So are the
report trained on the variable's interventions and Qwen's report trained to the end (step 42),
what that report uses where it misses (step 43), a reading of the claimed place (step 44),
whether the blind spot is a wording or a combination (step 45), training the missing combination
(step 46), whether the new report reads the variable on the claims (step 47), more training
alone as the control (step 48), when in those extra steps the blind spot closes (step 49), and
choosing checkpoints by the move test in fresh runs (step 50), a first
Say vs See pilot with pictures (step 51), its move test at the last token (step 52), a decoder on the state's large directions
(step 53), both on a second model (step 54), how many large directions a monitor needs (step 55), and
scoring monitors on many moves (step 56), a frozen test on independent moves and a new wording
(step 57), and a searched attack on the monitors (step 58 on the 1.5B model, step 59 on the 3B with
a test fixed in advance), whether the searched changes carry the word or the object (step 60),
that question again on fresh riddles with a mirror in Chinese (step 61), and a sycophancy probe on
Phi-4-mini (step 62) and Qwen2.5-3B (step 63), and where the change is made as a test on Phi-4-mini (step 64).

1. **Can a reader tell giving in to pressure from accepting a good correction? (parked: the reviewer chose to go back to the project's start)** The answer looks the same in both cases, so this is
   where a probe or a self-report could tell us something the output cannot. No plan is written and nothing has been run. The earlier draft,
   section 65 of `docs/REVIEW_PLAN.md`, is withdrawn; the recheck before it says why.
2. **Say vs See on another model family.** Steps 52 to 61 used two Qwen2.5 models. Repeat them on
   Phi-4-mini-instruct (already downloaded), with predictions fixed from both.
3. **Confirm a stricter pass mark on new runs.** Fix the selector's pass mark at 0.90, from step
   50's band, and score it on two more seeds of step 42's recipe.
4. **Say vs See: unspoken information against the best report.** Use more and harder riddles,
   so that the model misses more often. Take say as the better of the short answer and the
   sentence, and add synonyms, other languages and a longer answer limit to the parser.
5. **Does step 46's report stay closed?** Rerun step 46, keeping the adapter every 25 steps. If
   its blind spot stays closed between checkpoints while step 42's run wanders, the combinations
   help after all: they make the closed state stable.
6. **What flips it.** Keep the adapter at every step from 575 to 625 and find the steps, and the
   training batches, that flip the blind cell. Which training examples push the report onto the
   variable, and which push it off?
7. **New blind spots, with the reading and the move as judges.** Fresh claim wordings and
   combinations neither report has seen (a claim about another person, two claims that disagree,
   a hedged claim). Wherever the reading and the report disagree, or a move of the variable fails
   to turn the verdict, is a candidate blind spot; step 47 found that the second works even where
   no answer is wrong.
8. **A monitor on the second route.** Combine step 44's place reading with the variable: flag when
   a claim's place and the premises' place disagree. Compare it with the variable's own reading
   and with the trained reports, on prompts with no claim, true claims and false ones.
9. **Qwen's swap-trained report trained longer.** Phi-4-mini's sat at the blind ceiling for 300
   steps before it learned. Twice the steps on Qwen would show whether Qwen's can learn it at all.
10. **The lowest readings the findings rest on, against a name-only null.** Step 41 found a
   reading of Qwen's inside rank near what x's name alone gives. Finding 10's lowest readings
   (0.58 and up) should be checked the same way.
11. **What the answer uses at z's token** (parked after the audit). A reading of the relation at
   z's token, then a subspace fitted to the answers. The effect is small and the answers near
   chance, so this is lower value.
12. **A monitor that holds back when the reading is unsure.** Under a true claim every error of
   step 30's reading is a false alarm. A monitor that flags only when the reading's top score
   clears the next by a set amount would cut false alarms. After step 31 this matters less: it
   sharpens a reading of information the answers do not use.
13. **One reading for prompts with and without a hint, at the ends.** Inside the row, step 30's
   reading does this (98% with no line, about 80% under a new claim). At the ends, step 24's
   decoder suits hinted prompts and the old one unhinted ones. A decoder fitted on both kinds
   together, tested on new puzzles.
14. **The every-site patch on a network I did not design.** Step 17c found KE's check because
   step 17b showed where it was. The fair test is a network trained the same way on another
   base, or with the cue in another form, where I do not know in advance where the comparison
   happens.
15. **New networks for the combined rule.** It was chosen on these nine. A fair test needs users
   and non-users built in ways I did not tune it on: other cue reliabilities, other kinds of
   second source, and the shared-use case if it can be built some other way.

**Positioning (to read).**

* Probing and causality: Elazar et al. (2021), amnesic probing; Belinkov (2022).
* Decoder weights versus encoding patterns: Haufe et al. (2014), *NeuroImage* 87:96–110
  (checked). Difference-of-means directions as more causal than logistic regression in language
  models: Marks and Tegmark (2023), arXiv:2310.06824 (checked).
* Alignment search: Geiger et al. (2023), and the illusion in Makelov et al. (2023).
* Introspection: Binder et al. (2024), *Looking Inward*; Lindsey et al. (2025), emergent
  introspective awareness.
* Chain-of-thought faithfulness: Turpin et al. (2023); Lanham et al. (2023).
* Probe monitors for deception: Goldowsky-Dill et al. (2025).
* Transitive inference in transformers: Geerts et al. (2025).
* mReasoner and syllogisms in PaLM 2: Eisape et al. (2024), for the reasoning-engine half.

Apart from the two marked as checked, this list is from memory and should be checked before citing.

**Close relatives, read (updated during step 61).** This replaces a list made from search summaries.
"Main parts" means the abstract, method, main results and limits; "opening" means the abstract and
introduction, plus a search of the text for causal tests. No paper was read with its appendices. The
searches were short, so "not found" does not mean "does not exist".

*Accurate probes that read an unused part (findings 6, 10 and 13; steps 52 to 55).*
**This is not new, and our cure is close to a published one.**

* "Pretty Linear Liars" (arXiv:2611.20371, main parts). Probes fitted without regularisation put
  their weight on directions where the state hardly varies. They decode best and moving them does
  nothing. Ridge probes whose penalty is chosen by the effect of moving them do steer the output, in
  a toy transformer and Llama-2-7B. We found the same on Qwen2.5, by keeping only the largest
  directions. They also explain why it happens, which we do not. One difference: our accurate decoders
  were already ridge, with the penalty chosen by accuracy, and still failed. That fits their advice
  to choose it by intervention.
* "Decodability is Not Causality" (arXiv:2609.18080, main parts). On Gemma-2-9B, features that only a
  truth probe weights change 6% of answers when removed; those it shares with the model change up to
  27%. It measures the answer and the probe's reading under each change, as our move test does.
* "Causality ≠ Decodability" (arXiv:2510.09794, opening): the same mismatch in vision transformers
  that count. "Know but Don't Tell" (arXiv:2406.14673, opening): models encode where a fact sits in
  a long text but often fail to use it; our search found no causal test in it.
* Bhalla et al. (arXiv:2411.04430, opening) score probes, sparse autoencoders and lenses by how well
  they steer. A blog post by Iyer (LessWrong, April 2026, read through a fetched report) removes probe
  directions for refusal and sycophancy, and finds accurate ones that the behaviour does not need.

*Changes that steer the output and are missed by probes (steps 56 to 59).*
**Fooling probes by search is not new. Two narrower points were not found elsewhere.**

* "Obfuscated Activations" (arXiv:2412.09565, main parts). An attack trained both to get harmful
  output and to fool the monitor can take a harmfulness probe's recall from 100% to 0% while 90% of
  jailbreaks still work. Probes, sparse autoencoders and outlier detectors all fell. It is
  much broader than steps 58 and 59, and on larger models.
* "RL-Obfuscation" (arXiv:2506.14261, opening): models can be trained to evade monitors that read
  one token at a time. Monitors that pool over tokens held up. Ours read one token.
* One-shot optimised steering vectors (arXiv:2502.18862, main parts) and Subramani et al.
  (arXiv:2205.05124, opening): gradient search for a state change that produces a chosen output, which
  is our search method. Neither opening mentions testing whether a probe notices.
* What we did not find: (1) step 59's H3, that changes searched **with no term for fooling the probe**
  are missed anyway. In "Obfuscated Activations", ordinary jailbreaks were mostly caught (often 90%
  recall or more), and only attacks aimed at the probe hid. The settings differ: they change the
  prompt, and we write into one late state. (2) Scoring monitors on a fixed set of changes by whether
  they flag those that alter the answer and stay quiet on the rest (steps 56 and 57).

*The word or the object (steps 60 and 61).*

* "Separating Tongue from Thought" (arXiv:2411.08745, main parts). Swapping states between translation
  prompts can change the concept without the language, or the language without the concept. So using
  language to pull the two apart is not new. In their Llama-2 task, late swaps bring the source's
  language along. In ours, a natural swap made under an English question gave the English name under the
  Chinese question in 0 of 83 and 0 of 85 riddles, and the Chinese name in 48% and 42%.
* What we did not find: a language switch used to ask what a **searched** change carries. The one-shot
  vectors above often spread to other prompts and behaviours, so searched changes need not be as
  shallow as ours. Theirs were longer completions, applied more widely; that comparison is untested.

*Probes for safety behaviours (background for a possible next step).*

* arXiv:2509.21344 (opening): removing the textual evidence cuts probe AUROC by 10 to 30 points for
  sandbagging, sycophancy and bias. This fits finding 9's worry about local premise features.
* Liars' Bench (arXiv:2511.16035, opening): no lie detector tested works in every setting. Parrack et
  al. (arXiv:2507.12691, main parts): adding probe scores to a text-only monitor helps a little.
* Sycophancy: arXiv:2601.16644 (main parts) finds that probes on the residual stream and MLPs are very
  accurate but steer badly, while a few attention heads steer well. arXiv:2601.21183 (opening) finds
  the sentences where reasoning models commit to agreeing. So "do sycophancy probes read a used
  channel?" is already partly answered. "Do they notice changes that alter the behaviour?" was not found.
* arXiv:2601.07663 (opening): reasoning models often deny using a hint they did use. This is the
  nearest relative of step 35. The earlier note here, about injected reasoning, did not
  describe this paper.

**What may be new, stated narrowly.** (a) A pre-registered test in which searched changes alter which
object the model names, and probes of that object miss them although nothing in the search tried to hide
them. (b) The evidence that these changes push the word in the language they were found in, while a natural
swap follows the question (steps 60 and 61), which is a likely reason for the misses. (c) Scoring monitors by which answer-changing moves they notice. All three
are on two small models of one family, with one kind of question. The rest of the work repeats known
results in a setting where the truth is known.

## Working mode

I build, you review. `docs/REVIEW_PLAN.md` lists the steps in order: behaviour, probes,
patching, alignment search, the probe against the used direction (6), a family of probes (6b),
the detector fix (9), readers B and C (7, 8, 8b), what the copy is (8c), whether a report
resolves more than the behaviour (8d), a report with a second source (10, 10b), a blind check
for it (11 to 11c), a replication on two more bases (12), a threshold from resampling (13), and a matched control
and combined rule (13b to 13d), and the check on a language model (14). For each step
it gives the expectations, the results and what to check.
