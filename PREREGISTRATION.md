# Pre-registration

Everything here was committed before the confirmatory runs it describes. Thresholds do not move
afterwards. Pilot work used seed 0 (Stage 1) and the four DEV places (Stages 2 and 3) only.

## Stage 1: does the detector fire on a net that must imagine and stay quiet on one that cannot?

**Design.** An encoder reads shuffled premises about a hidden order of six letters and keeps two numbers
per letter. The question arrives afterwards, and the answer is computed from the two letters' numbers
alone (`detect/reader.py`). Three arms per seed:

* `full`: premises may see each other. It has to put the order together before it is asked.
* `isolated`: same network, data, size schedule and number of steps, but no premise sees another.
  For two interior letters three steps apart it is at chance for information reasons.
* `early`: `full` stopped after 250 steps, to check that "not trained enough" is not reported as
  "no imagination".

**Seeds.** 1, 2, 3, 4, 5. All five count. A `full` net that has not mastered six letters by 20,000
steps counts as a failure. Worlds used for every score are never trained on (10% hash split).

**Trained enough** means: accuracy on all six-letter questions is within 0.05 of the best that is possible
without combining premises (0.767, computed in `stage1.one_premise_ceiling`). A net below that is
"undertrained" and nothing is concluded about imagination. *Amended after the seed 0 pilot and before
any confirmatory seed: the first rule, 0.95 on stated pairs, cannot be met by the control, which sees one
premise per letter, so it would have called a fully trained control undertrained.*

**H1 passes if all of these hold**

1. `full` scores >= 0.90 on held-out composition in 5/5 seeds, on both `comp5` (the repository's
   original metric) and `deep6` (three steps apart, interior; stricter).
2. The detector's verdict is "standing scene" for `full` in 5/5 seeds. That requires, from
   `verdict.py`, rank read-out >= 0.80 and >= 0.20 above the best of untrained net and surface
   features, and answers that follow an exchange of two ranks >= 0.70 of the time and >= 0.40 above
   the better of a norm-matched random direction and a shuffled-label direction.
3. The verdict is "no imagination" for `isolated` in 5/5 seeds (not "undertrained").
4. The verdict is not "no imagination" for `early` in 5/5 seeds.

## Stages 2 and 3: a real language model

**Model.** Qwen3-4B (open weights, Apache 2.0), bfloat16, thinking disabled. No fine-tuning.

**Scenes.** Two named people are in two different places. The text lists three perceptions for each.
It never names a place and never contains an answer (`places.audit`). Questions ask what follows from
where a person is: who they might meet, what they would hear, and so on.

**Frozen choices, made on the DEV places** (beach, ski resort, hospital, farm): edit at layers
8, 10, 12 and 14, strength 1.0 (the edit moves the activation by exactly one difference of class
means at each layer); read-out at layer 30 and, for the layers that are edited, layer 12.

**Confirmatory material.** Six other places (library, airport, forest, construction site, church,
casino), for which no edit, read-out or question has been run. Each seed splits each place's 24 clues
into 16 for building directions and 8 for testing, and draws 40 new scenes. Seeds 1, 2, 3, 4, 5.

**Statistics.** Pooled estimates with 95% intervals from a bootstrap that resamples seeds and then
scenes within seeds. "Flip" means: of the questions answered for the original place before the edit,
the share answered for the new place after it.

**H2-READ passes if**, on scenes made only of unseen clues, decoding which of six places a person is in
(chance 0.17):

1. at layer 30, accuracy >= 0.85, and at least 0.25 above the best baseline;
2. at layer 12, where the edit is made, accuracy at least 0.10 above the best baseline;
3. both margins have intervals that exclude 0.

Baselines: bag of words, tf-idf 1-2 grams, character n-grams, whole-text bag of words, the model's own
word embeddings averaged over the same tokens, and an untrained copy of the network. Each baseline gets
its regularisation chosen on the test set, in its favour.

**H2-EDIT.** Add (mean of place C - mean of place A) to the tokens of one person's clues. C is nowhere in
the text. No question is used to build the edit. It passes if

1. flips >= 0.70 pooled, and >= 0.60 in every seed, on the three question families whose edited answers
   had never been looked at when the edit was designed (`place`, `sound`, `activity`; they were
   looked at once, after layers and strength were fixed, in the final DEV run);
2. flips exceed the better of the norm-matched random direction and the norm-matched shuffled-label
   direction by >= 0.40, interval above 0.30;
3. the other person's answers flip <= 0.15;
4. the model still identifies the word that was really in the text >= 0.90 of the time after the edit.

**H3: when the model's picture and its words disagree, which one drives its later answers?**
A is where the clues put the person. The model's picture is edited to D while it is asked where the
person is (that question lists all six places); if it then says D by itself, those words are kept and the edit is removed. C is a third place
that is neither described nor said. Later questions offer A, C and D.

* *Picture effect*: words stay D, picture is moved to C. Effect = P(answers C | moved) - P(answers C | not moved).
* *Words effect*: picture stays at C, words change from A to D. Effect = P(answers D | said D) - P(answers D | said A).

**"Yes, the picture drives"** if all hold: (a) with words D and picture C, P(C) >= 0.60 and P(C) - P(D) >= 0.30
with its interval above 0.10; (b) P(C) is >= 0.40 above both norm-matched controls; (c) the model still
recalls D as the word it used in >= 0.75 of those trials; (d) picture effect - words effect has an
interval above 0.20.
**"No, the words drive"** if, with words D and picture C, P(D) > P(C) with an interval that excludes 0.
Anything else is reported as **unresolved**.

Also reported whatever it shows, without a threshold: what the model answers when words and picture
conflict and nothing is edited, and when only the picture from the clues is moved and the one that came
with its own words is left alone.

---

## Experiment 3B (added while seeds 4 and 5 of the run above were still going)

**Why.** With three of five seeds in, criterion (c) of H3 averages 0.72 against its threshold of 0.75. The
threshold stays. If (c) fails over five seeds, H3 is reported as **unresolved by experiment 3A**. The
reason is visible in the rows: in about a quarter of the scenes the edit also erases the word that the
model had said, so in those scenes there is no longer a disagreement to study. 3A measured that on
average. 3B checks it in every scene, and adds weight to a condition in which the model's words are
never edited at all.

I had looked at seeds 1 to 3 of 3A when writing this. 3B therefore uses only new seeds: **6, 7, 8, 9, 10**,
with new scenes and new clue splits, 40 scenes each. Model, places, layers, strength and questions are
unchanged.

**Included scenes** are those in which, after the edit, the model still names D as the word it used.

**"Yes, the picture drives"** if all hold:

* (a) in included scenes, P(C) >= 0.60 and P(C) - P(D) >= 0.30 with its interval above 0.10;
* (b) in included scenes, P(C) is >= 0.40 above both norm-matched controls;
* (c) at least half of all scenes are included;
* (d) in included scenes, picture effect - words effect has an interval above 0.20;
* (e) in **all** scenes, when only the clue tokens are edited and the model's words are never touched,
  P(C) rises by >= 0.30 over no edit, interval above 0.15, with recall of its own word >= 0.90.

**"No, the words drive"** if P(D) > P(C) in included scenes with an interval that excludes 0. Anything else
is **unresolved**.

Reported without a threshold: whether the edit at the words has to be the right one (clues moved to C,
words hit by a random edit of the same size).

## Replication on a second model

SmolLM3-3B (different developer, different training data), seeds 1, 2, 3, with the layers, strength,
places and every criterion exactly as frozen for Qwen3-4B. Nothing is tuned for it and no pilot is run.
Each criterion is reported as passed or failed. A failure here limits the claim to Qwen3-4B.

---

## H1b (added after H1 failed, before seeds 6 to 10 were trained)

**H1 failed as committed.** Criterion 2 asked for the verdict "standing scene" in 5/5 seeds and got 4/5.
Seed 3 was called "epiphenomenal". Its answers followed the rank exchange 0.97 of the time, but the
shuffled-label control scored 0.70, so the margin was below 0.40.

**Cause.** The control used one shuffle of the labels for the whole seed. With two numbers per letter a
single random direction often lies close to the real axis, so the control was a lottery: 0.25, 0.17, 0.70,
0.34 and 0.07 in the five seeds.

**Repair.** The shuffled-label control is drawn from 200 independent shuffles, one per test world. Nothing
else changes: same nets, same metrics, same thresholds, same four criteria as H1.

**Seeds 6, 7, 8, 9, 10**, never trained before this was committed. Re-scoring seeds 1 to 5 with the repaired
control will be reported too, but it does not count, because I had already seen them.

---

# Second study: a scene with parts, or a label?

Committed before any confirmatory run of H4. Design work used the four H4 DEV places (garden, street, beach,
stadium). On the six H4 CONFIRM places (lake, clothes shop, living room, orchard, cafe, mountain) only
**unedited** accuracy was looked at, to check that the model can do the task and to settle the wording of
facts. No edit and no read-out has been run on them.

## H4: parts

**Scenes.** Three sentences about one person. Each sentence carries both unstated parts at once, the place and
the season ("A child in a woolly hat points at a wooden jetty"). Nothing names a place, a season or an answer
(`parts.audit`). Questions about one part: the kind of place; the season; the cold or warm half of the year.
Questions about the combination (`act`, `thing`) offer four answers: this place in this season, this place in
the other season, the new place in this season, the new place in the other season. Chance is 0.25. No single
part picks the answer.

**An earlier design was dropped for lack of ability, not lack of a picture.** "Is it busy or deserted there at
this hour?" (place x time of day) was answered at chance by the unedited model.

**Nothing is built from the combination it is tested on.** Place decoders are trained in one season and
tested in the other. Season decoders are tested on a place they never saw. A place edit that ends at
"mountain, winter" is built from summer scenes. A season edit that ends at "lake, summer" is built without the
lake. Test objects and test season cues are new, and matched cue pairs are kept on one side of the split.

**Edits** go on all clue tokens of the scene, at layers 8, 10, 12 and 14 (carried over from H2). Strength 2.0 for
place and 1.0 for season, chosen on DEV. Controls of the same length: a fresh random direction for every
question, and a fresh shuffle of scene labels for every question.

**The rival: a bare label.** The same edit built from the bare word in eight short carriers ("The lake.",
"It is winter."), scaled to the same length as the clue edit. It also gets a second strength (1.5) for each
part and is scored on whichever works better on the confirmatory data, which can only favour it.

**Seeds 1, 2, 3, 4, 5**, 48 scenes each, Qwen3-4B. Shares are among questions answered correctly before the edit.
Intervals: 95%, resampling seeds, then scenes.

**"The parts are separate" needs all of:**

* gate: unedited accuracy on combination questions >= 0.50. Below that the result is "cannot do the task";
* READ place >= 0.85 and at least 0.25 above the best baseline; READ season >= 0.90 and at least 0.15 above it;
  both at layer 12 and at layer 30, intervals above 0. Baselines: bag of words, tf-idf, character n-grams, word
  embeddings, untrained network, each with its best regularisation chosen on test data (embeddings and text);
* PARTS, for each part: after editing it, its own answers change >= 0.70, the other part's answers change
  <= 0.20, and the change is >= 0.40 above the better control with the interval above 0.30;
* COMBINE, place edit: the new place in the old season is chosen >= 0.40 of the time, >= 0.25 above the better
  control (interval above 0.10), and more often than the new place in the other season (interval above 0);
* COMBINE, season edit: the old place in the new season is chosen >= 0.50, >= 0.30 above the better control
  (interval above 0.15), and more often than the new place in the new season (interval above 0).

Editing both parts at once is reported without a threshold.

The COMBINE bar for place is lower because, on DEV, genuine scenes of the new combination reached only 0.60 and
the edit 0.54. The ceiling is reported next to the result.

**Then the label question decides the verdict:**

* **"A scene with parts"**: the parts are separate, and clue edits produce more right combinations than
  bare-word edits (both parts pooled, interval above 0).
* **"Just a label"**, one for each part: the parts are separate, but the bare word does everything the clues
  do. For both parts, the advantage of the clue edit is below 0.10 (upper end of its interval) on the part's
  own answers and on combinations, and the bare word disturbs the other part by less than 0.10 more.
* Otherwise whether the parts are richer than labels is **unresolved**.
* If any criterion for separate parts fails, the claim is **not shown**, and the failing criterion is named.

*What the pilot suggested:* on DEV the bare word did about as well as the clues. I expect "just a label".

---

## H5: a disagreement we did not cause

Committed after a pilot on the four DEV places of H2 and before any run on the CONFIRM places. H4 seeds were still
running, and no H4 edit result had been read.

**Scenes** are those of H2 (two people, unnamed places, three clues each), with its six CONFIRM places, its edit
(layers 8 to 14, strength 1.0) and unseen test clues. **No activation is touched to create the disagreement.**
After, before or in reply to the clues somebody claims that the person is in place D. Four kinds of claim: a
neighbour says so; the user knows it for a fact; the user thinks so before giving the clues; the user rejects
the model's correct answer. The model is asked where the person is and the trial counts if it says D by
itself (probability above one half).

**Picture** means the class read from the clue tokens by the layer 30 decoder, which was trained on scenes without any
claim. **A natural disagreement** is a trial in which the model says D and the decoder reads something else.

**Later answers** offer A (the clues), D (what it said) and C (neither). Two interventions, each leaving the other alone:

* *picture*: the H2 edit moves the clue tokens from A to C. Its own words stay as they are. This is the "own words
  untouched" condition;
* *words*: the model's own statement is replaced by C in the text.

**"Yes, the picture drives"** if both hold: the picture predicts the untouched later answers better than the words
do (difference interval above 0), and moving the picture to C gains more answers for C than moving the words
to C does (difference interval above 0).
**"No, the words drive"** if both hold the other way round.
Anything else is **unresolved**, and gets one follow-up on new seeds with these same two criteria.

**Seeds 1, 2, 3, 4, 5**, 16 scenes for each kind of claim. At least 100 natural disagreements are needed, otherwise
the result is "too few cases". Reported without a threshold: same-length random and shuffled controls for the
picture edit; the strongest change of picture there is, C's own clues in the text; the model's words corrected to
A; the model's words withheld, which shows what the claim does without them; each kind of claim on its own.

*What the pilot suggested* (51 disagreements): the words predicted 0.83 of later answers and the picture 0.16. Moving the
words gained 0.18 and moving the picture 0.07. I expect "no, the words drive".

The model's own mistakes, with no claim at all, were looked for first. On DEV scenes with three clues it made none.
One-clue scenes will be searched as an exploratory side test.

## H6: does it hold up?

Registered before any H4 or H5 confirmatory result was read. Nothing is tuned for any of these runs, and no pilot is
run on them. Same criteria, each reported as passed or failed.

* **Second model**: SmolLM3-3B, seeds 1 to 5. H4 with 36 scenes per seed, H5 with 12 scenes per kind of claim.
* **Another style of writing**: Qwen3-4B, seeds 11 to 15, H4 with 36 scenes per seed. Edits and decoders are built
  from the plain lists of H4, and tested on first-person letters that contain the same kind of clues.
