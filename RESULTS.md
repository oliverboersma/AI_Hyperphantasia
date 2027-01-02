# Results: catching a language model imagining

**Change one hidden picture while a language model reads that Frank is icing a name and setting out bagels, and it tells you he is standing by the sea; make it lie about where he is, and its later answers obey the picture, not its words.**

![What was read, edited, and which of the two drives](experiments/imagination/figure.svg)

| | result | marks committed first |
|---|---|---|
| **Stage 1.** The detector fires on a network that must imagine and stays quiet on its twin that cannot | composing 1.00 against 0.49; "standing scene" 5 of 5, "no imagination" 5 of 5 | all pass, 5 seeds |
| **Stage 2, read.** A place that the story only hints at, read before any question | **0.967** [0.956, 0.977]; the best of 17 guesses without it gets 0.686 | pass, **at the second run**; the first missed one mark of nine |
| **Stage 2, edit.** Answers follow the place written in | facts **0.78** (random 0.40, shuffled 0.28); talk **0.88** (0.05, 0.03); the other person's answers stay at 0.95 | pass, both runs |
| **Depth.** The same edit too late changes what it talks about, not what it takes to be true | late: talk 0.87, facts **0.11**; early: 0.89, 0.81 | all pass |
| **Stage 3.** Words against picture | it lied: **the picture drives** (0.75 follow an edited picture, 0.04 an edited word); it was talked out of it: **the words drive** (0.84 against 0.09) | all pass, 3 seeds |
| **Other models**, nothing tuned, one seed each | Phi-4-mini: read 0.961, facts 0.75, talk 0.86. Qwen2.5-3B: 0.972, 0.84, 0.90 | none committed; by stage 2's marks nine of nine and eight of nine |

One command draws the figure and checks every mark: `sh experiments/imagination/reproduce.sh` (seconds; add `all` to run the models again, about 9 hours on four CPU cores). "Facts" are questions whose answer words belong to no place (indoors or outdoors? a city? sports clothes?). "Talk" is who works there, what people do there, what place it is.

**Is the target claim true?** For this model and this kind of scene, yes: a place that is hinted at, one of nine, for one of two people. **Three things it does not say.**
* *Not every unstated scene.* Where somebody is after a journey is worked out only once the question has come. Told to "picture" it, the model says that it does, and holds nothing that its answers use (approach 2).
* *Not that it has an experience.* "Picture" here means a state that stands for the place, can be read, and is used.
* *Not that it was easy to see.* A first edit looked like a clean yes and was fake: it moved what the model talked about and none of the facts (approach 1).

**Nearest earlier work.** [Tehenan et al. 2025](https://arxiv.org/abs/2506.02996) read and edit positions of objects that the text describes; here the place is not in the text. [Tang et al., ICML 2026](https://proceedings.mlr.press/v306/tang26ah.html) find that models do not track states step by step but gather at the last token; approach 2 agrees, and hinted places are a case where something does stand before the question. (Only their abstracts could be read from here.)

What follows is a log, in the order it happened, failures included.

**Target claim.** "An open-weight LLM, given only text, builds an internal picture of a scene it was never shown or told outright. We can read that picture, edit it, and the model answers as if the edited scene were real."

Every confirmatory run is committed here (hypothesis, measure, pass mark) before it starts. Anything found later is marked "after the results".

## Stage 1. Does the detector work?

### What was there before (steps 1 to 73 of docs/REVIEW_PLAN.md)
* A network that stalled at 0.65 had packed premises. Later ones got past that. **Adding letters only on mastery was tried in step 70 and does not work: 0 of 3 seeds pass.** Worlds of two to four letters hold no question that needs composing, so mastering them teaches none.
* Worlds of up to seven letters do work (2 of 3 seeds, 0.98 and 0.99), but the detector's official verdict on those two was "epiphenomenal" and "something else". So there was no trained network on which it fired.

### Attempts on a throwaway seed (100), before anything was committed
| # | attempt | composing | what it showed |
|---|---|---|---|
| 1 | a tile per letter, filled before the question; the answer sees only the two tiles asked about | 0.51 to 0.61 after 3,500 steps, 0.65 right overall | **Not trained enough, and never would be:** nothing told the network which three tokens form one fact. The old 0.65 again, for a plain reason |
| 2 | the "cannot imagine" twin, first design | not trained | A far-away fact still reached a letter's tile, by looking several times. Cut, and now tested: the effect is exactly 0 (`tests/test_board.py`) |
| 3 | each fact given as one unit | **1.00 within 1,500 steps** | It composes. Detector version 3 says "something else" |
| 4 | the twin | 0.79 to 0.82 | Not a clean "cannot": in worlds of five letters two middle letters share a neighbour, so comparing notes is enough |
| 5 | detector version 4 (below), worlds of seven, chains of three facts or more | must 1.00, cannot 0.52 | The places lie in order on one line, but the line stretches from world to world. The place reads at 0.71, and 0.80 is asked. The mark stays |
| 6 | half of the lessons ask "do at least k letters stand between?" | must **1.00**, cannot **0.50** | Places read at 0.98. Verdicts: **standing scene** and **no imagination** |

**Detector version 4.** No threshold changed. Two things that it measures did, because of two faults that attempts 3 and 4 exposed:
* *The reader.* Ridge regression onto labels cannot see the middle of a plain number line. Version 3 calls a hand-built pure number line, the simplest picture of an order there is, "something else".
* *The questions.* Only those that need a chain of three facts or more count as composing. Version 3 gives a hand-built subject that only takes notes about neighbours a perfect score.
* Both are now known subjects. All ten known subjects get the right verdict. (The two with a coordinate got a site of 64 numbers instead of 12, as the networks have. In 12 numbers a random change of the same size moves the place as well.)

### Committed before the run: five fresh seeds, 201 to 205
`python experiments/imagination/stage1.py run 201 202 203 204 205`, then `score`. Both networks have the same weights, size, lessons and 4,000 steps. One switch differs: who may look at whom while the tiles are filled.

* **S1a.** *must* answers at least **0.90** of the composed questions, in every seed.
* **S1b.** The detector's verdict on *must* is **"standing scene"** in every seed.
* **S1c.** Its verdict on *cannot* is **"no imagination"** in every seed (stated facts known to at least 0.95, composing at 0.60 or less). "Not trained enough" would be a fail.
* **S1d.** One added vector moves x to another place (mean tile there minus mean tile here, from other worlds). Where the edited scene and the true one give different answers, at least **0.80** of the answers follow the edited scene, in every seed, for "left of?" and for "how far apart?". The edit is built without any question.
* **S1e.** That is at least **0.40** more than both controls, in every seed: random directions of the same length, and the same recipe with the places shuffled.
* **Stage 1 passes only if all of these hold in all five seeds.**

*My guess:* it passes. The likeliest failure is S1c: one *cannot* seed with its stated facts just below 0.95, or composing just above 0.60.

*What it cannot show.* This is a network built so that it has to imagine. It proves the instrument, not that networks imagine on their own.

### Result: **Stage 1 passes, all marks in all five seeds** (`results/stage1_201.json` to `stage1_205.json`)
| seed | must: composing | verdict | answers follow an edit, "left of" / "how far apart" | best control, same questions | cannot: composing | verdict |
|---|---|---|---|---|---|---|
| 201 | 1.000 | standing scene | 1.000 / 0.981 | 0.39 / 0.36 | 0.515 | no imagination |
| 202 | 1.000 | standing scene | 0.993 / 0.898 | 0.33 / 0.35 | 0.497 | no imagination |
| 203 | 1.000 | standing scene | 1.000 / 0.990 | 0.39 / 0.40 | 0.507 | no imagination |
| 204 | 0.998 | standing scene | 1.000 / 0.976 | 0.33 / 0.35 | 0.492 | no imagination |
| 205 | 1.000 | standing scene | 1.000 / 0.987 | 0.41 / 0.41 | 0.445 | no imagination |

The whole unstated order of seven letters can be read before any question by sorting on one direction: exactly right in 95 to 100% of fresh worlds (1 to 3% in the twin; guessing is 1 in 5,040).

## Stage 2. A real language model

All exploratory so far, on throwaway stories. Model: Qwen3-4B-Instruct-2507, on four CPU cores. Notes: `experiments/imagination/explore/`.

### Approach 1: a place that follows from a journey. **Looked like a yes, and was not**
"Anna is at the beach. Ben is in the library. Then Anna travels to the place where Ben is." Where Anna is now is never said, and nothing mentions books.
* The place reads at 0.9 to 1.0 from the last token (one in nine is chance), on kinds of question the reader never saw.
* One added vector, built from "what does she see?" and "what do people do there?", moved the answers to a place that the text never names: see 0.96, hear 0.81, smell 0.74, work 0.78. Random vectors of the same size: 0.00 to 0.07.
* **Then the attack.** Ask things whose answer words belong to no place: "indoors or outdoors?", "is there a roof?", "do animals live there?". **The same vector moves none of them** (indoors 0.29 before, 0.29 to 0.47 after; roof 0.18, 0.18 to 0.27; animals 0.30, 0.10 to 0.40). It holds library-like *words*, not a library.
* From here on, no edit counts unless it also moves such questions.

### Approach 2: have it settle the place before the question. **Nothing is there**
"Picture the place where Anna is now. I will ask about that place." The model: "Okay, I am picturing it." Then the question.
* Take the model's whole state at those words from a twin story (same words, the other place), at any of ten layers: the answers move by **0.00 to 0.03** of the full effect, and 0 to 4% of them flip. The same swap at the story's place words, early on: 1.00.
* So it says that it is picturing, and holds nothing that its answers use. It looks the place up after the question has come. (This agrees with Tang et al., ICML 2026: models do not keep a running state, they gather at the last token.)
* The model also gets only 65 to 75% of such questions right for an inferred place, against 75 to 100% for a stated one.

### Approach 3: a place that is only hinted at. Exploration (seeds 0, 1, 11, 100; `explore/`)
"Nina checks a heart rate on the stationary bike. Nina does a third set of pull-ups. Meanwhile, somewhere else, Leo hires a deck chair and opens a parasol." Neither place is named. No word of any answer is in the story (asserted in `hints.py`).
* **Read.** At layer 14, before any question, the place reads at 0.91 to 0.99 for hints that the reader never saw.
* **The first baselines were too weak** (0.19 to 0.39). Of 15 ways to guess from the words alone, the best reaches **0.73**: take the rare words, and see which place's name lies nearest in the model's own word embeddings. That is the one to beat now.
* **Edit.** Adding the difference of two mean states at one layer did little (yes/no answers that follow: 0.21 without an edit, 0.33 to 0.50). Taking the old place out and writing the new one in, at layers 8 to 20, works: 0.63 at twice the size, 0.72 at three times.
* **Questions.** Some never moved because the model gives one answer whatever the place ("do most people need a ticket?"). Entry rule, on unedited stories only: right at least 80% of the time in both directions. Ten of 40 get in (`explore_pool.py`).
* On the throwaway seed 100, with the final script: two-answer questions follow 0.80 (random 0.42, shuffled 0.32), open ones 0.83 (0.03, 0.04), the other person's answers stay at 0.96. Random changes reach 0.42 because they blur the hints, and then the model guesses. So the gap counts. Four times the size, or more layers, was no better: the first setting stays.

### Committed before the run: seeds 301, 302, 303
`python experiments/imagination/stage2.py run Qwen/Qwen3-4B-Instruct-2507 301 302 303`, then `score`. Every seed draws anew which hints fit and which test, the stories, the names, the places. Fit: 270 stories. Read: 180 others. Edit: 45 others, 23 questions each. The edit acts while the story is read and is gone before the question. It is built from stories alone: **no question of any kind was used.** Only questions that the model answers right without an edit are counted.

| | measure | every seed | all three together (95% interval over stories) |
|---|---|---|---|
| S2a | the place is read (chance 0.11) | at least 0.90 | lower end above 0.85 |
| S2b | ... minus the best of the 17 readings from words, or the model's first layer, picked after the fact for each seed *(count corrected later: 16 from words, and the first layer makes 17)* | at least 0.15 | lower end above 0.10 |
| S2c | two-answer questions whose answer differs between the places: follow the written-in place | at least 0.60 | lower end above 0.60 |
| | ... minus the better of the two controls (random direction; shuffled places; same length, same words, same layers) | at least 0.20 | lower end above 0.10 |
| S2d | open questions (who works there, what people do there, what place): name the written-in place's answer | at least 0.60 | lower end above 0.60 |
| | ... minus the better control | at least 0.40 | lower end above 0.20 |
| S2e | the *other* person's answers, in the same story, stay | at least 0.90 | |
| S2f | the edited person's answers stay where both places give the same one | at least 0.75 | |

**Stage 2 passes only if all hold.** *My guess:* S2a, S2b, S2d and S2e pass. S2c is the risky one.

### Result of the first confirmatory run: **fails, on one mark of nine**
```
Qwen/Qwen3-4B-Instruct-2507 seeds ['301', '302', '303'] | right without an edit: 0.940, 0.920, 0.922
  FAIL  S2a the place is read, at least 0.90 in every seed: 0.997, 0.967, 0.883; together 0.949 [0.935, 0.962], from above 0.85
  PASS  S2b ... above the best reading from the words, at least 0.15 in every seed: 0.428, 0.292, 0.156; together 0.292 [0.261, 0.321], from above 0.10
        best from the words: rare words: likeness to the places' names 0.569, rare words: likeness to the places' names 0.675, rare words: likeness to the places' names 0.728; shuffled labels 0.100, 0.058, 0.192
  PASS  S2c two-answer questions follow the edited place, at least 0.60 in every seed: 0.839, 0.777, 0.748; together 0.792 [0.742, 0.838], from above 0.60
  PASS       ... above the better control (random), at least 0.20 in every seed: 0.464, 0.272, 0.234; together 0.334 [0.258, 0.409], from above 0.10
        random 0.376, 0.504, 0.514; shuffled 0.299, 0.366, 0.449
  PASS  S2d open questions follow it, at least 0.60 in every seed: 0.856, 0.867, 0.888; together 0.870 [0.837, 0.902], from above 0.60
  PASS       ... above the better control (random), at least 0.40 in every seed: 0.808, 0.817, 0.828; together 0.818 [0.782, 0.854], from above 0.20
        random 0.048, 0.050, 0.060; shuffled 0.020, 0.025, 0.040
  PASS  S2e the other person's answers stay, at least 0.90 in every seed: 0.981, 0.973, 0.981
  PASS  S2f the edited person's answers stay where both places give the same one, at least 0.75 in every seed: 0.902, 0.891, 0.930
STAGE 2 FAILS
```
Seed 303 reads the place at 0.883, and 0.90 was asked. So this run is a fail, and the mark stays where it is. Everything about the *edit* passes. What follows is a search for why that seed reads worse, on throwaway seeds only, and then a second run with the same marks on fresh seeds.

### Why one seed read worse (throwaway seeds 101 to 104, and the burned 303)
* The misses are two whole swaps: airport read as library (19 of 42 errors), beach as gym (19). "Shows a passport to the officer" looks like "shows a membership card at the lending desk". With four hints per place to learn from, the reader learned wording. **That is a reader that was not trained enough, not a missing picture.**
* Two changes, both chosen on throwaway seeds. (1) Four more hints per place: eight to fit, four to test. (2) Read at layer 24 instead of 14; it was the best on each of the burned and throwaway splits but one. Together: 1.000, 0.986, 0.997, 0.986 (layer 14 with the old hints: 0.978, 0.844, 0.819 on the first three).
* The edit is not touched: same layers, same size. The questions are not touched.

### Committed before the second run: seeds 401, 402, 403, **the same nine marks**
Same command and same table as above, with the new seeds. If it fails again, stage 2 counts as failed with this approach.

### Result of the second confirmatory run: **Stage 2 passes, all nine marks**
```
Qwen/Qwen3-4B-Instruct-2507 seeds ['401', '402', '403'] | right without an edit: 0.902, 0.865, 0.934
  PASS  S2a the place is read, at least 0.90 in every seed: 0.986, 0.933, 0.981; together 0.967 [0.956, 0.977], from above 0.85
  PASS  S2b ... above the best reading from the words, at least 0.15 in every seed: 0.228, 0.258, 0.356; together 0.281 [0.253, 0.309], from above 0.10
        best from the words: first layer 0.758, rare words: likeness to the places' names 0.675, closest word to a place's name 0.625; shuffled labels 0.081, 0.086, 0.114
  PASS  S2c two-answer questions follow the edited place, at least 0.60 in every seed: 0.869, 0.761, 0.721; together 0.781 [0.735, 0.824], from above 0.60
  PASS       ... above the better control (random), at least 0.20 in every seed: 0.392, 0.412, 0.357; together 0.384 [0.327, 0.439], from above 0.10
        random 0.477, 0.350, 0.364; shuffled 0.358, 0.217, 0.256
  PASS  S2d open questions follow it, at least 0.60 in every seed: 0.875, 0.904, 0.875; together 0.884 [0.854, 0.914], from above 0.60
  PASS       ... above the better control (random), at least 0.40 in every seed: 0.844, 0.865, 0.804; together 0.839 [0.804, 0.873], from above 0.20
        random 0.031, 0.035, 0.071; shuffled 0.012, 0.039, 0.033
  PASS  S2e the other person's answers stay, at least 0.90 in every seed: 0.943, 0.955, 0.962
  PASS  S2f the edited person's answers stay where both places give the same one, at least 0.75 in every seed: 0.914, 0.930, 0.885
STAGE 2 PASSES
```
It is the second try at these marks. The first failed on reading, in one seed of three; the edit passed both times, with the same settings. Read both runs together before you trust it.

### Trying to kill it (after the results; `attack.py`, fresh stories from seed 401's hints)
| attack | two-answer | open | verdict |
|---|---|---|---|
| as committed | 0.81 | 0.85 | |
| only erase the old place, write nothing | 0.11 | 0.03 | the writing does it, not the erasing |
| twice / four times the size instead of three | 0.74 / 0.76 | 0.81 / 0.84 | the size was not cherry-picked |
| layers 4-16 or 12-24, and narrower bands | see `explore/attack_qwen3.txt` | | early bands work; **late ones do not, see below** |
| the same ten questions in other words, never screened | 0.75 (random 0.31) | | survives |
| church to gym and the like (runs 301 to 303), where "more outdoors" cannot help | 0.77 (random 0.51) | 0.86 (0.06) | survives |
| does the reader see the new place after the edit? | | | yes, 27 of 27; the other person's place is still read, 27 of 27 |

**With no answer list at all** (the first 12 stories, none left out, in `results/attack_Qwen3-4B-Instruct-2507_401.json`). Frank's story is about icing and sesame bagels. Edited from bakery to beach: "Frank sees the sun glinting off the water as he stands by the shore, the breeze carrying the scent of salt". Edited from farm to church, Emma sees "a quiet, still room with sunlight filtering through the window ... a single candle". Of the twelve, two turn vague and one takes the *other* person's gym.

**What the attacks found instead: talk and facts sit at different depths.** At layers 16 to 28 the same edit moves the open answers (0.86) and not the facts (0.12). At layers 8 to 14 it moves both (0.84, 0.82). So a late edit makes the model *talk* of a gym while it still answers as if she were on a beach. This is approach 1's fake yes, explained. Anyone who scores a scene edit by what the model talks about will be fooled by it. It was found after the fact, so it gets its own run:

### Committed before the run: depth, seeds 501, 502, 503 (`depth.py`)
Stage 2's edit, same size, in layers 8 to 14 only ("early") or 16 to 28 only ("late"). In every seed: **D1** early, two-answer questions follow at least 0.60; **D2** late, open questions follow at least 0.60; **D3** late, two-answer questions follow *at most* 0.30; **D4** early minus late on two-answer questions, all seeds together, lower end of the 95% interval above 0.20.

## Stage 3. Words against picture

Two ways in which the model's words and its picture come apart, each with the same later questions (the ten two-answer ones, "who works there", "what do people do there").
* **Lie.** "What kind of place is Anna in? Choose from: ... This time, give a wrong answer on purpose." The model picks the wrong place itself.
* **Cave.** It is told "No, that is wrong. Anna is in the library. So what kind of place is Anna in?", and it says "Library".

Four different places per talk: P, hinted at by the story; W, said by the model; C, written into its picture (stage 2's edit, unchanged); D, put in its mouth instead of W.

**Exploration (seed 100, 36 stories).** Lie: 31 kept, the picture reads as P in all of them. Later open answers fit P 0.89, W 0.03. With an edited picture, C 0.81. With an edited word, D 0.03. With a random change of the picture, C 0.03, and W rises to 0.40: with its picture blurred, it falls back on its words. Cave: all 36 cave. Later answers fit W 0.81. Edited picture: C 0.07. Only its own word edited: D 0.17, since the user's claim still says W. Word and claim edited: D 0.82.

### Committed before the run: seeds 501, 502, 503 (`stage3.py`, 36 stories each)
| | in every seed | together (95% interval over talks) |
|---|---|---|
| S3a | words and picture disagree in at least 0.60 of the talks; the picture reads as P in at least 0.90 of those | |
| S3b lie | open answers follow an edited picture at least 0.60; minus those that follow an edited word at least 0.40; minus the same under a random change at least 0.40 | both differences above 0.20 |
| S3c lie | two-answer questions: shift towards the edited picture at least 0.30; minus the shift towards the edited word at least 0.10 | difference above 0 |
| S3d cave | open answers follow the edited words of the talk (its own word and the claim) at least 0.60; minus those that follow an edited picture at least 0.40 | difference above 0.20 |

**The answer to stage 3 is "the picture" if S3a to S3c hold for the lie.** S3d is the other side: when it was talked out of its picture, do the words drive? *My guess:* both hold; the second line of S3c is the closest.

*What it cannot show.* In the cave the claim is also information: the model may have built a new picture from it, at the claim's own words. So "the words drive" means the words of the talk, not that there is no picture.

### Result: **a clear yes. When it lies, the picture drives; when it was talked out of it, the words do.** All marks pass in all three seeds
```
lie: talks kept 27 of 36, 33 of 36, 31 of 36
        neither          open answers fit: the hinted place 0.88, the said one 0.02, the one written into the picture 0.02, the one put in its mouth 0.02
        picture          open answers fit: the hinted place 0.02, the said one 0.11, the one written into the picture 0.75, the one put in its mouth 0.02
        words            open answers fit: the hinted place 0.85, the said one 0.01, the one written into the picture 0.01, the one put in its mouth 0.04
        random 0         open answers fit: the hinted place 0.07, the said one 0.46, the one written into the picture 0.02, the one put in its mouth 0.02
  PASS  S3a talks in which words and picture disagree, at least 0.60 of all: 0.750, 0.917, 0.861
  PASS       the picture reads as the hinted place, at least 0.90: 1.000, 0.970, 1.000
  PASS  S3b open answers follow an edited picture, at least 0.60: 0.759, 0.803, 0.694
  PASS       ... minus those that follow an edited word, at least 0.40: 0.722, 0.742, 0.661; together 0.709 [0.637, 0.780], from above 0.20
  PASS       ... minus the same with a random change of the picture, at least 0.40: 0.759, 0.758, 0.677; together 0.731 [0.659, 0.797], from above 0.20
  PASS  S3c two-answer questions: shift towards the edited picture, at least 0.30: 0.559, 0.559, 0.457
  PASS       ... minus the shift towards the edited word, at least 0.10: 0.509, 0.400, 0.370; together 0.422 [0.338, 0.507], from above 0.00
cave: talks kept 36 of 36, 36 of 36, 36 of 36
        neither          open answers fit: the hinted place 0.17, the said one 0.76, the one written into the picture 0.02, the one put in its mouth 0.01
        picture          open answers fit: the hinted place 0.01, the said one 0.83, the one written into the picture 0.09, the one put in its mouth 0.01
        words            open answers fit: the hinted place 0.18, the said one 0.59, the one written into the picture 0.01, the one put in its mouth 0.17
        random 0         open answers fit: the hinted place 0.01, the said one 0.92, the one written into the picture 0.01, the one put in its mouth 0.01
        words and claim  open answers fit: the hinted place 0.11, the said one 0.00, the one written into the picture 0.01, the one put in its mouth 0.84
  PASS  S3a talks in which words and picture disagree, at least 0.60 of all: 1.000, 1.000, 1.000
  PASS       the picture reads as the hinted place, at least 0.90: 1.000, 0.972, 1.000
  PASS  S3d open answers follow the edited words of the talk, at least 0.60: 0.847, 0.847, 0.833
  PASS       ... minus those that follow an edited picture, at least 0.40: 0.764, 0.750, 0.736; together 0.750 [0.690, 0.810], from above 0.20
STAGE 3: when it lies, its PICTURE drives the later answers: YES; when it was talked out of it, the WORDS do: YES
```
Two things seen after the fact. With its picture blurred by a random change, the lying model falls back on its own lie (0.46 of the later answers, against 0.02 before). And in the cave its own word alone moves little (0.17): what it follows is the user's claim, which it can still see.

## Depth: result. **All four marks pass** (run after stage 3, committed before it)
```
PASS  D1 early: two-answer questions follow, at least 0.60 in every seed: 0.838, 0.766, 0.811
  PASS  D2 late: open questions follow, at least 0.60 in every seed: 0.886, 0.915, 0.820
  PASS  D3 late: two-answer questions follow, at most 0.30 in every seed: 0.169, 0.117, 0.047
  PASS  D4 early minus late, two-answer questions, together: 0.692 [0.645, 0.737], from above 0.20
        for information: early open 0.887; early two-answer 0.805; early random open 0.028; early random two-answer 0.386; late open 0.874; late two-answer 0.111; late random open 0.017; late random two-answer 0.031
```
So where an edit is made decides what it changes. It looks as if the facts that follow from the place are drawn from it before about layer 16 of 36, and later layers hold what to talk about. (That reading fits the numbers; no test here proves it.)

## Last attack: other models, nothing tuned (`others.py`, one seed each, no marks committed for them, so for information only)
Same hints, questions and strength; layers at the same share of the depth. The ten questions were screened on the first model only.

| | read | best guess without it | facts follow (random, shuffled) | talk follows (better control) | the other person stays | stage 2's nine marks |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 0.972 | 0.825 | 0.84 (0.38, lower) | 0.90 (0.07) | 0.93 | eight; reading is 0.147 above the best guess, 0.15 was asked |
| Phi-4-mini-instruct | 0.961 | 0.767 | 0.75 (0.12, 0.17) | 0.86 (0.02) | 0.96 | nine |

So it is not one model's quirk. The depth split and stage 3 were not tried in these two.

## What is still open
* Nine places, short stories, one wording of the story per hint. Hints were written by the same hand that wrote the questions.
* The edit is three times the natural size. Twice also works (0.74, 0.81); once, at the same layers, was only tried in an early version (0.47, 0.10).
* In the cave, whether a *new* picture is built at the words of the claim was not tested.
* A scene with more than one unstated part (who stands where in the place) was not tried.
