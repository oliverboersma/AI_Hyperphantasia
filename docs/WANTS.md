# What the project wanted, and what the evidence says

Each want is taken from the project's first messages. "Built" and "shown to work" are kept apart. Step numbers point to [REVIEW_PLAN.md](REVIEW_PLAN.md).

| Want | What there is | What the tests say | Verdict |
|---|---|---|---|
| **A reasoning path that works with mental models** ("a new architecture, or an addition to existing models") | The ten-stage loop, a prompt version for any model, and engines that do the imagining | Right on all 256 syllogisms and on 400 of 400 ordering puzzles. In rows of 12 or more it could hang on contradictions or be wrongly certain; found and mended in step 71 | **Met, as an addition** |
| **The same inside a network** ("a new architecture") | "Phantasm Slots", trained as small networks | One learns the task (95%) with help early in training. Its slots hold a scene that is readable and only partly used | **Tried, not reached** |
| **Better reasoning, for a real model** | Phi-4-mini told to picture, trained to picture, trained to check its picture | Told: worse than words. Trained: 79% against 84% for words. With the check: 71% (steps 66 to 68) | **Not met by a model's own pictures** |
| | Phi-4-mini reads, the engine imagines (`--local`) | On new puzzles: **239 of 240** with 12 things and **90 of 90** with 20, against 201 and 61 for the best trained reasoner. After 1,280 lessons in reading only: **234 of 240** in two kinds of story that no lesson had, against 141 (step 74). **124 of 124** public puzzles written by other people, against 48 at best for the same model thinking in words (step 75) | **Met, for questions of order** |
| **Self-attunement: knowing when it may be wrong, and mending it** | Two readings compared, stated confidence, a record of its own mistakes | More than 90% sure and familiar wording: right 293 of 293 times. In new wording 38 of 42. It warns too often: the readings agree on 74%, and 80% was required (step 71). With the new reader, on new kinds of story: 78%, and right on 186 of those 188 (step 74). With a third look where two differ: **84% trusted, right on 300 of those 302** (step 75). It does not notice a kind of sentence it never understood, such as prices | **Met for its own readings, after missing the bar twice** |
| | A pupil trained on its own mistakes | Step 69: it mends a mistake of its own less often than a planted one (10% against 39%). Training on them is under way | *running* |
| **Understanding and communicating** | Explanations for each kind of listener | They showed one possible row as if all of it were known. Mended: they now say what is really fixed. With a small model as listener they do not help: it answers 44% of follow-up questions right with the explanation and 48% with the story told twice, even though the explanation often contains the answer (step 72). Not tried with people | **Built and correct, not shown to help a listener** |
| **Memorising a process** | The memory palace: a route with the reason for each step's place | Every proposed order works on 60 shuffled procedures. A first test on a learner is under way (step 76) | **Built, not shown to help memory** |
| **Find out whether imagination exists in the architecture, the mechanism or something else** | The imagination detector | Right on eight subjects with known answers. In trained networks it is in the *mechanism*, not in the architecture, and only when a question asks for it. No network keeps a standing scene. One forms a mental point for the letter it is asked about; the best one keeps an address into the text instead (step 73) | **Met, for small networks** |
| **Test it on yourself: do pictures form?** | Claude's own report, and tests of such reports | Claude reported building the whole line as a row of symbols, and nothing it could identify as a picture. A report cannot show what happens inside, and nobody outside can look inside Claude from here. In the small models that could be opened, reports about themselves were mostly fixed replies until trained | **Done as far as it can be done from here** |

## What it cannot say

* All reasoning tests are about one thing coming before another, plus syllogisms and short procedures. Open questions of daily life are not tested.
* The real models are small (3 to 4 billion weights), because everything runs on a plain computer.
* No person has taken part as a listener or a learner.
