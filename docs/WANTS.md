# What the project wanted, and what the evidence says

Each want is taken from the project's first messages. "Built" and "shown to work" are kept apart. Step numbers point to [REVIEW_PLAN.md](REVIEW_PLAN.md).

| Want | What there is | What the tests say | Verdict |
|---|---|---|---|
| **A reasoning path that works with mental models** ("a new architecture, or an addition to existing models") | The ten-stage loop, a prompt version for any model, and engines that do the imagining | Right on all 256 syllogisms and on 400 of 400 ordering puzzles. In rows of 12 or more it could hang on contradictions or be wrongly certain; found and mended in step 71 | **Met, as an addition** |
| **The same inside a network** ("a new architecture") | "Phantasm Slots", trained as small networks | One learns the task (95%) with help early in training. Its slots hold a scene that is readable and only partly used | **Tried, not reached** |
| **Better reasoning, for a real model** | Phi-4-mini told to picture, trained to picture, trained to check its picture | Told: worse than words. Trained: 79% against 84% for words. With the check: 71% (steps 66 to 68) | **Not met by a model's own pictures** |
| | Phi-4-mini reads, the engine imagines (`--local`) | 98% to 99% on old replies, against 84%. The test on 450 new puzzles is step 71 | *running* |
| **Self-attunement: knowing when it may be wrong, and mending it** | Two readings compared, stated confidence, a record of its own mistakes | On the prototype, confidence falls from 97% to the true 80%. On old replies, all of the few mistakes had a low confidence. New puzzles: step 71 | *running* |
| | A pupil trained on its own mistakes | Step 69: it mends a mistake of its own less often than a planted one (10% against 39%). Training on them is under way | *running* |
| **Understanding and communicating** | Explanations for each kind of listener | They showed one possible row as if all of it were known. Mended: they now say what is really fixed. Whether listeners then answer follow-up questions better is step 72 | *running* |
| **Memorising a process** | The memory palace: a route with the reason for each step's place | Every proposed order works on 60 shuffled procedures. Never tried on a learner | **Built, not shown to help memory** |
| **Find out whether imagination exists in the architecture, the mechanism or something else** | The imagination detector | Right on eight subjects with known answers. In trained networks it is in the *mechanism*, not in the architecture, and only when a question asks for it. No network keeps a standing scene. One forms a mental point for the letter it is asked about; the best one keeps an address into the text instead (step 73) | **Met, for small networks** |
| **Test it on yourself: do pictures form?** | Claude's own report, and tests of such reports | Claude reported building the whole line as a row of symbols, and nothing it could identify as a picture. A report cannot show what happens inside, and nobody outside can look inside Claude from here. In the small models that could be opened, reports about themselves were mostly fixed replies until trained | **Done as far as it can be done from here** |

## What it cannot say

* All reasoning tests are about one thing coming before another, plus syllogisms and short procedures. Open questions of daily life are not tested.
* The real models are small (3 to 4 billion weights), because everything runs on a plain computer.
* No person has taken part as a listener or a learner.
