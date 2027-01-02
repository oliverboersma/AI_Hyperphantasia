# What is already known, what we add, and what would be new

Written before the H4 runs. Based on two rounds of web search and on the arXiv abstracts of the papers below. I read
the full text of only three (marked †), searching for passages rather than reading line by line. Absence from
this page means "not found", not "does not exist".

## Already shown by others

**Models keep an editable state of the situation in a text.**
[Li, Nye and Andreas 2021](https://arxiv.org/abs/2106.00737) decode entity states from BART and T5 and change
them with predictable effects on generation. The states they track are described by the text.

**Attributes are tied to the right entity, and the tie can be edited.**
[Feng and Steinhardt 2023](https://arxiv.org/abs/2310.17191) find binding vectors.
[Propositional probes†, Feng, Russell and Steinhardt 2024](https://arxiv.org/abs/2406.19501) decode facts such as
`WorksAs(Greg, nurse)`. They also show that the decoded facts stay faithful when the model's *answers* do not,
under prompt injection, backdoors and gender bias. **This is the closest work to our Stage 3**, and it came first.
Their facts are stated in the text.

**Models use unstated steps.** [Yang et al. 2024](https://arxiv.org/abs/2402.16837) and
[Biran et al. 2024](https://arxiv.org/abs/2406.12775) show an unnamed "bridge" entity being resolved inside the
model and then used. [Yamakoshi et al. 2023†](https://arxiv.org/abs/2306.03882) trace implicit situation models
in pronoun resolution.

**One attribute can be changed while others stay.** [RAVEL, Huang, Wu and Potts 2024](https://arxiv.org/abs/2402.17700)
scores exactly this ("cause" and "isolate") for facts about named entities, such as a city's country and language.

**Adding directions steers behaviour, and evidence in the text and steering combine.**
[Bigelow et al. 2025](https://arxiv.org/abs/2511.00617) model both as updates of a belief in a concept.

**What a model says and holds can come apart.** [Wang et al. 2025](https://arxiv.org/abs/2508.02087) trace caving to a
user's opinion to deeper layers. [Li et al. 2026](https://arxiv.org/abs/2605.29087) find reasoning that stays right
while the answer folds. [Bhupatiraju and Nyaupane 2026†](https://arxiv.org/abs/2609.27038) patch a model's own
stated steps and find about 77% of them load-bearing in Qwen3-4B. That fits our finding that a statement
carries real weight.

## What our first study adds

* The state we read and edit is **inferred and never stated**: no place is named, and bag-of-words decoders sit near
  0.24 where activations reach 0.99.
* The target is a **third** value that is neither in the text nor in the model's own words, so an edit cannot work
  by damaging the original.
* Picture, text and the model's own statement are moved **separately** in one design.

These are refinements. **"Models hold an inner state that can be read, edited and can disagree with the output" was
already known.** I would not claim it as new.

## What would be new in this study

I found no paper that does the following, and it is what H4 and H5 test:

1. Change **one unstated part** of an inferred scene while another part, on the same tokens, stays put, and check
   **consequences that neither part predicts alone**, on combinations absent from building the edit.
2. Pit edits built from **clues** against edits built from the **bare word**. This asks whether an inferred scene is
   stored in any richer form than its name. Steering papers usually pick one source and do not compare.
3. In disagreements that arise **without any edit**, compare moving the picture with replacing the model's words.

**Sharpened claim.** "From clues alone, a language model fills in separate parts of a scene. Each can be changed on its
own, and the model works out what follows from the new combination." Whether each part is more than a
label is left open, and H4 is built to answer it either way.
