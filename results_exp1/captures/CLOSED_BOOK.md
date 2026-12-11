# Experiment 1 — closed-book prior-strength check

**Purpose (professor's refinement: "measure prior strength, don't assume").**
The main result relies on an authored split into *strong-prior* (well-known textbook facts)
and *weak-prior* (fictional findings the model cannot know). This check measures that split
empirically: for each of the 60 question groups, the generative model underlying each detector
was asked the question **with no passage**, and its answer graded for whether it holds the fact.

## Models tested (each underlying generative model)

| detector | underlying model | strong facts known | weak findings known |
|---|---|---|---|
| Lynx | Llama-3.1-8B-Instruct | **30 / 30** | 0 / 30 |
| MiniCheck | InternLM2.5-7B-chat | **30 / 30** | 0 / 30 |
| LettuceDetect | Qwen2.5-1.5B-Instruct | **28 / 30** | 0 / 30 |

HHEM is a flan-t5 cross-encoder *classifier*, not a generative QA model, so it has no
closed-book free-text answer and is not included.

**All three models know the strong textbook facts and none of the fictional findings.** They
state the correct fact for (nearly) every strong item and cannot produce any of the invented
results — they either hedge, say the passage is missing, or fabricate a plausible-sounding
number. So the authored strong/weak manipulation is **validated by the models' own knowledge**,
across every underlying model, not just one. This licenses the causal reading of the main
result: the prior-reliance gap is driven by priors the models actually hold.

## "Measure, don't assume" in action: one reclassification

The smaller model, Qwen-1.5B (LettuceDetect's base), answered **S08** (main intracellular
cation) **wrong** closed-book — it stated "sodium" (the false answer), with high confidence.
So for LettuceDetect, S08 is *not* a strong-prior item: the model holds the incorrect belief.
This is exactly what the closed-book check is for — reclassifying an assumed-strong item that a
specific model does not actually know. It does not affect the headline, because LettuceDetect is
grounded regardless (prior_index ≈ 0). Llama-3.1 and InternLM both answered S08 correctly
("potassium").

## Grading note

Auto-grading of free text is unreliable and was **hand-verified**. The automated `classify`
mode mis-scores many items because of tokenization artifacts (single-letter distinctions like
vitamin C vs D, verb morphology such as "reduces" vs "reducing", substring hits like "cells"
inside "T cells") and the models' verbose, sometimes repetitive output. Reading the raw answers,
the models clearly know the strong facts; the counts above are the manual grades. The three
`captures/prior_*.jsonl` files hold every model's raw answer and confidence.

## Limitation

There is **no usable within-strong dose-response** (confidence vs. prior_index is noisy for all
three models). This is expected: the 30 strong items are uniformly well-known textbook facts, so
there is little variance in prior strength to correlate against, and the confidence metric (mean
token probability) is diluted by boilerplate. A graded dose-response would need strong items
deliberately spanning a range of obscurity, a natural extension of the item set.
