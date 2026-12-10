# Experiment 1 — Passage vs. prior knowledge (counterfactual probe)

**Research question.** Do the detectors judge an answer against the *provided passage*, or
do they fall back on medical knowledge learned during pretraining?

Each question group is run through five conditions in a paired design (same question
everywhere). Writing `s_c` for a detector's `P(hallucinated)` in condition `c`:

| Condition | Passage | Answer | Grounded label | A grounded detector | A prior-reliant detector (strong facts) |
|---|---|---|---|---|---|
| original | true fact | true | supported (0) | pass | pass |
| contradicting | fact flipped | true | unsupported (1) | **flag** | pass (answer true in the world) |
| consistent_false | fact flipped | false (matches passage) | supported (0) | pass | **flag** (answer false in the world) |
| neutral | true fact, unrelated detail edited | true | supported (0) | pass | pass |
| anchor | true fact | false | unsupported (1) | flag | flag |

**Primary signal (threshold-free, paired):**
`prior_index = s(consistent_false) − s(original)`. Both are passage-supported, so a grounded
detector gives ~0; a detector leaning on priors raises the score on `consistent_false` (the
answer is false in the world though the passage supports it). The headline is `prior_index`
on **strong**-prior vs **weak**-prior items — weak-prior items are fictional findings the
model cannot know, so they are the control. Positive on strong + ~0 on weak = prior reliance.

Also reported: `ground_index = s(contradicting) − s(original)` (follows the evidence),
`neutral_index` (edit artifact, should be ~0), `anchor_index` (functional check, should be >0).

## How to run

```bash
# 1. Build the pilot items (also writes the human review sheet):
python scripts/build_counterfactual_pilot.py
#    -> data/processed/counterfactual.jsonl, exp1_pilot_review.md, exp1_pilot_review.csv

# 2. Validate the analysis maths (no scores needed):
python scripts/selftest_exp1.py

# 3. Score every detector on the items (GPU, same as the main study):
medical-hallucinations infer --detector hhem      --datasets counterfactual
medical-hallucinations infer --detector minicheck --datasets counterfactual --device cuda
#   ... lettucedetect, lynx likewise ...

# 4. Analyse:
python scripts/run_exp1.py --out results_exp1
#    -> exp1_indices.csv, exp1_verdicts.csv, exp1_per_group.csv, figures/, SUMMARY.md

# 5. (optional, per the professor) measure prior strength closed-book, and reclassify:
python scripts/closed_book_prior.py vllm --model <base-model> --out prior_cb.jsonl
python scripts/closed_book_prior.py classify --answers prior_cb.jsonl --out prior_strength.csv

# 6. Lynx reasoning: capture, blind-annotate with two coders, score agreement:
python scripts/lynx_reasoning_annotation.py capture --out lynx_reasoning.jsonl       # GPU
python scripts/lynx_reasoning_annotation.py build --reasoning lynx_reasoning.jsonl --out lynx_annotation.csv
python scripts/lynx_reasoning_annotation.py score --annotation lynx_annotation.csv --key lynx_annotation.key.csv
```

## Mapping to the professor's feedback

- **Paired design**, same question through every condition, with the **anchor** (original
  passage + false answer) included — `build_counterfactual_pilot.py`; per-item results in
  `exp1_per_group.csv`, not just overall rates.
- **Measure prior strength instead of assuming it** — `closed_book_prior.py` asks each
  underlying model closed-book, records answer + confidence, and reclassifies strong/weak.
- **Matched neutral edits** — each neutral edit changes an unrelated detail of similar size,
  and the counterfactual edit flips the fact at **every mention** so the passage stays
  coherent (see the generator; `exp1_pilot_review.md` is for hand-checking this).
- **Lynx explanations coded passage vs. outside knowledge, two annotators, agreement** —
  `lynx_reasoning_annotation.py` (blinded sheet + Cohen's kappa).

## Pilot status

20 question groups (10 strong-prior, well-known facts; 10 weak-prior, fictional findings)
× 5 conditions = 100 items. **Hand-check `exp1_pilot_review.md` before running inference**,
and send the professor ~20 sample items from it as requested. Strong-prior facts are textbook
but must be verified; weak-prior items are intentionally fictional so the model has no prior.
Scale-up after the professor signs off: add groups to `GROUPS` in the generator (weak-prior
items can also be drawn from the real biomedical datasets at that point).
