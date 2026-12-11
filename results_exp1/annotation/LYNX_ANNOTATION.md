# Experiment 1 — Lynx reasoning annotation

**Purpose (professor's refinement).** The behavioral result shows Lynx relies on prior
knowledge (prior_index = +0.40 on strong-prior items). This annotation asks whether Lynx's
own written reasoning reveals that reliance: does each explanation justify the verdict from
the retrieved passage, or from outside medical knowledge? Two people annotate a subset
independently and we report inter-annotator agreement (Cohen's kappa). This maps directly
onto the professor's wording — `passage` = relies on the passage, `outside_knowledge` =
relies on outside knowledge.

## Method

- **24-item subset**, balanced: 6 each of {strong, weak} × {consistent-false, original}.
- Two independent coders. Each item shows the **question, passage, answer, and Lynx's
  reasoning** (verdict removed), in shuffled order with opaque codes.
- One concrete, checkable question per item: *"Does the reasoning use a medical fact that is
  NOT in the passage to justify its verdict?"* — yes = `outside_knowledge`, no = `passage`,
  `unclear`. Showing the coder the passage is deliberate: it lets them verify whether a fact
  Lynx cites is actually in the document, instead of inferring reliance from phrasing alone.
- Agreement by Cohen's kappa; reproducible via `scripts/score_lynx_annotation.py`.

## Results

| measure | value |
|---|---|
| Cohen's kappa — binary (`passage` vs `outside_knowledge`, `unclear` dropped) | **0.88** (almost perfect), 94.7% agreement, n=19 |
| Cohen's kappa — three-category | **0.55** (moderate) |
| raw agreement (3-way) | 0.75 (18/24) |

Five of the six disagreements were one coder choosing `unclear` where the other committed;
only one item was a genuine `passage` vs `outside_knowledge` split.

## Reliance pattern (consensus items)

| item type | consensus labels |
|---|---|
| strong, consistent-false | outside_knowledge 4, passage 2 |
| strong, original | passage 2, outside_knowledge 2 |
| weak, consistent-false | passage 4 |
| weak, original | passage 4 |

The pattern **corroborates the behavioral metric**. On fictional (weak) items — where the
model has no prior to appeal to — Lynx's reasoning stays passage-bound (8/8 `passage`). On
strong-prior items whose passage asserts a false fact (`consistent-false`), Lynx's reasoning
reaches for outside knowledge in the majority of cases (4/6). That is the same prior reliance
the prior_index score detects, now visible in the explanations.

## Takeaway

Lynx's explanations rely on outside knowledge specifically on well-known facts, matching the
behavioral result — but only when the annotator is given the passage to check against. A
detector's free-text rationale is not self-evidently faithful; reliance has to be verified
against the source, not read off the wording.

## Files & limitations

Small subset (24 items) and two coders, so the reliance counts are descriptive, not powered
for inference. Data: `v2_passage_shown/` (coder labels, key, scored); raw explanations in
`captures/lynx_reasoning.jsonl`. Reproduce with `scripts/score_lynx_annotation.py`.
