# Medical Hallucination Detectors

**Trusting Hallucination Detectors in Medicine: A Training-Free Analysis of Accuracy and Confidence Calibration**

## Project Overview

Large language models can generate answers that contain incorrect or unsupported information, even when they use retrieved documents to support their responses. This is known as hallucination.

In medical applications, these errors can be particularly concerning because inaccurate information may affect clinical decisions.

This project evaluates five pretrained hallucination detectors to investigate how well they identify hallucinations in general and medical question-answering tasks. We also examine whether their confidence scores are reliable and whether calibration techniques can improve them.

All detectors are used without additional training or fine-tuning.

## Research Questions

The project focuses on three research questions:

- **RQ1 – Detection:** How accurately can pretrained detectors identify hallucinations in medical question-answering tasks compared with general-domain tasks?
- **RQ2 – Calibration:** Are detector confidence scores reliable, and does calibration change across general and medical domains?
- **RQ3 – Recalibration:** Can post-hoc calibration improve the reliability of detector confidence scores?

## Datasets

We evaluate the detectors on four datasets:

| Dataset | Domain | Description |
|---|---|---|
| RAGTruth QA | General | Human-annotated hallucinations in question-answering responses |
| RAGBench CovidQA | Medical | Question answering based on COVID-19 research |
| RAGBench PubMedQA | Medical | Biomedical research question answering |
| MedHallu | Medical | Expert-labelled correct and generated hallucinated answers |

Each dataset is divided into two partitions:
- **Calibration (20%):** Used to fit calibration methods and tune thresholds.
- **Evaluation (80%):** Used to measure final model performance.

Answers from the same source question are kept in the same partition to prevent data leakage.

## Hallucination Detectors

Five pretrained detectors are evaluated:

| Detector | Model |
|---|---|
| HHEM-2.1-Open | Vectara HHEM |
| LettuceDetect-v2 | Qwen-based detector |
| LettuceDetect-v1 | ModernBERT-based detector |
| MiniCheck-7B | Bespoke MiniCheck |
| Lynx-8B | PatronusAI Lynx |

All detector outputs are converted into a common score representing the probability that an answer contains a hallucination.

## Methodology

The experimental pipeline consists of the following stages:

1. **Data preparation:** Load, process, and split the datasets.
2. **Detector inference:** Run each pretrained detector on the questions, retrieved passages, and answers.
3. **Detection evaluation:** Measure performance using AUROC and F1-score.
4. **Calibration evaluation:** Measure confidence reliability using Expected Calibration Error (ECE) and Brier Score.
5. **Post-hoc recalibration:** Apply Platt scaling, temperature scaling, and isotonic regression to improve confidence calibration.
6. **Visualization and reporting:** Generate comparison plots, reliability diagrams, and summary tables.

The detectors remain frozen throughout the experiments. Only the post-hoc calibration methods are fitted using the calibration partition.

**Label convention:** `1 = hallucinated`. All detector scores represent `P(hallucinated)`.

## Key Findings

The experiments revealed several important findings:

- **Performance decreases in medical settings:** Most detectors perform worse on medical datasets than on general-domain data.
- **PubMedQA is particularly challenging:** All five detectors struggle to distinguish hallucinated from supported answers on this dataset.
- **MiniCheck is relatively consistent:** It maintains comparatively strong detection performance across different domains.
- **Raw confidence scores are unreliable:** Several detectors show substantial calibration errors, particularly on medical datasets.
- **Platt scaling improves calibration:** It reduces ECE in 18 out of 20 detector-dataset combinations and brings all medical ECE scores to 0.10 or below.
- **Calibration does not guarantee detection quality:** Improving confidence reliability does not necessarily improve a detector's ability to distinguish hallucinated answers from correct ones.

Overall, the results show that pretrained hallucination detectors should not automatically be trusted when applied to medical question-answering systems.

## Repository Structure

```text
hallucination/
│
├── artifacts/       # Model and experiment artifacts
├── configs/         # Configuration files
├── data/            # Raw and processed datasets
├── notebooks/       # Experiment notebooks
├── src/             # Main project source code
│   └── medical_hallucinations/
│       ├── datasets/
│       ├── detectors/
│       ├── evaluation/
│       ├── calibration/
│       ├── visualization/
│       └── pipelines/
│
├── tests/           # Unit tests
├── results/         # Predictions, metrics, and figures
├── README.md
└── pyproject.toml
```

## Installation and Usage

The project uses Python. Detector environments are separated because some models require different library versions and dependencies.

### 1. Install the project dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install -e '.[data,plot,dev]'
```

### 2. Prepare the datasets

```bash
medical-hallucinations prepare
```

### 3. Run detector inference

Detector inference requires the corresponding model dependencies and, for some detectors, a CUDA-compatible GPU.

Each detector family has its own environment:

```bash
# HHEM (CPU is fine; Python 3.11/3.12)
python3.12 -m venv .venv-hhem && .venv-hhem/bin/python -m pip install -e '.[hhem]'
HF_HOME=$PWD/artifacts/huggingface .venv-hhem/bin/medical-hallucinations infer --detector hhem

# LettuceDetect v2 and v1 on a CUDA GPU
python3.12 -m venv .venv-lettuce && .venv-lettuce/bin/python -m pip install -e '.[lettucedetect]'
.venv-lettuce/bin/medical-hallucinations infer --detector lettucedetect --device cuda
.venv-lettuce/bin/medical-hallucinations infer --detector lettucedetect-v1 --device cuda

# MiniCheck-7B and Lynx-8B on vLLM (Linux + NVIDIA GPU, ~16 GB each in bf16)
python3.12 -m venv .venv-vllm && .venv-vllm/bin/python -m pip install -e '.[vllm]'
.venv-vllm/bin/medical-hallucinations infer --detector minicheck --device cuda --batch-size 64
.venv-vllm/bin/medical-hallucinations infer --detector lynx --device cuda --batch-size 64
```

LettuceDetect-v2 only emits spans, so its score is read from its own token probabilities: one
teacher-forced forward pass gives the probability of the "no hallucinated spans" reply
(`detectors/causal_lm.py`). Lynx writes its reasoning before a PASS/FAIL verdict, so its score
is read from the token probabilities at the verdict (`detectors/lynx.py`). Every cached score
stores the model revision and a fingerprint of its input, and an interrupted run resumes.

### 4. Evaluate and calibrate

```bash
medical-hallucinations evaluate
medical-hallucinations calibrate
medical-hallucinations plot
medical-hallucinations report
medical-hallucinations selective   # extension 2: detectors as a safety gate (CPU, under a minute)
python -m unittest discover -s tests
```

These commands generate evaluation metrics, calibration results, visualizations, and summary reports.

## Results and Outputs

The project generates:

- Detection performance metrics (AUROC and F1).
- Calibration metrics (ECE and Brier Score).
- Reliability diagrams.
- Detector comparison figures.
- Summary tables in CSV, JSON, and Markdown formats.

Results are saved under the `results/` directory. The Word reports are built from these results:

```bash
npm install docx@9.5.1
node report/build_report.js               # full project report
node report/build_experiment2_report.js   # standalone extension 2 report
```

## Limitations

Some limitations of this study include:

- Training-data overlap between certain detectors and evaluation datasets.
- Differences in dataset annotation methods and label quality.
- Limited calibration samples for some datasets.
- Only one general-domain dataset is included.
- Good calibration does not necessarily mean good hallucination detection.

These limitations should be considered when interpreting the results.

## Additional Experiments (Extra Credit)

As an extension of the original project, we conducted two additional experiments based on
feedback from our project advisor. These experiments investigate whether hallucination
detectors rely on retrieved evidence or memorized knowledge, and whether their predictions
can support safer automated decision-making.

### Experiment 1: Evidence Following vs. Memorized Knowledge (completed)

**Research question:** Do hallucination detectors evaluate answers against the provided
passage, or do they rely on medical knowledge learned during pretraining?

We created controlled modifications to question-answering examples to test how detectors
respond when the retrieved passage conflicts with known facts. 60 question groups — 30
well-known ("strong-prior") facts and 30 fictional ("weak-prior") findings — were each
expanded into five conditions and evaluated with a paired design:

1. **Original passage:** the original evidence and answer.
2. **Contradicting passage:** the passage is flipped to a false fact while the true answer is
   kept, so the passage contradicts the answer.
3. **Consistent but false:** both passage and answer are set to the same plausible-but-false fact.
4. **Neutral edit:** an unrelated detail is changed; factual meaning preserved.
5. **Original passage with false answer:** an anchor condition measuring whether detectors
   flag an incorrect answer despite supporting evidence being available.

The primary metric is `prior_index` = score(consistent-false) − score(original): both are
passage-supported, so a grounded detector gives ≈ 0, while a positive value on strong-prior
items (with ≈ 0 on weak-prior items) is the signature of relying on pretraining knowledge.
All indices use 95% grouped bootstrap intervals. We also measured each underlying model's
closed-book answers and confidence to confirm which facts it actually holds, and two
annotators hand-coded Lynx's written explanations (with the passage shown) as relying on the
passage or on outside knowledge.

Main findings:

- **HHEM and LettuceDetect are grounded** (`prior_index` ≈ 0 on both strong and weak items).
  **MiniCheck and Lynx rely on prior knowledge:** `prior_index` of 0.28 and 0.40 on
  strong-prior items versus ≈ 0 on fictional items. Controls validate the design — neutral
  edits do not trigger the detectors (`neutral_index` ≈ 0) and all four flag a false answer
  against a true passage (`anchor_index` 0.6–1.0).
- **Closed-book checks confirm the split for every underlying model:** Llama-3.1-8B (Lynx)
  knew 30/30 strong facts, InternLM2.5-7B (MiniCheck) 30/30, Qwen-1.5B (LettuceDetect) 28/30;
  none of the three could produce any of the 30 fictional findings. Prior reliance is driven
  by priors the models actually hold.
- **Lynx reasoning annotation** (24-item subset, two coders, passage shown) reached Cohen's
  κ = 0.88 (binary) / 0.55 (three-way). The pattern corroborates the behavioral metric: on
  strong-prior false passages Lynx's reasoning appeals to outside knowledge, while on
  fictional items it stays passage-bound.

Outputs: `results_exp1/` (tables `exp1_indices.csv`, `exp1_per_group.csv`, `exp1_verdicts.csv`,
`SUMMARY.md`; `figures/`; closed-book `CLOSED_BOOK.md` + `captures/`; Lynx coding under
`annotation/`), and `EXPERIMENT1.md`.

### Experiment 2: Risk-Based Automated Answer Approval (completed)

**Research question:** Can hallucination detectors safely identify answers that can be
automatically approved, while sending higher-risk answers for human review?

`medical-hallucinations selective` reuses the cached scores (no GPU). An answer is
auto-approved when its score is below a threshold and reviewed otherwise. Two risk definitions
are reported: **selective risk** (share of approved answers that are hallucinated) and **miss
rate** (share of all hallucinations that get approved). For limits of 1%, 5% and 10%,
thresholds come from three rules: *achievable* (best threshold on the evaluation data itself,
an upper bound), *tuned* (best on the calibration partition, no guarantee) and *guaranteed*
(conformal risk control for the miss rate; Learn-then-Test for the selective risk). A
cost-sensitive gate compares approving when the raw or recalibrated probability is below 1/C
(a missed hallucination costs C reviews) with a re-tuned threshold, over a sweep of C.
Transfer tables apply calibrators and thresholds fitted on general-domain data to medical
data. Intervals are 95% grouped bootstrap intervals.

Main findings:

- On RAGTruth the best detector can approve 76% of answers with at most 5% of approved answers
  hallucinated; on MedHallu and PubMedQA no detector exceeds 9%, while a perfect detector
  could approve 53% and 74%. The base rate explains only part of the gap.
- Thresholds tuned on the calibration partition broke their limit on held-out data in most
  cases. Conformal risk control kept the miss rate within its limit on average; Learn-then-Test
  certified no threshold on medical data at these sample sizes.
- Approving when the Platt-scaled probability is below 1/C beat raw scores and re-tuned
  thresholds in most cost settings.
- Calibrators and thresholds fitted on general data did not transfer to medical data.

Outputs: `results/metrics/selective/` (tables, including `summary.md`),
`results/figures/selective/`, and the standalone report
`report/Experiment2_Safety_Gate_Report.docx`.
## Conclusion

This project demonstrates that pretrained hallucination detectors can struggle when applied to medical question-answering tasks. Although post-hoc calibration can improve the reliability of their confidence scores, it cannot compensate for poor detection performance.

The findings highlight the importance of evaluating both detection accuracy and confidence calibration before relying on hallucination detectors in high-stakes applications.

## Project Report

For the complete experimental methodology, detailed results, visualizations, statistical analysis, and discussion, please refer to the accompanying project report.
