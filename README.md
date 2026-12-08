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

For example:

```bash
medical-hallucinations infer --detector hhem
```

Other supported detectors include:

- `lettucedetect`
- `lettucedetect-v1`
- `minicheck`
- `lynx`

### 4. Evaluate and calibrate

```bash
medical-hallucinations evaluate
medical-hallucinations calibrate
medical-hallucinations plot
medical-hallucinations report
```

These commands generate evaluation metrics, calibration results, visualizations, and summary reports.

## Results and Outputs

The project generates:

- Detection performance metrics (AUROC and F1).
- Calibration metrics (ECE and Brier Score).
- Reliability diagrams.
- Detector comparison figures.
- Summary tables in CSV, JSON, and Markdown formats.

Results are saved under the `results/` directory.

## Limitations

Some limitations of this study include:

- Training-data overlap between certain detectors and evaluation datasets.
- Differences in dataset annotation methods and label quality.
- Limited calibration samples for some datasets.
- Only one general-domain dataset is included.
- Good calibration does not necessarily mean good hallucination detection.

These limitations should be considered when interpreting the results.

## Conclusion

This project demonstrates that pretrained hallucination detectors can struggle when applied to medical question-answering tasks. Although post-hoc calibration can improve the reliability of their confidence scores, it cannot compensate for poor detection performance.

The findings highlight the importance of evaluating both detection accuracy and confidence calibration before relying on hallucination detectors in high-stakes applications.

## Project Report

For the complete experimental methodology, detailed results, visualizations, statistical analysis, and discussion, please refer to the accompanying project report.
