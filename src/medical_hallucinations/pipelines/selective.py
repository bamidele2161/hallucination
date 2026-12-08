"""Extension experiment 2: detectors as a safety gate (selective prediction).

Reuses the cached scores; no detector is rerun. For every detector/dataset
pair, thresholds are chosen on the **calibration** partition and judged on the
**evaluation** partition, as in stages 3-5. Outputs in <metrics_dir>/selective/:

  base_rates          hallucination rate per dataset and partition
  operating_points    coverage and realized risk at each risk limit (1%, 5%, 10%),
                      for both risk definitions and three threshold rules:
                        achievable  best threshold chosen on the evaluation data itself
                                    (an upper bound, not a usable rule)
                        tuned       best threshold on the calibration data (no guarantee)
                        guaranteed  conformal risk control (miss rate) or
                                    Learn-then-Test (selective risk) on the calibration data
  aurc                area under the selective-risk/coverage curve, vs random and perfect
  cost                cost-sensitive gate over a sweep of miss/review cost ratios:
                      the threshold implied by raw or recalibrated probabilities
                      (approve when p < 1 / miss_cost) vs a threshold re-tuned on
                      the calibration data
  transfer_*          general -> medical: calibrators, cost thresholds and risk
                      thresholds fitted on general-domain calibration data, applied
                      to medical evaluation data
  curves.json         full risk-coverage curves, for figures
  summary.md          report-ready tables

All intervals are 95% grouped bootstrap intervals over the evaluation
partition, with each threshold held fixed (it was chosen on other data).
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..calibration import CALIBRATORS
from ..datasets.base import read_jsonl
from ..evaluation.calibration import expected_calibration_error
from ..evaluation.selective import (
    RISKS,
    GroupBootstrap,
    aurc,
    best_cost_threshold,
    best_threshold,
    crc_miss_threshold,
    expected_cost,
    gate_stats,
    ltt_selective_threshold,
    perfect_aurc,
    perfect_coverage,
    risk_coverage_curve,
)
from .evaluate import discover_runs, load_scored_partitions, write_table

ALPHAS = (0.01, 0.05, 0.10)
MISS_COSTS = (2, 5, 10, 20, 50, 100, 200, 500, 1000)
DELTA = 0.1  # Learn-then-Test: the limit holds with probability >= 90%.
CALIBRATION_METHODS = ("platt", "temperature", "isotonic")


class Pair:
    """Scores and labels of one detector on one dataset, split by partition."""

    def __init__(self, detector: str, dataset: str, processed_dir: Path, predictions_dir: Path):
        examples, scores, calibration, evaluation = load_scored_partitions(
            detector, dataset, processed_dir=processed_dir, predictions_dir=predictions_dir
        )
        self.detector, self.dataset = detector, dataset
        self.domain = examples[0]["domain"]
        self.cal_labels = [e["label"] for e in calibration]
        self.cal_scores = [scores[e["id"]] for e in calibration]
        self.labels = [e["label"] for e in evaluation]
        self.scores = [scores[e["id"]] for e in evaluation]
        self.base_rate = sum(self.labels) / len(self.labels)
        self.bootstrap = GroupBootstrap([e["source_id"] for e in evaluation])
        self.calibrators: dict[str, Any] = {}
        for method in CALIBRATION_METHODS:
            try:
                self.calibrators[method] = CALIBRATORS[method]().fit(
                    self.cal_scores, self.cal_labels
                )
            except ValueError:  # Single-class calibration data.
                pass

    @property
    def key(self) -> dict[str, Any]:
        return {"detector": self.detector, "dataset": self.dataset, "domain": self.domain}

    def gate_row(
        self, threshold: float | None, alpha: float | None = None,
        scores: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        """Point estimates and intervals on the evaluation partition."""
        scores = self.scores if scores is None else scores
        stats = gate_stats(self.labels, scores, threshold)
        return {
            "coverage": stats["coverage"],
            "selective_risk": stats["selective_risk"],
            "miss_rate": stats["miss_rate"],
            **self.bootstrap.gate(self.labels, scores, threshold, alpha),
        }


def _threshold_rules(
    labels: list[int], scores: list[float], alpha: float, risk: str, delta: float
) -> dict[str, float | None]:
    guaranteed = (
        ltt_selective_threshold(labels, scores, alpha, delta) if risk == "selective"
        else crc_miss_threshold(labels, scores, alpha)
    )
    return {"tuned": best_threshold(labels, scores, alpha, risk), "guaranteed": guaranteed}


def operating_rows(pair: Pair, alphas: Sequence[float], delta: float) -> list[dict[str, Any]]:
    rows = []
    for risk in RISKS:
        for alpha in alphas:
            thresholds = {
                "achievable": best_threshold(pair.labels, pair.scores, alpha, risk),
                **_threshold_rules(pair.cal_labels, pair.cal_scores, alpha, risk, delta),
            }
            perfect = perfect_coverage(pair.base_rate, alpha, risk)
            for method, threshold in thresholds.items():
                gate = pair.gate_row(threshold, alpha)
                realized = gate["selective_risk" if risk == "selective" else "miss_rate"]
                row = {
                    **pair.key, "risk": risk, "alpha": alpha, "method": method,
                    "threshold": threshold, "found": threshold is not None,
                    "n_evaluation": len(pair.labels), "base_rate": pair.base_rate,
                    "perfect_coverage": perfect,
                    "relative_coverage": gate["coverage"] / perfect,
                    "realized_risk": realized,
                    # Approving nothing never breaks the limit.
                    "limit_held": True if realized is None else realized <= alpha + 1e-12,
                    "held_rate": gate.pop(f"{risk}_held_rate"),
                    **gate,
                }
                row.pop("selective_held_rate" if risk == "miss" else "miss_held_rate")
                if method == "achievable":  # Re-optimized per resample.
                    row["coverage_ci_low"], row["coverage_ci_high"] = (
                        pair.bootstrap.achievable_coverage(pair.labels, pair.scores, alpha, risk)
                    )
                rows.append(row)
    return rows


def aurc_row(pair: Pair) -> dict[str, Any]:
    value = aurc(pair.labels, pair.scores)
    low, high = pair.bootstrap.aurc(pair.labels, pair.scores)
    perfect = perfect_aurc(pair.labels)
    random = pair.base_rate  # Random approval order: risk is the base rate at every coverage.
    return {
        **pair.key, "n_evaluation": len(pair.labels), "base_rate": pair.base_rate,
        "aurc": value, "aurc_ci_low": low, "aurc_ci_high": high,
        "aurc_random": random, "aurc_perfect": perfect,
        # 0 = no better than random order, 1 = perfect order.
        "aurc_gain": (random - value) / (random - perfect) if random > perfect else None,
    }


def _cost_row(
    pair: Pair, policy: str, threshold: float | None, miss_cost: float,
    scores: Sequence[float] | None = None, **extra: Any,
) -> dict[str, Any]:
    scores = pair.scores if scores is None else scores
    cost = expected_cost(pair.labels, scores, threshold, miss_cost)
    low, high = pair.bootstrap.cost(pair.labels, scores, threshold, miss_cost)
    trivial = min(1.0, miss_cost * pair.base_rate)  # Review all, or approve all.
    perfect = pair.base_rate  # Review exactly the hallucinations.
    stats = gate_stats(pair.labels, scores, threshold)
    return {
        **pair.key, **extra, "miss_cost": miss_cost, "policy": policy,
        "threshold": threshold, "base_rate": pair.base_rate,
        "cost": cost, "cost_ci_low": low, "cost_ci_high": high,
        "cost_trivial": trivial, "cost_perfect": perfect,
        # Share of the possible saving over the better trivial policy that is achieved.
        "cost_gain": (trivial - cost) / (trivial - perfect) if trivial > perfect else None,
        "coverage": stats["coverage"], "selective_risk": stats["selective_risk"],
        "miss_rate": stats["miss_rate"],
    }


def cost_rows(pair: Pair, miss_costs: Sequence[float]) -> list[dict[str, Any]]:
    """Bayes threshold on raw / recalibrated scores vs re-tuned and best-possible thresholds."""
    calibrated = {
        method: calibrator.predict(pair.scores) for method, calibrator in pair.calibrators.items()
    }
    rows = []
    for miss_cost in miss_costs:
        bayes = 1 / miss_cost
        rows.append(_cost_row(pair, "raw", bayes, miss_cost))
        for method, scores in calibrated.items():
            rows.append(_cost_row(pair, method, bayes, miss_cost, scores))
        tuned = best_cost_threshold(pair.cal_labels, pair.cal_scores, miss_cost)
        rows.append(_cost_row(pair, "tuned", tuned, miss_cost))
        best = best_cost_threshold(pair.labels, pair.scores, miss_cost)
        rows.append(_cost_row(pair, "achievable", best, miss_cost))
    return rows


def transfer_rows(
    source: Pair, target: Pair, alphas: Sequence[float], miss_costs: Sequence[float], delta: float
) -> dict[str, list[dict[str, Any]]]:
    """Fit on the source's calibration data, apply to the target's evaluation data.

    In-domain rows (fitted on the target's own calibration data) are repeated
    alongside for comparison.
    """
    key = {"source": source.dataset, "source_domain": source.domain}
    calibration = []
    for method in CALIBRATION_METHODS:
        for fitted_on, pair in (("source", source), ("target", target)):
            calibrator = pair.calibrators.get(method)
            if calibrator is None:
                continue
            mapped = calibrator.predict(target.scores)
            calibration.append({
                **target.key, **key, "method": method, "fitted_on": fitted_on,
                "ece": expected_calibration_error(target.labels, mapped),
                "mean_score": sum(mapped) / len(mapped), "base_rate": target.base_rate,
            })
    calibration.append({
        **target.key, **key, "method": "raw", "fitted_on": None,
        "ece": expected_calibration_error(target.labels, target.scores),
        "mean_score": sum(target.scores) / len(target.scores), "base_rate": target.base_rate,
    })

    cost = []
    for miss_cost in miss_costs:
        bayes = 1 / miss_cost
        for fitted_on, pair in (("source", source), ("target", target)):
            platt = pair.calibrators.get("platt")
            if platt is not None:
                cost.append(_cost_row(target, "platt", bayes, miss_cost,
                                      platt.predict(target.scores), **key, fitted_on=fitted_on))
            tuned = best_cost_threshold(pair.cal_labels, pair.cal_scores, miss_cost)
            cost.append(_cost_row(target, "tuned", tuned, miss_cost, **key, fitted_on=fitted_on))
        cost.append(_cost_row(target, "raw", bayes, miss_cost, **key, fitted_on=None))

    risk = []
    for alpha in alphas:
        for fitted_on, pair in (("source", source), ("target", target)):
            rules = _threshold_rules(pair.cal_labels, pair.cal_scores, alpha, "selective", delta)
            for method, threshold in rules.items():
                gate = target.gate_row(threshold, alpha)
                realized = gate["selective_risk"]
                risk.append({
                    **target.key, **key, "risk": "selective", "alpha": alpha,
                    "method": method, "fitted_on": fitted_on, "threshold": threshold,
                    "coverage": gate["coverage"], "realized_risk": realized,
                    "realized_risk_ci_low": gate["selective_risk_ci_low"],
                    "realized_risk_ci_high": gate["selective_risk_ci_high"],
                    "limit_held": True if realized is None else realized <= alpha + 1e-12,
                    "held_rate": gate["selective_held_rate"],
                })
    return {"calibration": calibration, "cost": cost, "risk": risk}


def base_rate_rows(processed_dir: Path, datasets: Sequence[str]) -> list[dict[str, Any]]:
    rows = []
    for dataset in datasets:
        examples = read_jsonl(processed_dir / f"{dataset}.jsonl")
        for partition in ("all", "calibration", "evaluation"):
            members = [e for e in examples if partition == "all" or e["partition"] == partition]
            rows.append({
                "dataset": dataset, "domain": examples[0]["domain"], "partition": partition,
                "n_answers": len(members), "n_questions": len({e["source_id"] for e in members}),
                "n_hallucinated": sum(e["label"] for e in members),
                "base_rate": sum(e["label"] for e in members) / len(members),
            })
    return rows


def _rounded(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    return value


def selective_all(
    *,
    alphas: Sequence[float] = ALPHAS,
    miss_costs: Sequence[float] = MISS_COSTS,
    delta: float = DELTA,
    processed_dir: str | Path = "data/processed",
    predictions_dir: str | Path = "results/predictions",
    metrics_dir: str | Path = "results/metrics",
) -> dict[str, list[dict[str, Any]]]:
    """Run every analysis for every cached detector/dataset pair and save the outputs."""
    processed_dir, predictions_dir = Path(processed_dir), Path(predictions_dir)
    pairs = [
        Pair(detector, dataset, processed_dir, predictions_dir)
        for detector, dataset in discover_runs(processed_dir, predictions_dir)
    ]
    if not pairs:
        raise FileNotFoundError(f"No predictions found under {predictions_dir}")

    tables: dict[str, list[dict[str, Any]]] = {
        "base_rates": base_rate_rows(processed_dir, sorted({p.dataset for p in pairs})),
        "operating_points": [], "aurc": [], "cost": [],
        "transfer_calibration": [], "transfer_cost": [], "transfer_risk": [],
    }
    curves = []
    for pair in pairs:
        tables["operating_points"].extend(operating_rows(pair, alphas, delta))
        tables["aurc"].append(aurc_row(pair))
        tables["cost"].extend(cost_rows(pair, miss_costs))
        curves.append({**pair.key, "base_rate": pair.base_rate,
                       **risk_coverage_curve(pair.labels, pair.scores)})

    by_detector: dict[str, list[Pair]] = {}
    for pair in pairs:
        by_detector.setdefault(pair.detector, []).append(pair)
    for detector_pairs in by_detector.values():
        for source in (p for p in detector_pairs if p.domain == "general"):
            for target in (p for p in detector_pairs if p.domain == "medical"):
                for name, rows in transfer_rows(source, target, alphas, miss_costs, delta).items():
                    tables[f"transfer_{name}"].extend(rows)

    out = Path(metrics_dir) / "selective"
    for name, rows in tables.items():
        if rows:
            write_table(_rounded(rows), out, name)
    (out / "curves.json").write_text(json.dumps(_rounded(curves)) + "\n")
    from .selective_report import markdown

    (out / "summary.md").write_text(markdown(tables, alphas, delta))
    return {**tables, "curves": curves}
