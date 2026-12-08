"""Selective prediction (extension experiment 2): gate statistics, threshold rules, pipeline."""
import json
import tempfile
import unittest
from importlib.util import find_spec
from math import comb
from pathlib import Path

import numpy as np

from medical_hallucinations.datasets.base import write_jsonl
from medical_hallucinations.detectors.base import Detector
from medical_hallucinations.evaluation.selective import (
    ACCEPT_ALL,
    GroupBootstrap,
    aurc,
    best_cost_threshold,
    best_threshold,
    binomial_cdf,
    crc_miss_threshold,
    expected_cost,
    gate_stats,
    ltt_selective_threshold,
    perfect_aurc,
    perfect_coverage,
    risk_coverage_curve,
)
from medical_hallucinations.pipelines.inference import predictions_path, run_inference
from medical_hallucinations.pipelines.selective import selective_all

LABELS = [0, 0, 1, 0, 1, 1]
SCORES = [0.1, 0.2, 0.3, 0.4, 0.8, 0.9]


class GateTests(unittest.TestCase):
    def test_gate_stats_approves_strictly_below_threshold(self):
        stats = gate_stats(LABELS, SCORES, 0.4)  # Approves 0.1, 0.2, 0.3.
        self.assertEqual(stats["approved"], 3)
        self.assertAlmostEqual(stats["coverage"], 0.5)
        self.assertAlmostEqual(stats["selective_risk"], 1 / 3)
        self.assertAlmostEqual(stats["miss_rate"], 1 / 3)
        nothing = gate_stats(LABELS, SCORES, None)
        self.assertEqual(nothing["coverage"], 0)
        self.assertIsNone(nothing["selective_risk"])
        self.assertEqual(gate_stats(LABELS, SCORES, ACCEPT_ALL)["coverage"], 1)

    def test_curve_matches_gate_stats(self):
        curve = risk_coverage_curve(LABELS, SCORES)
        self.assertEqual(curve["coverage"][0], 0)  # Smallest candidate approves nothing.
        self.assertEqual(curve["coverage"][-1], 1)
        for t, coverage, risk in zip(curve["threshold"], curve["coverage"],
                                     curve["selective_risk"]):
            stats = gate_stats(LABELS, SCORES, t)
            self.assertAlmostEqual(coverage, stats["coverage"])
            self.assertEqual(risk, stats["selective_risk"])

    def test_best_threshold_maximizes_coverage_within_limit(self):
        self.assertEqual(best_threshold(LABELS, SCORES, 0.0, "selective"), 0.3)
        self.assertEqual(best_threshold(LABELS, SCORES, 0.34, "selective"), 0.8)  # 1 of 4.
        self.assertEqual(best_threshold(LABELS, SCORES, 0.0, "miss"), 0.3)
        self.assertIsNone(best_threshold([1, 1], [0.1, 0.2], 0.0, "selective"))

    def test_perfect_coverage(self):
        self.assertAlmostEqual(perfect_coverage(0.5, 0.0, "selective"), 0.5)
        self.assertAlmostEqual(perfect_coverage(0.5, 0.5, "selective"), 1.0)
        self.assertAlmostEqual(perfect_coverage(0.5, 0.1, "miss"), 0.55)


class GuaranteeTests(unittest.TestCase):
    def test_crc_allows_floor_alpha_n_plus_1_minus_1_misses(self):
        labels = [1] * 10 + [0] * 10
        scores = [i / 100 for i in range(10, 20)] + [i / 100 for i in range(10)]
        threshold = crc_miss_threshold(labels, scores, 0.2)  # floor(0.2 * 11) - 1 = 1.
        self.assertEqual(gate_stats(labels, scores, threshold)["approved_hallucinated"], 1)
        self.assertIsNone(crc_miss_threshold(labels, scores, 0.05))  # 1 / 11 > 0.05.

    def test_crc_controls_expected_miss_rate(self):
        rng = np.random.default_rng(0)

        def draw(n):
            y = (rng.random(n) < 0.3).astype(int)
            return y, 1 / (1 + np.exp(-(rng.normal(0, 1.5, n) + 2 * y - 1.5)))

        misses = []
        for _ in range(100):
            threshold = crc_miss_threshold(*draw(300), 0.1)
            test_y, test_s = draw(5000)
            misses.append(gate_stats(test_y, test_s, threshold)["miss_rate"])
        self.assertLessEqual(np.mean(misses), 0.11)

    def test_binomial_cdf(self):
        n, p = 12, 0.3
        for k in (0, 3, 11):
            expected = sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
            self.assertAlmostEqual(binomial_cdf(k, n, p), expected)
        self.assertEqual(binomial_cdf(n, n, p), 1.0)

    def test_ltt_needs_enough_clean_approvals(self):
        clean = [0] * 500 + [1] * 100
        scores = [0.01] * 500 + [0.99] * 100
        threshold = ltt_selective_threshold(clean, scores, 0.05)
        self.assertIsNotNone(threshold)
        self.assertEqual(gate_stats(clean, scores, threshold)["approved_hallucinated"], 0)
        self.assertIsNone(ltt_selective_threshold(clean[:20] + clean[-5:],
                                                  scores[:20] + scores[-5:], 0.05))


class RankingAndCostTests(unittest.TestCase):
    def test_aurc(self):
        self.assertAlmostEqual(aurc(LABELS, SCORES), np.mean([0, 0, 1 / 3, 1 / 4, 2 / 5, 1 / 2]))
        self.assertAlmostEqual(aurc([0, 1], [0.1, 0.9]), perfect_aurc([0, 1]))
        self.assertAlmostEqual(aurc([0, 1], [0.5, 0.5]), 0.5)  # A tie enters as one block.

    def test_cost(self):
        # Approve 0.1, 0.2, 0.3: one approved hallucination at cost 10, three reviews.
        self.assertAlmostEqual(expected_cost(LABELS, SCORES, 0.4, 10), (3 + 10) / 6)
        self.assertAlmostEqual(expected_cost(LABELS, SCORES, None, 10), 1.0)
        self.assertEqual(best_cost_threshold(LABELS, SCORES, 100), 0.3)


class BootstrapTests(unittest.TestCase):
    def test_intervals_bracket_point_estimates(self):
        rng = np.random.default_rng(1)
        labels = list((rng.random(400) < 0.3).astype(int))
        scores = list(np.clip(rng.normal(0.3, 0.2, 400) + 0.3 * np.array(labels), 0, 1))
        groups = [str(i // 2) for i in range(400)]
        boot = GroupBootstrap(groups, n_resamples=300)
        stats = gate_stats(labels, scores, 0.4)
        intervals = boot.gate(labels, scores, 0.4, alpha=0.2)
        self.assertLessEqual(intervals["coverage_ci_low"], stats["coverage"])
        self.assertGreaterEqual(intervals["coverage_ci_high"], stats["coverage"])
        self.assertTrue(0 <= intervals["selective_held_rate"] <= 1)
        low, high = boot.aurc(labels, scores)
        self.assertLessEqual(low, aurc(labels, scores))
        self.assertGreaterEqual(high, aurc(labels, scores))
        low, high = boot.achievable_coverage(labels, scores, 0.1, "selective")
        best = gate_stats(labels, scores, best_threshold(labels, scores, 0.1, "selective"))
        self.assertLessEqual(low, best["coverage"] + 1e-9)


class FakeDetector(Detector):
    name = "fake"
    revision = "v1"

    def score_batch(self, batch):
        return [min(1.0, 0.25 + 0.35 * e["label"] + int(e["source_id"]) * 7 % 11 / 25)
                for e in batch]


def toy_dataset(name, domain, n_sources, rate):
    examples = []
    for source in range(n_sources):
        for k in range(2):
            label = int((source * 2 + k) % int(1 / rate) == 0)
            examples.append({
                "id": f"{name}:{source}:{k}", "source_id": str(source), "dataset": name,
                "domain": domain, "question": "Q?", "passage": "P.", "answer": f"A{k}.",
                "label": label, "split": "test",
                "partition": "calibration" if source % 5 == 0 else "evaluation",
            })
    return examples


class SelectivePipelineTests(unittest.TestCase):
    def test_writes_every_table_and_transfer(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, domain, rate in (("gen", "general", 0.25), ("med", "medical", 0.5)):
                examples = toy_dataset(name, domain, 60, rate)
                write_jsonl(root / "processed" / f"{name}.jsonl", examples)
                run_inference(FakeDetector(), examples,
                              predictions_path(root / "predictions", "fake", name), progress=False)
            tables = selective_all(
                alphas=(0.05, 0.2), miss_costs=(5, 10, 50), processed_dir=root / "processed",
                predictions_dir=root / "predictions", metrics_dir=root / "metrics",
            )
            out = root / "metrics" / "selective"
            for name in ("operating_points", "aurc", "cost", "base_rates",
                         "transfer_calibration", "transfer_cost", "transfer_risk"):
                self.assertTrue((out / f"{name}.csv").exists(), name)
            # 2 datasets x 2 risks x 2 alphas x 3 rules.
            self.assertEqual(len(tables["operating_points"]), 24)
            self.assertTrue(all(r["dataset"] == "med" for r in tables["transfer_risk"]))
            self.assertIn("## Transfer", (out / "summary.md").read_text())
            self.assertEqual(len(json.loads((out / "curves.json").read_text())), 2)

            # Thresholds use calibration labels only: flipping evaluation labels changes none.
            before = {(r["dataset"], r["risk"], r["alpha"], r["method"]): r["threshold"]
                      for r in tables["operating_points"] if r["method"] != "achievable"}
            for name in ("gen", "med"):
                path = root / "processed" / f"{name}.jsonl"
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                write_jsonl(path, [{**r, "label": 1 - r["label"]}
                                   if r["partition"] == "evaluation" else r for r in rows])
            flipped = selective_all(
                alphas=(0.05, 0.2), miss_costs=(5,), processed_dir=root / "processed",
                predictions_dir=root / "predictions", metrics_dir=root / "metrics2",
            )
            after = {(r["dataset"], r["risk"], r["alpha"], r["method"]): r["threshold"]
                     for r in flipped["operating_points"] if r["method"] != "achievable"}
            self.assertEqual(before, after)

            if find_spec("matplotlib"):
                from medical_hallucinations.visualization.selective import plot_selective

                paths = plot_selective(metrics_dir=root / "metrics", figures_dir=root / "figures")
                self.assertEqual(len(paths), 3)


if __name__ == "__main__":
    unittest.main()
