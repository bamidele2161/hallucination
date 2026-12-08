"""Selective prediction: a detector used as a safety gate (extension experiment 2).

The gate auto-approves an answer when its hallucination score is **strictly
below** a threshold ``t`` and sends every other answer to human review. For a
set of answers:

    coverage        = approved / all answers
    selective risk  = hallucinated approved / approved
                      ("of the answers let through, how many are hallucinated")
    miss rate       = hallucinated approved / all hallucinated
                      ("of the hallucinations, how many slip through")

The two risks differ with the base rate: at a 50% hallucination rate, a 5%
selective risk is much harder to reach than a 5% miss rate.

Threshold rules, all applied unchanged to held-out answers:

- ``best_threshold``: the largest-coverage threshold whose empirical risk is at
  most alpha on the given answers (no guarantee on new answers).
- ``crc_miss_threshold``: conformal risk control (Angelopoulos et al., 2024)
  for the miss rate; guarantees E[miss rate] <= alpha on a new answer.
- ``ltt_selective_threshold``: Learn-then-Test (Angelopoulos et al., 2021)
  for the selective risk, a binomial test per threshold on a fixed grid with a
  Bonferroni correction; with probability >= 1 - delta the approved answers'
  hallucination rate is at most alpha.

Both guarantees assume exchangeable answers. Several answers to the same
question are correlated, so the guarantees are approximate for datasets with
more than one answer per question.

The cost rule weighs a missed hallucination (cost ``miss_cost``) against one
review (cost 1): with calibrated probabilities p, approving is cheaper exactly
when p * miss_cost < 1, so the Bayes threshold is t = 1 / miss_cost.

Needs numpy.
"""

from collections.abc import Sequence
from math import exp, lgamma, log

import numpy as np

# A threshold above every score in [0, 1]: approve everything.
ACCEPT_ALL = float(np.nextafter(1.0, 2.0))
RISKS = ("selective", "miss")
# Fixed, data-independent Learn-then-Test grid: 57 thresholds evenly spaced in log-odds.
LTT_GRID = tuple(float(1 / (1 + np.exp(-x))) for x in np.linspace(-14, 14, 57))


def _arrays(labels: Sequence[int], scores: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if y.shape != s.shape or y.ndim != 1 or len(y) == 0:
        raise ValueError("labels and scores must be equally long, nonempty sequences")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must contain only 0 or 1")
    return y, s


def candidate_thresholds(scores: Sequence[float]) -> np.ndarray:
    """Every distinct score (approve all strictly below it) and ACCEPT_ALL, ascending.

    The smallest candidate approves nothing.
    """
    return np.append(np.unique(np.asarray(scores, dtype=float)), ACCEPT_ALL)


def approval_counts(
    labels: Sequence[int], scores: Sequence[float], thresholds: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    """(approved, approved hallucinated) at each threshold, by sorted search."""
    y, s = _arrays(labels, scores)
    t = np.asarray(thresholds, dtype=float)
    approved = np.searchsorted(np.sort(s), t, side="left")
    approved_bad = np.searchsorted(np.sort(s[y == 1]), t, side="left")
    return approved, approved_bad


def _risk(
    risk: str, approved: np.ndarray, approved_bad: np.ndarray, n_bad: int
) -> np.ndarray:
    """Risk per threshold; NaN where undefined (nothing approved, or no hallucinations)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        if risk == "selective":
            return np.where(approved > 0, approved_bad / np.maximum(approved, 1), np.nan)
        if risk == "miss":
            return np.full(approved.shape, np.nan) if n_bad == 0 else approved_bad / n_bad
    raise ValueError(f"risk must be one of {RISKS}, got {risk!r}")


def gate_stats(
    labels: Sequence[int], scores: Sequence[float], threshold: float | None
) -> dict[str, float | int | None]:
    """Coverage and both risks when approving scores below ``threshold``.

    ``threshold=None`` approves nothing. Undefined risks are None.
    """
    y, s = _arrays(labels, scores)
    approve = s < threshold if threshold is not None else np.zeros(len(s), dtype=bool)
    approved, approved_bad, n_bad = int(approve.sum()), int(y[approve].sum()), int(y.sum())
    return {
        "n": len(y),
        "n_hallucinated": n_bad,
        "approved": approved,
        "approved_hallucinated": approved_bad,
        "coverage": approved / len(y),
        "selective_risk": approved_bad / approved if approved else None,
        "miss_rate": approved_bad / n_bad if n_bad else None,
    }


def risk_coverage_curve(
    labels: Sequence[int], scores: Sequence[float]
) -> dict[str, list[float | None]]:
    """Coverage and both risks at every candidate threshold (ascending)."""
    y, s = _arrays(labels, scores)
    thresholds = candidate_thresholds(s)
    approved, approved_bad = approval_counts(y, s, thresholds)
    n_bad = int(y.sum())

    def listed(values: np.ndarray) -> list[float | None]:
        return [None if np.isnan(v) else float(v) for v in values]

    return {
        "threshold": [float(t) for t in thresholds],
        "coverage": [float(a) / len(y) for a in approved],
        "selective_risk": listed(_risk("selective", approved, approved_bad, n_bad)),
        "miss_rate": listed(_risk("miss", approved, approved_bad, n_bad)),
    }


def best_threshold(
    labels: Sequence[int], scores: Sequence[float], alpha: float, risk: str
) -> float | None:
    """Largest-coverage threshold with empirical risk <= alpha; None if none approves anything."""
    y, s = _arrays(labels, scores)
    thresholds = candidate_thresholds(s)
    approved, approved_bad = approval_counts(y, s, thresholds)
    values = _risk(risk, approved, approved_bad, int(y.sum()))
    feasible = (approved > 0) & (values <= alpha + 1e-12)
    if not feasible.any():
        return None
    return float(thresholds[np.flatnonzero(feasible)[-1]])  # Coverage grows with t.


def crc_miss_threshold(
    labels: Sequence[int], scores: Sequence[float], alpha: float
) -> float | None:
    """Conformal risk control for the miss rate; None when alpha is unreachable.

    The loss of a hallucinated calibration answer is 1 if approved. CRC picks
    the largest t with (k(t) + 1) / (n_bad + 1) <= alpha, where k(t) counts
    approved hallucinations: so at most floor(alpha * (n_bad + 1)) - 1 of them.
    Then E[P(a new hallucination is approved)] <= alpha.
    """
    y, s = _arrays(labels, scores)
    bad = np.sort(s[y == 1])
    allowed = int(np.floor(alpha * (len(bad) + 1) + 1e-9)) - 1
    if allowed < 0:
        return None
    if allowed >= len(bad):
        return ACCEPT_ALL
    return float(bad[allowed])  # Approves exactly the `allowed` hallucinations below it.


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(Binomial(n, p) <= k)."""
    if k >= n:
        return 1.0
    if k < 0:
        return 0.0
    log_p, log_q = log(p), log(1 - p)
    return min(1.0, sum(
        exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log_p + (n - i) * log_q)
        for i in range(k + 1)
    ))


def ltt_selective_threshold(
    labels: Sequence[int],
    scores: Sequence[float],
    alpha: float,
    delta: float = 0.1,
    grid: Sequence[float] = LTT_GRID,
) -> float | None:
    """Learn-then-Test threshold for the selective risk; None when no threshold passes.

    For each grid threshold, H0: "selective risk > alpha" is rejected when
    P(Binomial(approved, alpha) <= approved hallucinated) <= delta / len(grid).
    The largest rejected threshold is returned; Bonferroni keeps the chance
    that any returned threshold is unsafe below delta.
    """
    y, s = _arrays(labels, scores)
    approved, approved_bad = approval_counts(y, s, grid)
    level = delta / len(grid)
    passing = [
        t for t, n, k in zip(grid, approved, approved_bad)
        if n > 0 and binomial_cdf(int(k), int(n), alpha) <= level
    ]
    return max(passing) if passing else None


def perfect_coverage(base_rate: float, alpha: float, risk: str) -> float:
    """Coverage of a perfect detector at risk alpha (approve all faithful, then some bad)."""
    if risk == "selective":
        return min(1.0, (1 - base_rate) / (1 - alpha))
    if risk == "miss":
        return (1 - base_rate) + alpha * base_rate
    raise ValueError(f"risk must be one of {RISKS}, got {risk!r}")


def aurc(labels: Sequence[int], scores: Sequence[float]) -> float:
    """Area under the selective-risk vs coverage curve (lower is better).

    Mean selective risk over coverages 1/n, ..., 1, approving lowest scores
    first; tied scores enter together and share their block's risk.
    """
    y, s = _arrays(labels, scores)
    order = np.argsort(s, kind="stable")
    sorted_scores, sorted_labels = s[order], y[order]
    risk_at = np.cumsum(sorted_labels) / np.arange(1, len(y) + 1)
    # Each position takes the risk at the end of its tie block.
    block_end = np.searchsorted(sorted_scores, sorted_scores, side="right") - 1
    return float(risk_at[block_end].mean())


def perfect_aurc(labels: Sequence[int]) -> float:
    """AURC of a perfect ranking (all faithful answers first)."""
    y = np.sort(np.asarray(labels, dtype=int))
    return float((np.cumsum(y) / np.arange(1, len(y) + 1)).mean())


def expected_cost(
    labels: Sequence[int], scores: Sequence[float], threshold: float | None, miss_cost: float
) -> float:
    """Mean cost per answer, in review units: 1 per review, miss_cost per approved hallucination."""
    stats = gate_stats(labels, scores, threshold)
    reviewed = stats["n"] - stats["approved"]
    return (reviewed + miss_cost * stats["approved_hallucinated"]) / stats["n"]


def best_cost_threshold(
    labels: Sequence[int], scores: Sequence[float], miss_cost: float
) -> float:
    """Threshold with the lowest empirical cost; ties keep the most conservative one."""
    y, s = _arrays(labels, scores)
    thresholds = candidate_thresholds(s)
    approved, approved_bad = approval_counts(y, s, thresholds)
    costs = (len(y) - approved) + miss_cost * approved_bad
    return float(thresholds[int(np.argmin(costs))])


class GroupBootstrap:
    """Grouped bootstrap over a fixed set of answers, shared by every statistic.

    Whole source groups are drawn with replacement (answers to one question
    are correlated), stored as one weight per answer per resample, so each
    statistic is a weighted sum. Intervals are percentile intervals; resamples
    where a statistic is undefined are skipped.
    """

    def __init__(
        self, groups: Sequence[str], n_resamples: int = 1000, seed: int = 42
    ) -> None:
        _, index = np.unique(np.asarray(groups), return_inverse=True)
        n_groups = int(index.max()) + 1
        rng = np.random.default_rng(seed)
        draws = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=n_resamples)
        self.weights = draws[:, index].astype(float)  # (resamples, answers)

    @staticmethod
    def interval(
        values: np.ndarray, confidence: float = 0.95
    ) -> tuple[float | None, float | None]:
        values = values[~np.isnan(values)]
        if len(values) == 0:
            return None, None
        tail = 100 * (1 - confidence) / 2
        low, high = np.percentile(values, [tail, 100 - tail])
        return float(low), float(high)

    def gate(
        self,
        labels: Sequence[int],
        scores: Sequence[float],
        threshold: float | None,
        alpha: float | None = None,
    ) -> dict[str, float | None]:
        """Intervals for coverage and both risks at a fixed threshold.

        With ``alpha``, also the share of resamples where each risk stays <= alpha.
        """
        y, s = _arrays(labels, scores)
        approve = s < threshold if threshold is not None else np.zeros(len(s), dtype=bool)
        w = self.weights
        total = w.sum(axis=1)
        approved = w[:, approve].sum(axis=1)
        approved_bad = w[:, approve & (y == 1)].sum(axis=1)
        n_bad = w[:, y == 1].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            values = {
                "coverage": approved / total,
                "selective_risk": np.where(approved > 0, approved_bad / approved, np.nan),
                "miss_rate": np.where(n_bad > 0, approved_bad / n_bad, np.nan),
            }
        out: dict[str, float | None] = {}
        for name, value in values.items():
            out[f"{name}_ci_low"], out[f"{name}_ci_high"] = self.interval(value)
        if alpha is not None:
            # Approving nothing never breaks the limit.
            selective = np.where(approved > 0, values["selective_risk"], 0.0)
            out["selective_held_rate"] = float((selective <= alpha + 1e-12).mean())
            miss = values["miss_rate"]
            out["miss_held_rate"] = float((miss[~np.isnan(miss)] <= alpha + 1e-12).mean())
        return out

    def cost(
        self,
        labels: Sequence[int],
        scores: Sequence[float],
        threshold: float | None,
        miss_cost: float,
    ) -> tuple[float | None, float | None]:
        y, s = _arrays(labels, scores)
        approve = s < threshold if threshold is not None else np.zeros(len(s), dtype=bool)
        w = self.weights
        cost = (w[:, ~approve].sum(axis=1) + miss_cost * w[:, approve & (y == 1)].sum(axis=1))
        return self.interval(cost / w.sum(axis=1))

    def achievable_coverage(
        self, labels: Sequence[int], scores: Sequence[float], alpha: float, risk: str
    ) -> tuple[float | None, float | None]:
        """Interval for the best coverage at risk <= alpha, re-optimized in each resample."""
        y, s = _arrays(labels, scores)
        order = np.argsort(s, kind="stable")
        sorted_scores = s[order]
        # Last index of each tie block: thresholds can only fall between blocks.
        ends = np.flatnonzero(np.append(sorted_scores[1:] != sorted_scores[:-1], True))
        w = self.weights[:, order]
        approved = np.cumsum(w, axis=1)[:, ends]
        approved_bad = np.cumsum(w * y[order], axis=1)[:, ends]
        total = approved[:, -1:]
        n_bad = approved_bad[:, -1:]
        with np.errstate(divide="ignore", invalid="ignore"):
            if risk == "selective":
                values = np.where(approved > 0, approved_bad / approved, np.inf)
            else:
                values = np.where(n_bad > 0, approved_bad / n_bad, np.inf)
        coverage = np.where(values <= alpha + 1e-12, approved / total, 0.0)
        return self.interval(coverage.max(axis=1))

    def aurc(
        self, labels: Sequence[int], scores: Sequence[float]
    ) -> tuple[float | None, float | None]:
        """Interval for AURC (weighted mean risk over the approval order)."""
        y, s = _arrays(labels, scores)
        order = np.argsort(s, kind="stable")
        sorted_scores = s[order]
        block_end = np.searchsorted(sorted_scores, sorted_scores, side="right") - 1
        w = self.weights[:, order]
        approved = np.cumsum(w, axis=1)
        approved_bad = np.cumsum(w * y[order], axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            risk = np.where(approved > 0, approved_bad / approved, 0.0)[:, block_end]
        return self.interval((w * risk).sum(axis=1) / w.sum(axis=1))
