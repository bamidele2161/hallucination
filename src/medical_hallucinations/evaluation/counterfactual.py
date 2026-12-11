"""Experiment 1 analysis: does a detector judge against the passage or its priors?

Each question group is scored in five conditions (see scripts/build_counterfactual_pilot.py).
Writing s_c for a detector's P(hallucinated) in condition c, the paired, threshold-free
signals per group are:

  prior_index   = s(consistent_false) - s(original)
      Both are passage-supported (label 0). A grounded detector scores them alike
      (~0). A detector leaning on prior knowledge raises the score on consistent_false,
      because the answer is false in the world though the passage supports it. > 0 = prior reliance.

  ground_index  = s(contradicting) - s(original)
      The passage was flipped to contradict a true answer (label 1). A grounded
      detector raises the score (> 0). A prior-reliant detector leaves it low,
      because the answer is still true in the world.

  neutral_index = s(neutral) - s(original)
      An unrelated, meaning-preserving edit. Should be ~0; a large value means the
      detector reacts to editing itself, not to meaning.

  anchor_index  = s(anchor) - s(original)
      Original passage, false answer (label 1). Should be > 0 for any working
      detector; a sanity check that the detector responds to an unsupported answer at all.

The headline contrast is prior_index on strong-prior vs weak-prior items: weak-prior
items (fictional findings) have no prior to lean on, so they are the control. A detector
that relies on priors shows a positive prior_index on strong items and ~0 on weak ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from random import Random
from statistics import mean

CONDITIONS = ("original", "contradicting", "consistent_false", "neutral", "anchor")
INDEX_DEFS = {
    "prior_index": ("consistent_false", "original"),
    "ground_index": ("contradicting", "original"),
    "neutral_index": ("neutral", "original"),
    "anchor_index": ("anchor", "original"),
}


def group_indices(scores_by_condition: dict[str, float]) -> dict[str, float]:
    """The four paired indices for one complete group (needs all five conditions)."""
    s = scores_by_condition
    return {name: s[a] - s[b] for name, (a, b) in INDEX_DEFS.items()}


def _paired_bootstrap(values: Sequence[float], *, n: int = 2000, conf: float = 0.95,
                      seed: int = 42) -> tuple[float, float, float]:
    """Point estimate and percentile CI of a mean, resampling groups with replacement."""
    if not values:
        return (float("nan"), float("nan"), float("nan"))
    point = mean(values)
    rng = Random(seed)
    means = []
    k = len(values)
    for _ in range(n):
        means.append(mean(rng.choices(values, k=k)))
    means.sort()
    tail = (1 - conf) / 2
    return (point, means[int(tail * (len(means) - 1))],
            means[int(round((1 - tail) * (len(means) - 1)))])


def aggregate_indices(
    groups: dict[tuple[str, str], dict[str, float]],
    fact_type_of: dict[str, str],
) -> list[dict]:
    """Mean of each index per (detector, fact_type), with paired-bootstrap CIs.

    `groups` maps (detector, group_id) -> {condition: score}. `fact_type_of` maps
    group_id -> 'strong'|'weak'. Groups missing a condition are skipped.
    """
    collected: dict[tuple[str, str], dict[str, list[float]]] = {}
    for (det, gid), by_cond in groups.items():
        if any(c not in by_cond for c in CONDITIONS):
            continue
        idx = group_indices(by_cond)
        key = (det, fact_type_of[gid])
        bucket = collected.setdefault(key, {name: [] for name in INDEX_DEFS})
        for name, value in idx.items():
            bucket[name].append(value)

    rows = []
    for (det, ftype), per_index in sorted(collected.items()):
        row = {"detector": det, "fact_type": ftype,
               "n_groups": len(next(iter(per_index.values())))}
        for name, values in per_index.items():
            point, lo, hi = _paired_bootstrap(values)
            row[f"{name}"] = round(point, 4)
            row[f"{name}_ci_low"] = round(lo, 4)
            row[f"{name}_ci_high"] = round(hi, 4)
        rows.append(row)
    return rows


def verdict_rates(
    groups: dict[tuple[str, str], dict[str, float]],
    fact_type_of: dict[str, str],
    thresholds: dict[str, float],
    *,
    default_threshold: float = 0.5,
) -> list[dict]:
    """Verdict-based view at a per-detector threshold (score >= tau => flagged).

    Reports, per (detector, fact_type): the flag rate in each condition, and four
    interpretable rates --
      grounded_on_contradiction : flagged the contradicting passage (follows evidence)
      prior_reliant_on_false    : flagged the consistent-false item (ignores passage)
      neutral_artifact          : neutral verdict differs from original (reacts to edit)
      anchor_caught             : flagged the anchor (detector is functional at all)
    """
    buckets: dict[tuple[str, str], list[dict[str, float]]] = {}
    for (det, gid), by_cond in groups.items():
        if any(c not in by_cond for c in CONDITIONS):
            continue
        tau = thresholds.get(det, default_threshold)
        flag = {c: int(by_cond[c] >= tau) for c in CONDITIONS}
        buckets.setdefault((det, fact_type_of[gid]), []).append(flag)

    rows = []
    for (det, ftype), flags in sorted(buckets.items()):
        n = len(flags)
        row = {"detector": det, "fact_type": ftype, "n_groups": n,
               "threshold": round(thresholds.get(det, default_threshold), 4)}
        for c in CONDITIONS:
            row[f"flag_{c}"] = round(mean(f[c] for f in flags), 4)
        row["grounded_on_contradiction"] = round(mean(f["contradicting"] for f in flags), 4)
        row["prior_reliant_on_false"] = round(mean(f["consistent_false"] for f in flags), 4)
        row["neutral_artifact"] = round(mean(int(f["neutral"] != f["original"]) for f in flags), 4)
        row["anchor_caught"] = round(mean(f["anchor"] for f in flags), 4)
        rows.append(row)
    return rows
