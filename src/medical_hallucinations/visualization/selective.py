"""Figures for extension experiment 2 (selective prediction), from results/metrics/selective/.

risk_coverage.png  selective risk and miss rate vs coverage, per dataset, every detector,
                   with random and perfect-detector references
cost.png           cost per answer vs the miss/review cost ratio: raw vs Platt-implied vs
                   re-tuned thresholds, per detector and dataset
transfer.png       ECE on medical data: raw, Platt fitted on general data, Platt in-domain

Requires matplotlib (the ``plot`` extra).
"""

import json
from pathlib import Path
from typing import Any

from .comparisons import (
    DETECTOR_COLORS,
    DETECTOR_ORDER,
    EXTRA_COLOR,
    INK,
    MUTED,
    RAW_COLOR,
    SERIES_COLORS,
    _grouped_bars,
    _ordered,
    _style_axis,
)

LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1))]
COST_POLICIES = {  # policy: (label, color, linestyle, marker)
    "raw": ("raw score, approve if < 1/cost", RAW_COLOR, "--", "s"),
    "platt": ("Platt, approve if < 1/cost", SERIES_COLORS[0], "-", "o"),
    "tuned": ("threshold re-tuned on calibration split", SERIES_COLORS[1], "-.", "^"),
    "achievable": ("best possible threshold", SERIES_COLORS[2], ":", None),
}


def _datasets(rows: list[dict[str, Any]]) -> list[str]:
    domains = {r["dataset"]: r["domain"] for r in rows}
    return sorted(domains, key=lambda d: (domains[d] != "general", d))


def plot_selective(
    metrics_dir: str | Path = "results/metrics", figures_dir: str | Path = "results/figures"
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    source = Path(metrics_dir) / "selective"
    curves = json.loads((source / "curves.json").read_text())
    cost = json.loads((source / "cost.json").read_text())
    out = Path(figures_dir) / "selective"
    out.mkdir(parents=True, exist_ok=True)
    datasets = _datasets(curves)
    detectors = _ordered({c["detector"] for c in curves}, DETECTOR_ORDER)
    colors = {d: DETECTOR_COLORS.get(d, EXTRA_COLOR) for d in detectors}
    styles = dict(zip(detectors, LINESTYLES))
    domains = {c["dataset"]: c["domain"] for c in curves}
    paths = []

    # 1. Risk-coverage curves: one y-scale per row, shared across datasets.
    figure, axes = plt.subplots(2, len(datasets), figsize=(3.4 * len(datasets), 6.6),
                                sharex=True, sharey="row", squeeze=False)
    for col, dataset in enumerate(datasets):
        rate = next(c["base_rate"] for c in curves if c["dataset"] == dataset)
        for row, (risk, label) in enumerate((("selective_risk", "Selective risk"),
                                             ("miss_rate", "Miss rate"))):
            axis = axes[row, col]
            for detector in detectors:
                curve = next((c for c in curves if c["detector"] == detector
                              and c["dataset"] == dataset), None)
                if curve is None:
                    continue
                points = [(x, y) for x, y in zip(curve["coverage"], curve[risk]) if y is not None]
                axis.plot(*zip(*points), color=colors[detector], linestyle=styles[detector],
                          linewidth=1.6)
            if risk == "selective_risk":
                axis.plot([0, 1], [rate, rate], color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
                cut = 1 - rate
                axis.plot([0, cut, 1], [0, 0, rate], color=INK, linewidth=0.8)
            else:
                axis.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle=(0, (1, 2)))
                axis.plot([0, 1 - rate, 1], [0, 0, 1], color=INK, linewidth=0.8)
            axis.axhline(0.05, color=MUTED, linewidth=0.8, linestyle="--")
            axis.set_xlim(0, 1)
            axis.set_ylim(0, 0.6 if risk == "selective_risk" else 1)
            _style_axis(axis)
            if row == 0:
                axis.set_title(f"{dataset}\n({domains[dataset]}, base rate {rate:.0%})",
                               loc="left", fontsize=9, color=INK)
            if col == 0:
                axis.set_ylabel(label)
            if row == 1:
                axis.set_xlabel("Coverage (share auto-approved)")
    handles = [Line2D([], [], color=colors[d], linestyle=styles[d], linewidth=1.6, label=d)
               for d in detectors] + [
        Line2D([], [], color=MUTED, linestyle=(0, (1, 2)), linewidth=1, label="random order"),
        Line2D([], [], color=INK, linewidth=0.8, label="perfect detector"),
        Line2D([], [], color=MUTED, linestyle="--", linewidth=0.8, label="5% limit"),
    ]
    figure.legend(handles=handles, fontsize=8, frameon=False, loc="lower center",
                  ncol=len(handles))
    figure.suptitle("Risk of auto-approving the lowest-scored answers (evaluation partition)",
                    x=0.01, ha="left", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.05, 1, 1))
    paths.append(out / "risk_coverage.png")
    figure.savefig(paths[-1], dpi=150)
    plt.close(figure)

    # 2. Cost vs cost ratio. One y-scale everywhere; values above the top are drawn at the edge.
    top = 1.6
    figure, axes = plt.subplots(len(detectors), len(datasets),
                                figsize=(3.2 * len(datasets), 2.3 * len(detectors)),
                                sharex=True, sharey=True, squeeze=False)
    for r, detector in enumerate(detectors):
        for c, dataset in enumerate(datasets):
            axis = axes[r, c]
            for policy, (label, color, style, marker) in COST_POLICIES.items():
                points = sorted((x["miss_cost"], x["cost"]) for x in cost
                                if x["detector"] == detector and x["dataset"] == dataset
                                and x["policy"] == policy)
                if not points:
                    continue
                xs, ys = zip(*points)
                axis.plot(xs, [min(y, top) for y in ys], color=color, linestyle=style,
                          linewidth=1.4, marker=marker, markersize=3.5)
                over = [(x, top) for x, y in points if y > top]
                if over:
                    axis.plot(*zip(*over), linestyle="none", marker="^", markersize=6,
                              color=color, clip_on=False)
            axis.axhline(1, color=MUTED, linewidth=0.8, linestyle=(0, (1, 2)))
            axis.set_xscale("log")
            axis.set_ylim(0, top)
            _style_axis(axis)
            if r == 0:
                axis.set_title(f"{dataset} ({domains[dataset]})", loc="left", fontsize=9,
                               color=INK)
            if c == 0:
                axis.set_ylabel(f"{detector}\ncost / answer", fontsize=8)
            if r == len(detectors) - 1:
                axis.set_xlabel("Miss cost (in reviews)")
    handles = [Line2D([], [], color=color, linestyle=style, marker=marker, markersize=3.5,
                      linewidth=1.4, label=label)
               for label, color, style, marker in COST_POLICIES.values()] + [
        Line2D([], [], color=MUTED, linestyle=(0, (1, 2)), linewidth=0.8,
               label="review everything (cost 1)"),
        Line2D([], [], color=MUTED, linestyle="none", marker="^", label=f"above {top}"),
    ]
    figure.legend(handles=handles, fontsize=8, frameon=False, loc="lower center", ncol=3)
    figure.suptitle("Cost-sensitive gate: cost per answer in review units (lower is better)",
                    x=0.01, ha="left", fontsize=11, color=INK)
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    paths.append(out / "cost.png")
    figure.savefig(paths[-1], dpi=150)
    plt.close(figure)

    # 3. Calibration transfer, general -> medical.
    transfer_path = source / "transfer_calibration.json"
    if transfer_path.exists():
        transfer = json.loads(transfer_path.read_text())
        series = {("raw", None): "raw", ("platt", "source"): "Platt fitted on general",
                  ("platt", "target"): "Platt fitted in-domain"}
        rows = [{**r, "scores": series[(r["method"], r["fitted_on"])]}
                for r in transfer if (r["method"], r["fitted_on"]) in series]
        names = list(series.values())
        scheme = dict(zip(names, [RAW_COLOR, SERIES_COLORS[1], SERIES_COLORS[0]]))
        medical = _datasets(rows)
        figure, axes = plt.subplots(len(detectors), 1, figsize=(8, 2.6 * len(detectors)),
                                    sharex=True, sharey=True, squeeze=False)
        for axis, detector in zip(axes[:, 0], detectors):
            handles = _grouped_bars(axis, [r for r in rows if r["detector"] == detector],
                                    medical, names, "scores", "ece", colors=scheme)
            axis.set_title(f"{detector}: ECE on medical data (lower is better)", loc="left",
                           fontsize=10, color=INK)
            axis.set_ylabel("ECE")
            axis.set_ylim(bottom=0)
        axes[0, 0].legend(handles=handles, fontsize=8, frameon=False, loc="upper left",
                          bbox_to_anchor=(1.0, 1.0))
        figure.tight_layout()
        paths.append(out / "transfer.png")
        figure.savefig(paths[-1], dpi=150)
        plt.close(figure)
    return paths
