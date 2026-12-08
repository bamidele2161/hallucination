"""Report-ready markdown tables for extension experiment 2 (see pipelines/selective.py)."""

from collections.abc import Sequence
from typing import Any

DETECTOR_ORDER = ["hhem", "lettucedetect", "minicheck", "lynx", "lettucedetect-v1"]
HEADLINE_COSTS = (10, 50)


def _order(values: set[str], order: list[str]) -> list[str]:
    return [v for v in order if v in values] + sorted(values - set(order))


def _pct(value: float | None, digits: int = 0) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _ci(value: float | None, low: float | None, high: float | None, pct: bool = True) -> str:
    fmt = _pct if pct else _num
    if value is None:
        return "n/a"
    return fmt(value) if low is None else f"{fmt(value)} [{fmt(low)}, {fmt(high)}]"


def _table(header: list[str], body: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(cells) + " |" for cells in body])


def markdown(tables: dict[str, list[dict[str, Any]]], alphas: Sequence[float], delta: float) -> str:
    operating, aurc_rows, cost = tables["operating_points"], tables["aurc"], tables["cost"]
    domains = {r["dataset"]: r["domain"] for r in tables["base_rates"]}
    datasets = sorted(domains, key=lambda d: (domains[d] != "general", d))
    detectors = _order({r["detector"] for r in operating}, DETECTOR_ORDER)
    head = [f"{d} ({domains[d]})" for d in datasets]
    parts = ["# Experiment 2: detectors as a safety gate\n",
             ("Gate: approve an answer when its hallucination score is below a threshold; "
             "review the rest. **Selective risk** = share of approved answers that are "
             "hallucinated. **Miss rate** = share of all hallucinations that get approved. "
             "Thresholds are chosen on the calibration partition and tested on the "
             "evaluation partition; brackets are 95% grouped bootstrap intervals.\n")]

    base = [r for r in tables["base_rates"] if r["partition"] == "all"]
    parts.append("## Hallucination base rates\n\n" + _table(
        ["Dataset", "Domain", "Answers", "Questions", "Hallucinated", "Base rate"],
        [[r["dataset"], r["domain"], str(r["n_answers"]), str(r["n_questions"]),
          str(r["n_hallucinated"]), _pct(r["base_rate"], 1)] for r in base],
    ) + "\n")

    index = {(r["detector"], r["dataset"], r["risk"], r["alpha"], r["method"]): r
             for r in operating}
    for risk, name in (("selective", "selective risk"), ("miss", "miss rate")):
        for alpha in alphas:
            perfect = {d: next((r["perfect_coverage"] for r in operating
                                if r["dataset"] == d and r["risk"] == risk
                                and r["alpha"] == alpha), None) for d in datasets}
            body = []
            for detector in detectors:
                cells = [detector]
                for dataset in datasets:
                    r = index.get((detector, dataset, risk, alpha, "achievable"))
                    cells.append("n/a" if r is None else _ci(
                        r["coverage"], r["coverage_ci_low"], r["coverage_ci_high"]))
                body.append(cells)
            body.append(["*perfect detector*"] + [_pct(perfect[d]) for d in datasets])
            parts.append(
                f"## Coverage achievable with {name} <= {_pct(alpha)}\n\n"
                "Best threshold chosen on the evaluation data itself: an upper bound for "
                "this detector, not a usable rule.\n\n" + _table(["Detector"] + head, body) + "\n"
            )

    rule = {"selective": f"Learn-then-Test, delta = {delta}", "miss": "conformal risk control"}
    for risk, name in (("selective", "selective risk"), ("miss", "miss rate")):
        for alpha in alphas:
            body = []
            for detector in detectors:
                for method in ("tuned", "guaranteed"):
                    cells = [detector, method]
                    for dataset in datasets:
                        r = index.get((detector, dataset, risk, alpha, method))
                        if r is None:
                            cells.append("n/a")
                        elif not r["found"]:
                            cells.append("none (approve nothing)")
                        else:
                            mark = "held" if r["limit_held"] else "**broken**"
                            cells.append(f"{_pct(r['coverage'])} approved, "
                                         f"{_pct(r['realized_risk'], 1)} ({mark})")
                    body.append(cells)
            parts.append(
                f"## Held-out check: {name} limit {_pct(alpha)}\n\n"
                f"Thresholds from the calibration partition. *tuned* = empirical best (no "
                f"guarantee); *guaranteed* = {rule[risk]}. Each cell: share approved on the "
                f"evaluation partition, realized {name}, and whether the limit held.\n\n"
                + _table(["Detector", "Rule"] + head, body) + "\n"
            )

    a_index = {(r["detector"], r["dataset"]): r for r in aurc_rows}
    parts.append(
        "## AURC (area under selective-risk/coverage curve, lower is better)\n\n"
        "Gain: 0 = no better than approving in random order, 1 = perfect order.\n\n"
        + _table(["Detector"] + head, [
            [d] + [("n/a" if (r := a_index.get((d, ds))) is None else
                    f"{_ci(r['aurc'], r['aurc_ci_low'], r['aurc_ci_high'], pct=False)}; "
                    f"gain {_num(r['aurc_gain'])}") for ds in datasets]
            for d in detectors
        ] + [["*random / perfect*"] + [
            f"{_num(r['aurc_random'])} / {_num(r['aurc_perfect'])}"
            for ds in datasets if (r := next(x for x in aurc_rows if x["dataset"] == ds))
        ]]) + "\n"
    )

    c_index = {(r["detector"], r["dataset"], r["miss_cost"], r["policy"]): r for r in cost}
    policies = _order({r["policy"] for r in cost},
                      ["raw", "platt", "temperature", "isotonic", "tuned", "achievable"])
    for miss_cost in HEADLINE_COSTS:
        if not any(r["miss_cost"] == miss_cost for r in cost):
            continue
        body = []
        for detector in detectors:
            for policy in policies:
                cells = [detector, policy]
                for dataset in datasets:
                    r = c_index.get((detector, dataset, miss_cost, policy))
                    cells.append("n/a" if r is None else
                                 f"{_num(r['cost'])} (gain {_num(r['cost_gain'])})")
                body.append(cells)
        trivial = {ds: next(r["cost_trivial"] for r in cost
                            if r["dataset"] == ds and r["miss_cost"] == miss_cost)
                   for ds in datasets}
        body.append(["*better trivial policy*", ""] + [_num(trivial[ds]) for ds in datasets])
        parts.append(
            f"## Cost-sensitive gate: a missed hallucination costs {miss_cost} reviews\n\n"
            f"Cost per answer in review units. *raw*, *platt*, *temperature*, *isotonic*: "
            f"approve when the (recalibrated) probability is below 1/{miss_cost}, with no "
            "re-tuning. *tuned*: threshold re-tuned on the calibration partition. "
            "*achievable*: best threshold on the evaluation data (lower bound). Gain: 0 = no "
            "better than reviewing everything or approving everything, 1 = perfect.\n\n"
            + _table(["Detector", "Policy"] + head, body) + "\n"
        )

    medical = [d for d in datasets if domains[d] == "medical"]
    if tables["transfer_calibration"]:
        t_index = {(r["detector"], r["dataset"], r["method"], r["fitted_on"]): r
                   for r in tables["transfer_calibration"]}
        body = []
        for detector in detectors:
            for label, method, fitted in (("raw", "raw", None),
                                          ("Platt fitted on general", "platt", "source"),
                                          ("Platt fitted in-domain", "platt", "target")):
                body.append([detector, label] + [
                    _num(r["ece"]) if (r := t_index.get((detector, ds, method, fitted)))
                    else "n/a" for ds in medical])
        source = tables["transfer_calibration"][0]["source"]
        parts.append(
            f"## Transfer: does a calibrator fitted on {source} work on medical data?\n\n"
            "ECE on each medical evaluation partition (lower is better).\n\n"
            + _table(["Detector", "Scores"] + medical, body) + "\n"
        )

        r_index = {(r["detector"], r["dataset"], r["alpha"], r["method"], r["fitted_on"]): r
                   for r in tables["transfer_risk"]}
        for alpha in alphas:
            body = []
            for detector in detectors:
                for method in ("tuned", "guaranteed"):
                    for fitted, label in (("source", "general"), ("target", "in-domain")):
                        cells = [detector, f"{method}, set on {label}"]
                        for ds in medical:
                            r = r_index.get((detector, ds, alpha, method, fitted))
                            if r is None:
                                cells.append("n/a")
                            elif r["threshold"] is None:
                                cells.append("none")
                            else:
                                mark = "held" if r["limit_held"] else "**broken**"
                                cells.append(f"{_pct(r['coverage'])} approved, "
                                             f"{_pct(r['realized_risk'], 1)} ({mark})")
                        body.append(cells)
            parts.append(
                f"## Transfer: selective-risk limit {_pct(alpha)} set on general data, "
                "applied to medical\n\n"
                + _table(["Detector", "Threshold"] + medical, body) + "\n"
            )

        k_index = {(r["detector"], r["dataset"], r["miss_cost"], r["policy"], r["fitted_on"]): r
                   for r in tables["transfer_cost"]}
        for miss_cost in HEADLINE_COSTS:
            body = []
            for detector in detectors:
                for policy, fitted, label in (("raw", None, "raw, 1/cost"),
                                              ("platt", "source", "Platt (general), 1/cost"),
                                              ("platt", "target", "Platt (in-domain), 1/cost"),
                                              ("tuned", "source", "tuned on general"),
                                              ("tuned", "target", "tuned in-domain")):
                    body.append([detector, label] + [
                        f"{_num(r['cost'])} (gain {_num(r['cost_gain'])})"
                        if (r := k_index.get((detector, ds, miss_cost, policy, fitted)))
                        else "n/a" for ds in medical])
            parts.append(
                f"## Transfer: cost-sensitive gate, miss costs {miss_cost} reviews\n\n"
                + _table(["Detector", "Threshold"] + medical, body) + "\n"
            )
    return "\n".join(parts)
