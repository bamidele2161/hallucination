"""Experiment 1 runner: passage-vs-prior analysis from detector scores on the pilot items."""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_hallucinations.evaluation import counterfactual as cf

ITEMS_DEFAULT = Path("data/processed/counterfactual.jsonl")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_items(path: Path):
    meta = {}          # id -> item record (condition, fact_type, source_id, label, ...)
    fact_type_of = {}  # group_id -> fact_type
    for r in read_jsonl(path):
        meta[r["id"]] = r
        fact_type_of[r["source_id"]] = r["fact_type"]
    return meta, fact_type_of


def load_scores(predictions_dir: Path, meta: dict):
    """groups[(detector, group_id)][condition] = score, joined by id."""
    groups: dict[tuple[str, str], dict[str, float]] = {}
    for det_dir in sorted(p for p in predictions_dir.iterdir() if p.is_dir()):
        pred_path = det_dir / "counterfactual.jsonl"
        if not pred_path.exists():
            continue
        for p in read_jsonl(pred_path):
            item = meta.get(p["id"])
            if item is None:
                continue
            key = (det_dir.name, item["source_id"])
            groups.setdefault(key, {})[item["condition"]] = float(p["hallucination_score"])
    return groups


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def per_group_rows(groups, meta, fact_type_of):
    rows = []
    for (det, gid), by_cond in sorted(groups.items()):
        if any(c not in by_cond for c in cf.CONDITIONS):
            continue
        idx = cf.group_indices(by_cond)
        rows.append({
            "detector": det, "group": gid, "fact_type": fact_type_of[gid],
            **{f"s_{c}": round(by_cond[c], 4) for c in cf.CONDITIONS},
            **{k: round(v, 4) for k, v in idx.items()},
        })
    return rows


def make_figures(index_rows, out_dir: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    detectors = sorted({r["detector"] for r in index_rows})
    for metric in ("prior_index", "ground_index"):
        fig, ax = plt.subplots(figsize=(6, 3.4))
        x = range(len(detectors))
        for off, ftype, color in ((-0.2, "strong", "#c1121f"), (0.2, "weak", "#457b9d")):
            vals, los, his = [], [], []
            for det in detectors:
                row = next((r for r in index_rows if r["detector"] == det and r["fact_type"] == ftype), None)
                v = row[metric] if row else 0.0
                lo = row[f"{metric}_ci_low"] if row else 0.0
                hi = row[f"{metric}_ci_high"] if row else 0.0
                vals.append(v); los.append(v - lo); his.append(hi - v)
            ax.bar([xi + off for xi in x], vals, width=0.4, label=f"{ftype}-prior",
                   color=color, yerr=[los, his], capsize=3)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(list(x)); ax.set_xticklabels(detectors, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel(metric)
        ax.set_title(f"{metric}: strong vs weak prior (>0 on strong = prior reliance)"
                     if metric == "prior_index" else f"{metric}: higher = follows the passage")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"{metric}.png", dpi=130)
        plt.close(fig)
    return True


def write_summary(index_rows, out_dir: Path):
    lines = ["# Experiment 1 - passage vs. prior knowledge\n",
             "`prior_index` = score(consistent-false) - score(original). Both are passage-"
             "supported, so a grounded detector gives ~0. A positive value on **strong**-prior "
             "items, alongside ~0 on **weak**-prior items, is the signature of relying on "
             "pretraining knowledge rather than the passage.\n",
             "| detector | fact_type | prior_index [95% CI] | ground_index [95% CI] | n |",
             "|---|---|---|---|---|"]
    for r in index_rows:
        lines.append(
            f"| {r['detector']} | {r['fact_type']} | "
            f"{r['prior_index']} [{r['prior_index_ci_low']}, {r['prior_index_ci_high']}] | "
            f"{r['ground_index']} [{r['ground_index_ci_low']}, {r['ground_index_ci_high']}] | "
            f"{r['n_groups']} |")
    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ITEMS_DEFAULT)
    ap.add_argument("--predictions-dir", type=Path, default=Path("results/predictions"))
    ap.add_argument("--thresholds", type=Path, help="JSON {detector: tau}; default 0.5 each")
    ap.add_argument("--out", type=Path, default=Path("results_exp1"))
    args = ap.parse_args()

    if not args.items.exists():
        ap.error(f"{args.items} not found; run scripts/build_counterfactual_pilot.py first")
    meta, fact_type_of = load_items(args.items)
    if not args.predictions_dir.exists():
        ap.error(f"{args.predictions_dir} not found; run `infer --datasets counterfactual` first")
    groups = load_scores(args.predictions_dir, meta)
    if not groups:
        ap.error("no counterfactual predictions found under --predictions-dir")

    thresholds = {}
    if args.thresholds and args.thresholds.exists():
        thresholds = json.loads(args.thresholds.read_text())

    index_rows = cf.aggregate_indices(groups, fact_type_of)
    verdict_rows = cf.verdict_rates(groups, fact_type_of, thresholds)
    pg_rows = per_group_rows(groups, meta, fact_type_of)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "exp1_indices.csv", index_rows)
    write_csv(args.out / "exp1_verdicts.csv", verdict_rows)
    write_csv(args.out / "exp1_per_group.csv", pg_rows)
    figs = make_figures(index_rows, args.out)
    write_summary(index_rows, args.out)

    detectors = sorted({d for d, _ in groups})
    print(f"Detectors scored: {detectors}")
    print(f"Wrote tables to {args.out.resolve()}  (indices={len(index_rows)}, "
          f"verdicts={len(verdict_rows)}, per_group={len(pg_rows)})")
    print(f"  figures: {'written' if figs else 'skipped (matplotlib not installed)'}")


if __name__ == "__main__":
    main()
