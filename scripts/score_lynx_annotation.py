"""Score the Lynx reasoning annotation: Cohen's kappa + reliance breakdown.

Reads two coders' labels and the (held-aside) key, reports inter-annotator agreement,
and breaks down the reliance labels by item type. Reproducible from the committed files.

    python scripts/score_lynx_annotation.py \
        --coder1 results_exp1/annotation/lynx_annotation_coder1.csv \
        --coder2 results_exp1/annotation/lynx_annotation_coder2.csv \
        --key    results_exp1/annotation/lynx_annotation.key.csv \
        --out    results_exp1/annotation/lynx_annotation_scored.csv

Labels: passage | outside_knowledge | both | unclear.
"""
import argparse
import csv
import collections

CATS = ["passage", "outside_knowledge", "both", "unclear"]


def load_labels(path):
    rows = list(csv.DictReader(open(path)))
    col = "label" if "label" in rows[0] else "coder"
    return {r["code"]: r[col].strip() for r in rows}


def cohens_kappa(a, b, codes, cats):
    n = len(codes)
    po = sum(1 for c in codes if a[c] == b[c]) / n
    ma = collections.Counter(a[c] for c in codes)
    mb = collections.Counter(b[c] for c in codes)
    pe = sum((ma[c] / n) * (mb[c] / n) for c in cats)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    return po, pe, kappa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coder1", required=True)
    ap.add_argument("--coder2", required=True)
    ap.add_argument("--key", required=True)
    ap.add_argument("--out", default="lynx_annotation_scored.csv")
    args = ap.parse_args()

    c1 = load_labels(args.coder1)
    c2 = load_labels(args.coder2)
    key = {r["code"]: r for r in csv.DictReader(open(args.key))}
    codes = sorted(set(c1) & set(c2), key=lambda x: (x[0], int(x[1:])))

    po, pe, kappa = cohens_kappa(c1, c2, codes, CATS)
    print(f"items = {len(codes)}")
    print(f"observed agreement = {po:.3f}   expected = {pe:.3f}   Cohen's kappa = {kappa:.3f}")

    # binary collapse: passage vs uses-outside (outside_knowledge or both); drop unclear
    def binz(v):
        return "uses_outside" if v in ("outside_knowledge", "both") else v

    bcodes = [c for c in codes if c1[c] != "unclear" and c2[c] != "unclear"]
    b1 = {c: binz(c1[c]) for c in bcodes}
    b2 = {c: binz(c2[c]) for c in bcodes}
    pob, peb, kb = cohens_kappa(b1, b2, bcodes, ["passage", "uses_outside"])
    print(f"binary (passage vs uses_outside, unclear dropped): n={len(bcodes)} "
          f"agreement={pob:.3f} kappa={kb:.3f}")

    # reliance breakdown by item type on consensus items
    cells = collections.defaultdict(collections.Counter)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["code", "id", "source_id", "fact_type", "condition",
                    "coder1", "coder2", "agree"])
        for c in codes:
            it = key[c]
            w.writerow([c, it["id"], it["source_id"], it["fact_type"], it["condition"],
                        c1[c], c2[c], int(c1[c] == c2[c])])
            if c1[c] == c2[c]:
                cells[(it["fact_type"], it["condition"])][c1[c]] += 1
    print(f"\nwrote {args.out}")
    print("\nreliance by item type (consensus items):")
    for cell in sorted(cells):
        tot = sum(cells[cell].values())
        dist = ", ".join(f"{k}:{v}" for k, v in cells[cell].most_common())
        print(f"  {cell[0]:7} {cell[1]:16} (n={tot}): {dist}")


if __name__ == "__main__":
    main()
