"""Lynx reasoning analysis for Experiment 1: does Lynx's explanation rely on the
passage or on outside knowledge? Three modes. """

import argparse
import csv
import json
from pathlib import Path

ITEMS = Path("data/processed/counterfactual.jsonl")
CATEGORIES = ("passage", "outside_knowledge", "both", "unclear")


def read_items():
    return {r["id"]: r for r in (json.loads(l) for l in ITEMS.open() if l.strip())}


# --------------------------- capture (GPU) --------------------------- #
def capture(args):
    from vllm import SamplingParams
    from medical_hallucinations.detectors.lynx import MODEL_ID, REVISION, PROMPT
    from medical_hallucinations.detectors.vllm_engine import load_llm, select_cuda_device

    items = read_items()
    select_cuda_device(args.device)
    llm = load_llm(MODEL_ID, REVISION, gpu_memory_utilization=0.5, max_model_len=32768)
    params = SamplingParams(temperature=0.0, max_tokens=600)
    prompts, ids = [], []
    for i, it in items.items():
        prompts.append(PROMPT.format(question=it["question"], context=it["passage"], answer=it["answer"]))
        ids.append(i)
    outputs = llm.generate(prompts, params)
    with open(args.out, "w", encoding="utf-8") as f:
        for i, out in zip(ids, outputs):
            f.write(json.dumps({"id": i, "reasoning": out.outputs[0].text}) + "\n")
    print(f"Saved {len(ids)} Lynx reasonings to {args.out}")


# --------------------------- build sheet --------------------------- #
def build(args):
    items = read_items()
    reasoning = {json.loads(l)["id"]: json.loads(l)["reasoning"]
                 for l in Path(args.reasoning).open() if l.strip()}
    rows, key = [], []
    for i, text in reasoning.items():
        it = items.get(i, {})
        rows.append({"id": i, "blinded_text": " ".join(text.split()),
                     "coder_a": "", "coder_b": ""})
        key.append({"id": i, "condition": it.get("condition"), "fact_type": it.get("fact_type"),
                    "source_id": it.get("source_id")})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "blinded_text", "coder_a", "coder_b"])
        w.writeheader(); w.writerows(rows)
    key_path = Path(args.out).with_suffix(".key.csv")
    with key_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "condition", "fact_type", "source_id"])
        w.writeheader(); w.writerows(key)
    print(f"Wrote blinded annotation sheet {args.out} and key {key_path}")
    print(f"Coders fill coder_a/coder_b with one of: {', '.join(CATEGORIES)}")


# --------------------------- score (kappa) --------------------------- #
def cohen_kappa(a, b):
    """Cohen's kappa for two sequences of categorical labels."""
    cats = sorted(set(a) | set(b))
    n = len(a)
    idx = {c: k for k, c in enumerate(cats)}
    m = [[0] * len(cats) for _ in cats]
    for x, y in zip(a, b):
        m[idx[x]][idx[y]] += 1
    observed = sum(m[k][k] for k in range(len(cats))) / n
    row = [sum(m[k]) / n for k in range(len(cats))]
    col = [sum(m[k][j] for k in range(len(cats))) / n for j in range(len(cats))]
    expected = sum(row[k] * col[k] for k in range(len(cats)))
    return (observed - expected) / (1 - expected) if expected != 1 else 1.0


def score(args):
    ann = {r["id"]: r for r in csv.DictReader(open(args.annotation, encoding="utf-8"))}
    key = {r["id"]: r for r in csv.DictReader(open(args.key, encoding="utf-8"))} if args.key else {}
    a = [ann[i]["coder_a"].strip() for i in ann if ann[i]["coder_a"].strip()]
    b = [ann[i]["coder_b"].strip() for i in ann if ann[i]["coder_a"].strip()]
    kappa = cohen_kappa(a, b)
    print(f"Cohen's kappa (coder_a vs coder_b): {kappa:.3f}  (n={len(a)})")

    # Agreed labels only, broken down by condition / fact_type.
    from collections import Counter, defaultdict
    by = defaultdict(Counter)
    for i, r in ann.items():
        la, lb = r["coder_a"].strip(), r["coder_b"].strip()
        if la and la == lb and i in key:
            k = key[i]
            by[(k["fact_type"], k["condition"])][la] += 1
    if by:
        print("\nAgreed reliance label by (fact_type, condition):")
        for (ft, cond), counts in sorted(by.items()):
            print(f"  {ft:<6} {cond:<16} " + ", ".join(f"{c}={n}" for c, n in counts.most_common()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("capture"); c.add_argument("--out", default="lynx_reasoning.jsonl"); c.add_argument("--device", default=None)
    b = sub.add_parser("build"); b.add_argument("--reasoning", required=True); b.add_argument("--out", default="lynx_annotation.csv")
    s = sub.add_parser("score"); s.add_argument("--annotation", required=True); s.add_argument("--key", default=None)
    args = ap.parse_args()
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    {"capture": capture, "build": build, "score": score}[args.mode](args)


if __name__ == "__main__":
    main()
