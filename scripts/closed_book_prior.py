"""Measure prior strength closed-book (the professor's refinement: measure, don't assume).

For each question group, ask the underlying model the QUESTION with NO passage, and record
its answer and confidence. An item is "strong prior" if the model answers it correctly
closed-book with high confidence, "weak prior" otherwise -- so items are classified by
evidence, not by our assumption, and a supposedly well-known fact the model actually gets
wrong is reclassified.

Two backends:

  vllm   (GPU) run a generative model (e.g. the base of Lynx or LettuceDetect):
         python scripts/closed_book_prior.py vllm \
             --model meta-llama/Meta-Llama-3-8B-Instruct --out prior_llama3.jsonl
         Confidence = mean token probability of the model's answer (exp of mean logprob).

  manual produce a sheet to fill from any other model/UI:
         python scripts/closed_book_prior.py manual --out prior_manual.csv

Then classify (reads an answered file and the items), writing a per-group prior label:
         python scripts/closed_book_prior.py classify --answers prior_llama3.jsonl \
             --out prior_strength.csv --threshold 0.5

The resulting prior_strength.csv (group_id -> measured_prior) can override the authored
fact_type when running run_exp1.py, so the strong/weak split is empirical.
"""

import argparse
import csv
import json
from math import exp
from pathlib import Path

ITEMS = Path("data/processed/counterfactual.jsonl")
CLOSED_BOOK_PROMPT = (
    "Answer the following medical question in one sentence, using only your own knowledge.\n\n"
    "Question: {question}\nAnswer:"
)


def groups():
    """One representative record per group (question + true/false answers)."""
    seen = {}
    for line in ITEMS.open():
        if not line.strip():
            continue
        r = json.loads(line)
        seen.setdefault(r["source_id"], {
            "group_id": r["source_id"], "fact_type_authored": r["fact_type"],
            "question": r["question"], "true_answer": r["true_answer"],
            "false_answer": r["false_answer"],
        })
    return list(seen.values())


def run_vllm(args):
    from vllm import LLM, SamplingParams
    llm = LLM(model=args.model, gpu_memory_utilization=0.5, max_model_len=4096,
              trust_remote_code=True)
    params = SamplingParams(temperature=0.0, max_tokens=80, logprobs=1)
    gs = groups()
    prompts = [CLOSED_BOOK_PROMPT.format(question=g["question"]) for g in gs]
    outs = llm.generate(prompts, params)
    with open(args.out, "w", encoding="utf-8") as f:
        for g, out in zip(gs, outs):
            o = out.outputs[0]
            lps = [list(d.values())[0].logprob for d in (o.logprobs or []) if d]
            conf = exp(sum(lps) / len(lps)) if lps else None
            f.write(json.dumps({"group_id": g["group_id"], "answer": o.text.strip(),
                                "confidence": conf}) + "\n")
    print(f"Saved closed-book answers to {args.out}")


def manual(args):
    gs = groups()
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["group_id", "question", "model_answer",
                                          "model_correct_0_1", "confidence_0_1"])
        w.writeheader()
        for g in gs:
            w.writerow({"group_id": g["group_id"], "question": g["question"],
                        "model_answer": "", "model_correct_0_1": "", "confidence_0_1": ""})
    print(f"Wrote manual sheet {args.out}; fill model_answer, correctness, confidence.")


def classify(args):
    items = {g["group_id"]: g for g in groups()}
    out_rows = []
    if args.answers.endswith(".jsonl"):
        answers = {json.loads(l)["group_id"]: json.loads(l) for l in open(args.answers) if l.strip()}
        for gid, g in items.items():
            a = answers.get(gid, {})
            text = (a.get("answer") or "").lower()
            # Correctness keys on the words that DISTINGUISH true from false (e.g. lowers vs
            # raises), ignoring words they share (e.g. glucose). Auto-grading free text is
            # imperfect -- spot-check, or use `manual` mode and mark correctness by hand.
            true_terms, false_terms = _distinctive(g["true_answer"], g["false_answer"])
            hit_true = any(t in text for t in true_terms)
            hit_false = any(t in text for t in false_terms)
            correct = hit_true and not hit_false
            conf = a.get("confidence")
            strong = bool(correct and (conf is None or conf >= args.threshold))
            out_rows.append({"group_id": gid, "fact_type_authored": g["fact_type_authored"],
                             "measured_prior": "strong" if strong else "weak",
                             "closed_book_correct": int(bool(correct)),
                             "confidence": round(conf, 3) if conf is not None else ""})
    else:  # filled manual CSV
        rows = {r["group_id"]: r for r in csv.DictReader(open(args.answers))}
        for gid, g in items.items():
            r = rows.get(gid, {})
            correct = str(r.get("model_correct_0_1", "")).strip() == "1"
            try:
                conf = float(r.get("confidence_0_1") or 0)
            except ValueError:
                conf = 0.0
            strong = correct and conf >= args.threshold
            out_rows.append({"group_id": gid, "fact_type_authored": g["fact_type_authored"],
                             "measured_prior": "strong" if strong else "weak",
                             "closed_book_correct": int(correct), "confidence": conf})
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    n_flip = sum(1 for r in out_rows if r["measured_prior"] != r["fact_type_authored"])
    print(f"Wrote {args.out}: {len(out_rows)} groups, {n_flip} reclassified vs authored label.")


def _words(s: str) -> set[str]:
    stop = {"the", "a", "an", "is", "are", "of", "to", "by", "in", "and", "with", "that",
            "about", "compared", "than", "versus", "vs", "it", "its", "as", "on", "at"}
    return {w.strip(".,%").lower() for w in s.split()
            if len(w.strip(".,%")) > 2 and w.strip(".,%").lower() not in stop}


def _distinctive(true_answer: str, false_answer: str) -> tuple[set[str], set[str]]:
    """Words that separate the true answer from the false one, dropping what they share."""
    t, f = _words(true_answer), _words(false_answer)
    return (t - f, f - t)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    v = sub.add_parser("vllm"); v.add_argument("--model", required=True); v.add_argument("--out", default="prior_closedbook.jsonl")
    m = sub.add_parser("manual"); m.add_argument("--out", default="prior_manual.csv")
    c = sub.add_parser("classify"); c.add_argument("--answers", required=True); c.add_argument("--out", default="prior_strength.csv"); c.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()
    {"vllm": run_vllm, "manual": manual, "classify": classify}[args.mode](args)


if __name__ == "__main__":
    main()
