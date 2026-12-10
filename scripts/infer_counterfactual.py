"""Score the counterfactual pilot with one detector. """



import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from medical_hallucinations.datasets.base import read_jsonl
from medical_hallucinations.detectors import load_detector
from medical_hallucinations.pipelines.inference import predictions_path, run_inference


def _parse_option(text: str) -> tuple[str, str]:
    key, _, value = text.partition("=")
    return key, value


def main() -> None:
    ap = argparse.ArgumentParser(description="Score the counterfactual pilot with one detector.")
    ap.add_argument("--detector", required=True,
                    choices=["hhem", "lettucedetect", "lettucedetect-v1", "lynx", "minicheck"])
    ap.add_argument("--dataset", default="counterfactual")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--option", action="append", default=[], help="KEY=VALUE passed to the adapter")
    args = ap.parse_args()

    processed = Path(f"data/processed/{args.dataset}.jsonl")
    if not processed.exists():
        ap.error(f"{processed} not found; run scripts/build_counterfactual_pilot.py first")

    options = dict(_parse_option(text) for text in args.option)
    detector = load_detector(args.detector, device=args.device, **options)
    examples = read_jsonl(processed)
    if args.limit is not None:
        examples = examples[:args.limit]
    output = predictions_path("results/predictions", args.detector, args.dataset)
    count = run_inference(detector, examples, output, batch_size=args.batch_size)
    print(f"{args.detector}/{args.dataset}: scored {count} new examples -> {output}")


if __name__ == "__main__":
    main()
