"""ScreenSpot-v2 benchmark evaluation with the two-layer metric split.

This is the external benchmark that Aguvis held-out data cannot provide: every
ScreenSpot-v2 sample carries a ground-truth bounding box, so correctness is
"did the click land inside the target element" rather than "is the point within
an arbitrary distance of a representative centre".

Run the base model and the SFT checkpoint over the *same* split, with the same
prompt, pixel budget, decoding and coordinate conversion, then compare.

Outputs (per model directory)
-----------------------------
``metrics.json``
    ``protocol.strict_parse_rate``        - did the output obey our syntax?
    ``grounding.tolerant_point_extract_rate`` - could we recover any point?
    ``grounding.click_in_bbox_accuracy``  - the benchmark number
    ``grounding.point_accuracy@{0.05,0.10}`` - distance metrics (secondary)
    ``grounding.mean_coordinate_error``   - vs. the bbox *centre* (secondary)
    ``error_taxonomy``                    - counts per failure class
    ``breakdown_by_split``                - mobile / desktop / web

``predictions.jsonl``
    Every sample, with the raw output and both layers of interpretation.

``error_cases.jsonl``
    Only the failures, each tagged with an error category.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, List, Optional

import torch

from .dataset import GROUNDING_SYSTEM_PROMPT, build_processor, load_grounding_jsonl
from .evaluation.metrics import (
    ErrorCategory,
    annotate_record,
    breakdown_by,
    score_records,
    space_label,
)
from .evaluation.runner import GenerationConfig, load_eval_model, run_predictions

logger = logging.getLogger("eval_screenspot")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a grounding model on ScreenSpot-v2 (click-in-bbox)."
    )
    parser.add_argument("--model-name-or-path", required=True)
    parser.add_argument(
        "--adapter-path", default=None,
        help="LoRA adapter directory or merged model. Omit for the base model.",
    )
    parser.add_argument(
        "--dataset-path", default="data/screenspot_v2/all.jsonl",
        help="Canonical ScreenSpot-v2 JSONL (all / mobile / desktop / web).",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-pixels", type=int, default=3136)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--system-prompt", default=GROUNDING_SYSTEM_PROMPT)
    parser.add_argument("--device", default=None)
    parser.add_argument("--experiment-name", default=None)
    return parser.parse_args(argv)


def summarize_errors(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Hand-checkable failure counts, plus one concrete example per category."""
    examples: Dict[str, Dict[str, Any]] = {}
    counts: Dict[str, int] = {}

    for record in records:
        category = record["error_category"]
        if category is None:
            continue
        counts[category] = counts.get(category, 0) + 1
        examples.setdefault(
            category,
            {
                "instruction": record["instruction"],
                "raw_output": record["raw_output"],
                "point": record["point"],
                "bbox": record["bbox"],
                "extraction_outcome": record["extraction_outcome"],
            },
        )

    return {
        "counts": {
            category: counts.get(category, 0)
            for category in (
                ErrorCategory.FORMAT_ERROR,
                ErrorCategory.GROUNDING_ERROR,
                ErrorCategory.OUT_OF_RANGE,
                ErrorCategory.AMBIGUOUS_OUTPUT,
                ErrorCategory.OTHER,
            )
        },
        "num_correct": sum(1 for r in records if r["error_category"] is None),
        "num_samples": len(records),
        "example_per_category": examples,
    }


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    processor = build_processor(
        args.model_name_or_path, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    model = load_eval_model(args.model_name_or_path, args.adapter_path, device)

    examples = load_grounding_jsonl(args.dataset_path)
    if args.max_samples is not None:
        examples = examples[: args.max_samples]

    missing = sum(1 for e in examples if e.bbox is None)
    if missing:
        raise SystemExit(
            f"{missing}/{len(examples)} samples have no bbox; ScreenSpot-v2 must "
            "be prepared with scripts/prepare_screenspot_v2.py"
        )
    logger.info("evaluating %d ScreenSpot-v2 samples on %s", len(examples), device)

    config = GenerationConfig(
        system_prompt=args.system_prompt,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    label = args.experiment_name or ("sft" if args.adapter_path else "base")
    records = run_predictions(model, processor, examples, config, args.dataset_path, label)
    records = [annotate_record(record) for record in records]

    metrics: Dict[str, Any] = score_records(records)
    metrics["error_analysis"] = summarize_errors(records)
    metrics["breakdown_by_split"] = breakdown_by(records, "split")
    metrics.update(
        {
            "experiment_name": args.experiment_name,
            "model_name_or_path": args.model_name_or_path,
            "adapter_path": args.adapter_path,
            "dataset_path": args.dataset_path,
            "num_samples_requested": args.max_samples,
            "max_new_tokens": args.max_new_tokens,
            "min_pixels": args.min_pixels,
            "max_pixels": args.max_pixels,
            "device": device,
            "evaluator": "eval_screenspot",
            "benchmark": "ScreenSpot-v2",
            "primary_metric": "grounding.click_in_bbox_accuracy",
            "pixel_frame": "processed (post smart-resize) - see docs/m1_5_grounding_evaluation.md",
        }
    )

    predictions_path = os.path.join(args.output_dir, "predictions.jsonl")
    with open(predictions_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    errors_path = os.path.join(args.output_dir, "error_cases.jsonl")
    error_records = [r for r in records if r["error_category"] is not None]
    with open(errors_path, "w", encoding="utf-8") as handle:
        for record in error_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    results_path = os.path.join(args.output_dir, "metrics.json")
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)
    logger.info(
        "wrote %s (%d records), %s (%d cases), %s",
        predictions_path, len(records), errors_path, len(error_records), results_path,
    )

    protocol = metrics["protocol"]
    grounding = metrics["grounding"]
    taxonomy = metrics["error_taxonomy"]
    print("\n" + "=" * 68)
    print(f"ScreenSpot-v2 | {label}")
    print("=" * 68)
    print(f"  strict_parse_rate          : {protocol['strict_parse_rate']:.4f}")
    print(f"  tolerant_point_extract_rate: {grounding['tolerant_point_extract_rate']:.4f}")
    print(f"  click_in_bbox_accuracy     : {grounding['click_in_bbox_accuracy']:.4f}"
          f"   <-- benchmark number")
    print(f"  point_accuracy@0.05        : {grounding['point_accuracy@0.05']:.4f}  (secondary)")
    print(f"  point_accuracy@0.10        : {grounding['point_accuracy@0.1']:.4f}  (secondary)")
    print(f"  mean_coordinate_error      : {grounding['mean_coordinate_error']:.4f}"
          f"   (vs bbox centre, secondary)")
    print("-" * 68)
    for category, count in taxonomy.items():
        print(f"  {category:20s}: {count}")
    print("-" * 68)
    for space, count in metrics["point_space_distribution"].items():
        print(f"  space {space_label(space):24s}: {count}")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
