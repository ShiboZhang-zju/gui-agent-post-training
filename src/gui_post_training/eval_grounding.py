"""Two-layer grounding evaluation on distance-based data (Aguvis held-out).

Run the *same* subset through the base VLM and through an SFT checkpoint and
write, per model directory:

* ``predictions.jsonl`` - one record per sample with the raw output, the strict
  parse result and the tolerant point;
* ``eval_results.json``  - the aggregated two-layer metrics.

Two layers
----------
``protocol.strict_parse_rate``
    Share of outputs that obey the exact contract the model was trained on,
    ``click(x=0.1234, y=0.5678)``. Uses ``actions.try_parse_action``, which
    requires the whole string to be one canonical action. This measures
    **output protocol learning**, not grounding.

``grounding.*``
    ``tolerant_point_extract_rate``, ``mean_coordinate_error`` and
    ``point_accuracy@{0.05,0.10}``, all computed from
    ``evaluation.parsing.extract_point_tolerant``. This measures **where the
    model pointed**, independent of syntax, and uses identical code for base
    and SFT.

Aguvis Stage-1 has no bounding boxes, so ``click_in_bbox_accuracy`` is ``null``
here; ScreenSpot-v2 (``eval_screenspot.py``) is the benchmark that provides it.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

import torch

from .dataset import GROUNDING_SYSTEM_PROMPT, build_processor, load_grounding_jsonl
from .evaluation.metrics import annotate_record, breakdown_by, score_records
from .evaluation.runner import GenerationConfig, load_eval_model, run_predictions

logger = logging.getLogger("eval_grounding")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate click grounding with protocol / grounding metrics."
    )
    parser.add_argument(
        "--model-name-or-path", required=True,
        help="Base VLM (e.g. Qwen/Qwen2.5-VL-3B-Instruct).",
    )
    parser.add_argument(
        "--adapter-path", default=None,
        help="Checkpoint directory: a LoRA adapter (adapter_config.json) or a "
        "merged full model. Omit to evaluate the raw base model.",
    )
    parser.add_argument("--dataset-path", required=True, help="Canonical validation JSONL.")
    parser.add_argument("--output-dir", required=True, help="Directory for the result files.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--system-prompt", default=GROUNDING_SYSTEM_PROMPT)
    parser.add_argument("--device", default=None, help="cuda / cpu; auto-detected when omitted.")
    parser.add_argument("--experiment-name", default=None)
    return parser.parse_args(argv)


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    # The pixel budget must match training, otherwise the model is evaluated at
    # a resolution it never saw.
    processor = build_processor(
        args.model_name_or_path, min_pixels=args.min_pixels, max_pixels=args.max_pixels
    )
    model = load_eval_model(args.model_name_or_path, args.adapter_path, device)

    examples = load_grounding_jsonl(args.dataset_path)
    if args.max_samples is not None:
        examples = examples[: args.max_samples]
    logger.info("evaluating %d samples on %s", len(examples), device)

    config = GenerationConfig(
        system_prompt=args.system_prompt,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    label = args.experiment_name or ("sft" if args.adapter_path else "base")
    records = run_predictions(model, processor, examples, config, args.dataset_path, label)
    records = [annotate_record(record) for record in records]

    metrics: Dict[str, Any] = score_records(records)
    metrics["breakdown_by_source"] = breakdown_by(records, "source")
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
            "evaluator": "eval_grounding",
            "pixel_frame": "processed (post smart-resize) - see docs/m1_5_grounding_evaluation.md",
        }
    )

    predictions_path = os.path.join(args.output_dir, "predictions.jsonl")
    with open(predictions_path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    errors_path = os.path.join(args.output_dir, "error_cases.jsonl")
    with open(errors_path, "w", encoding="utf-8") as handle:
        for record in records:
            if record["error_category"] is not None:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    results_path = os.path.join(args.output_dir, "eval_results.json")
    with open(results_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)

    logger.info("wrote %s / %s / %s", predictions_path, errors_path, results_path)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
