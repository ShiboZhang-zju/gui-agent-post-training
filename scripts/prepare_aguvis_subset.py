#!/usr/bin/env python3
"""Prepare a small GUI-grounding subset from Aguvis Stage-1 and convert it to
the project's canonical schema.

Why this script exists
----------------------
``smolagents/aguvis-stage-1`` is ~200 GB across 8 subsets and only ships a
``train`` split. For Milestone 1 we need a few thousand click-grounding samples
and a held-out validation set, not the whole thing. So we:

1. download only the first ``--max-shards-per-subset`` parquet **shards** of
   each requested subset (bounded to ~1 GB by default, and cached by
   ``huggingface_hub`` so repeated runs are free);
2. keep only rows whose action is a single **click**;
3. split by *row* (i.e. by screenshot) before expanding rows into samples, so
   the same screenshot never appears in both train and validation;
4. write images to disk plus a canonical JSONL manifest.

Downloading whole shards (instead of using ``streaming=True``) is a deliberate
choice: it makes the produced subset *reproducible* (shard N always contains
the same rows), keeps the download bounded and predictable, and avoids the
background reader threads that ``datasets`` streaming leaves behind.

Source schema (``smolagents/aguvis-stage-1``)::

    {"images": [<PIL.Image>],            # usually exactly one screenshot
     "texts":  [{"user": ..., "assistant": "click(x=0.17, y=0.80)"}, ...],
     "source": "omniact"}

A row can carry several ``texts`` turns over the same screenshot (e.g.
``ui_refexp`` has 2), which we expand into one canonical sample per turn.

Usage
-----
    python scripts/prepare_aguvis_subset.py \
        --subset omniact,ricoig16k,ui_refexp \
        --max-samples 2000 --val-size 300 --seed 42 \
        --output-dir data/aguvis_grounding
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from typing import Any, Dict, Iterator, List, Optional, Tuple

from PIL import Image

# Allow running this file directly (`python scripts/...`) as well as a module.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from gui_post_training.actions import ActionParseError, ClickAction, parse_action  # noqa: E402
from gui_post_training.dataset import GroundingExample, save_grounding_jsonl  # noqa: E402

logger = logging.getLogger("prepare_aguvis_subset")

DEFAULT_DATASET = "smolagents/aguvis-stage-1"
#: Desktop (omniact) + mobile icon grounding (ricoig16k) + mobile referring
#: expressions (ui_refexp). All three are essentially pure single-click
#: grounding, which is exactly what Milestone 1 models.
DEFAULT_SUBSETS = "omniact,ricoig16k,ui_refexp"
#: Branch of the dataset repo that holds the auto-converted parquet shards.
PARQUET_REVISION = "refs/convert/parquet"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a small Aguvis Stage-1 grounding subset in canonical schema.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET, help="HuggingFace dataset id.")
    parser.add_argument(
        "--subset",
        default=DEFAULT_SUBSETS,
        help="Comma-separated list of dataset configs (subsets) to draw from.",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Source split to read. The dataset only ships 'train'; the "
        "train/validation split is created locally by this script.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=2000,
        help="Target number of *training* samples (click actions).",
    )
    parser.add_argument(
        "--val-size", type=int, default=300, help="Target number of *validation* samples."
    )
    parser.add_argument(
        "--max-shards-per-subset",
        type=int,
        default=1,
        help="How many parquet shards to download per subset. Raise it to draw "
        "from more data; 1 keeps the download around 1 GB.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for sampling and splitting.")
    parser.add_argument(
        "--output-dir",
        default="data/aguvis_grounding",
        help="Output directory for jsonl manifests and images/.",
    )
    parser.add_argument(
        "--image-format", default="PNG", choices=["PNG", "JPEG"], help="Screenshot storage format."
    )
    return parser.parse_args(argv)


def list_shards(dataset_name: str, subset: str, split: str) -> Tuple[List[str], Optional[str]]:
    """List parquet shards for one ``subset``/``split`` plus the revision holding them.

    Prefers the auto-converted parquet branch; falls back to the main revision
    for repositories that ship parquet natively.
    """
    from huggingface_hub import HfApi

    api = HfApi()
    prefix = f"{subset}/{split}/"
    for revision in (PARQUET_REVISION, None):
        try:
            files = api.list_repo_files(dataset_name, repo_type="dataset", revision=revision)
        except Exception as exc:  # noqa: BLE001 - fall through to the next revision
            logger.debug("listing %s @ %s failed: %s", dataset_name, revision, exc)
            continue
        shards = sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))
        if shards:
            logger.info(
                "subset %s: %d shards available @ %s", subset, len(shards), revision or "main"
            )
            return shards, revision
    raise SystemExit(
        f"no parquet shards found for subset={subset!r} split={split!r} in {dataset_name!r}. "
        "Check --dataset-name / --subset / --split."
    )


def iter_subset_rows(
    dataset_name: str, subset: str, split: str, max_shards: int
) -> Iterator[Dict[str, Any]]:
    """Yield raw rows from the first ``max_shards`` shards of one subset."""
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    shards, revision = list_shards(dataset_name, subset, split)
    shards = shards[:max_shards]
    logger.info("subset %s: downloading %d shard(s): %s", subset, len(shards), ", ".join(shards))
    local_paths = [
        hf_hub_download(dataset_name, shard, repo_type="dataset", revision=revision)
        for shard in shards
    ]
    dataset = load_dataset("parquet", data_files=local_paths, split="train")
    for row in dataset:
        yield row


def extract_click_turns(texts: Any) -> List[Tuple[str, ClickAction]]:
    """Return ``(instruction, action)`` pairs for the turns that are pure clicks.

    Non-click actions (``double_click``, ``drag``, ``right_click``, ``scroll``,
    ``type`` ...) are silently dropped: Milestone 1 only models ``click``.
    """
    pairs: List[Tuple[str, ClickAction]] = []
    if not isinstance(texts, list):
        return pairs
    for turn in texts:
        if not isinstance(turn, dict):
            continue
        instruction = turn.get("user")
        assistant = turn.get("assistant")
        if not isinstance(instruction, str) or not instruction.strip():
            continue
        if not isinstance(assistant, str):
            continue
        try:
            action = parse_action(assistant)
        except ActionParseError:
            continue
        pairs.append((instruction.strip(), action))
    return pairs


def collect_rows(
    dataset_name: str, subsets: List[str], split: str, max_shards: int, wanted: int, seed: int
) -> List[Dict[str, Any]]:
    """Gather rows, taking a roughly equal sample quota from every subset."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    per_subset_quota = max(1, -(-wanted // len(subsets)))  # ceil division

    for subset in subsets:
        subset_rows: List[Dict[str, Any]] = []
        collected = 0
        for raw in iter_subset_rows(dataset_name, subset, split, max_shards):
            if collected >= per_subset_quota:
                break
            pairs = extract_click_turns(raw.get("texts"))
            images = raw.get("images") or []
            if not pairs or not images:
                continue
            rng.shuffle(pairs)
            subset_rows.append(
                {
                    "subset": subset,
                    "image": images[0],
                    "pairs": pairs,
                }
            )
            collected += len(pairs)
        logger.info("subset %s: %d samples from %d screenshots", subset, collected, len(subset_rows))
        rows.extend(subset_rows)

    if not rows:
        raise SystemExit("no click-grounding rows found; check --subset / --split")
    rng.shuffle(rows)

    total = sum(len(r["pairs"]) for r in rows)
    if total < wanted:
        logger.warning(
            "only %d/%d samples available; raise --max-shards-per-subset or add more --subset values",
            total,
            wanted,
        )
    return rows


def split_rows(rows: List[Dict[str, Any]], val_size: int, seed: int):
    """Split screenshots into train/validation, never splitting one image."""
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)

    val_rows, train_rows, val_samples = [], [], 0
    for index in order:
        if val_samples < val_size:
            val_rows.append(rows[index])
            val_samples += len(rows[index]["pairs"])
        else:
            train_rows.append(rows[index])
    return train_rows, val_rows


def write_split(
    rows: List[Dict[str, Any]],
    output_dir: str,
    jsonl_name: str,
    image_format: str,
    counter: Dict[str, int],
) -> List[GroundingExample]:
    """Persist screenshots and rows as canonical ``GroundingExample`` records."""
    images_dir = os.path.join(output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    examples: List[GroundingExample] = []
    for row in rows:
        image: Image.Image = row["image"]
        if not isinstance(image, Image.Image):  # pragma: no cover - defensive
            continue

        image_index = counter["n"]
        extension = "jpg" if image_format.upper() == "JPEG" else "png"
        image_path = os.path.join(images_dir, f"{image_index:06d}.{extension}")
        counter["n"] += 1

        width, height = image.size
        image.convert("RGB").save(image_path, format=image_format)

        for turn_index, (instruction, action) in enumerate(row["pairs"]):
            examples.append(
                GroundingExample(
                    image_path=image_path,
                    instruction=instruction,
                    action=action,
                    metadata={
                        "source": f"aguvis:{row['subset']}",
                        "original_id": f"{row['subset']}-{image_index:06d}-{turn_index}",
                        "width": width,
                        "height": height,
                        # Aguvis Stage-1 has NO bounding boxes. We record the
                        # absence explicitly instead of fabricating one, so the
                        # evaluator skips click_in_bbox_accuracy.
                        "has_bbox": False,
                    },
                )
            )

    jsonl_path = os.path.join(output_dir, jsonl_name)
    save_grounding_jsonl(examples, jsonl_path)
    logger.info("wrote %d samples -> %s", len(examples), jsonl_path)
    return examples


def main(argv: Optional[List[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)

    subsets = [s.strip() for s in args.subset.split(",") if s.strip()]
    if not subsets:
        raise SystemExit("--subset must list at least one dataset config")

    wanted = args.max_samples + args.val_size
    rows = collect_rows(
        args.dataset_name, subsets, args.split, args.max_shards_per_subset, wanted, args.seed
    )

    # Split by screenshot first, then expand turns into samples, so the same
    # image can never leak from train into validation.
    train_rows, val_rows = split_rows(rows, args.val_size, args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    counter = {"n": 0}
    train_examples = write_split(
        train_rows, args.output_dir, "train.jsonl", args.image_format, counter
    )
    val_examples = write_split(
        val_rows, args.output_dir, "validation.jsonl", args.image_format, counter
    )

    stats = {
        "dataset_name": args.dataset_name,
        "subsets": subsets,
        "split": args.split,
        "seed": args.seed,
        "max_shards_per_subset": args.max_shards_per_subset,
        "max_samples": args.max_samples,
        "val_size": args.val_size,
        "num_train_samples": len(train_examples),
        "num_validation_samples": len(val_examples),
        "num_train_screenshots": len(train_rows),
        "num_validation_screenshots": len(val_rows),
        "image_format": args.image_format,
        "action_space": ["click"],
        "coordinate_space": "normalized [0, 1]",
        "has_bbox": False,
    }
    stats_path = os.path.join(args.output_dir, "prepare_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    logger.info("wrote %s", stats_path)
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
