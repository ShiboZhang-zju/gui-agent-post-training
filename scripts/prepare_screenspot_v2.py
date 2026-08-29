#!/usr/bin/env python3
"""Download ScreenSpot-v2 and convert it to our canonical grounding schema.

ScreenSpot-v2 is the standard single-step GUI grounding benchmark: 1272
instructions over mobile / desktop / web screenshots, each with a ground-truth
bounding box. We use it as the *external* benchmark that Aguvis held-out data
cannot be: Aguvis has no boxes, so it can only be scored with distance
thresholds.

Source
------
`OS-Copilot/ScreenSpot-v2` re-releases the original ScreenSpot-v2 files:

    screenspot_{mobile,desktop,web}_v2.json   annotations
    screenspotv2_image.zip                    screenshots

Annotation row:

    {"img_filename": "mobile_1ca5b944-....png",
     "bbox": [223, 78, 601, 593],
     "instruction": "check the weather",
     "data_type": "icon",
     "data_source": "ios"}

Bbox format
-----------
`bbox` is **[x, y, width, height] in pixels**, for all three splits. This is
easy to get wrong: the mobile split's numbers look like they could be
`[x1, y1, x2, y2]` because for many mobile samples x1 < x2 by coincidence, and
the desktop/web splits give it away with rows like `[910, 78, 44, 34]`.

We verified it against the independent FiftyOne release
(`Voxel51/ScreenSpot-v2`, whose `action_detection.bounding_box` is
`[x, y, w, h]` in *normalized* units):

    pixel bbox [223, 78, 601, 593]  on a 2360x1640 screenshot
      -> [223/2360, 78/1640, 601/2360, 593/1640]
      == [0.0944915, 0.0475610, 0.2546610, 0.3615854]
      == Voxel51's bounding_box, exactly.

Every row is additionally validated against the real image size, and rows whose
box falls outside the image are reported.

Output
------
    <output-dir>/images/<img_filename>
    <output-dir>/{all,mobile,desktop,web}.jsonl

Canonical record:

    {"image": "images/mobile_1ca5b944-....png",
     "instruction": "check the weather",
     "action": {"type": "click", "x": <bbox centre>, "y": <bbox centre>},
     "metadata": {"source": "screenspot_v2", "split": "mobile",
                  "data_type": "icon", "data_source": "ios",
                  "width": 2360, "height": 1640,
                  "has_bbox": true,
                  "bbox": [x_min, y_min, x_max, y_max]}}   # normalized

The `action` point is the **bbox centre**, which is only a representative point:
on ScreenSpot the correct behaviour is any click inside the box, so the primary
metric is `click_in_bbox_accuracy` and `mean_coordinate_error` against the
centre is a secondary diagnostic.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import zipfile
from typing import Any, Dict, List, Optional

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from gui_post_training.actions import ClickAction, normalize_coordinate, serialize_action  # noqa: E402
from gui_post_training.dataset import save_grounding_jsonl  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("prepare_screenspot_v2")

DATASET_NAME = "OS-Copilot/ScreenSpot-v2"
SPLITS = ("mobile", "desktop", "web")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare ScreenSpot-v2 in the canonical grounding schema.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset-name", default=DATASET_NAME)
    parser.add_argument("--splits", default=",".join(SPLITS),
                        help="comma-separated: mobile,desktop,web")
    parser.add_argument("--max-samples-per-split", type=int, default=None,
                        help="cap each split (default: use everything)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="data/screenspot_v2")
    return parser.parse_args(argv)


def fetch_annotations(dataset_name: str, splits: List[str]) -> Dict[str, List[dict]]:
    from huggingface_hub import hf_hub_download

    annotations = {}
    for split in splits:
        path = hf_hub_download(
            dataset_name, f"screenspot_{split}_v2.json", repo_type="dataset"
        )
        with open(path, "r", encoding="utf-8") as handle:
            rows = json.load(handle)
        annotations[split] = rows
        logger.info("split %s: %d annotations", split, len(rows))
    return annotations


def fetch_images(dataset_name: str, images_dir: str) -> None:
    """Extract the screenshot zip once; skip if already unpacked."""
    from huggingface_hub import hf_hub_download

    if os.path.isdir(images_dir) and os.listdir(images_dir):
        logger.info("images already present in %s, skipping download", images_dir)
        return

    archive = hf_hub_download(dataset_name, "screenspotv2_image.zip", repo_type="dataset")
    logger.info("extracting %s (%.0f MB)", archive, os.path.getsize(archive) / 1e6)
    tmp_dir = images_dir + ".tmp"
    os.makedirs(tmp_dir, exist_ok=True)
    try:
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(tmp_dir)
        # The zip may or may not wrap everything in a top-level directory.
        entries = os.listdir(tmp_dir)
        inner = os.path.join(tmp_dir, entries[0])
        source = inner if len(entries) == 1 and os.path.isdir(inner) else tmp_dir
        os.makedirs(os.path.dirname(images_dir), exist_ok=True)
        shutil.move(source, images_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    logger.info("extracted %d files to %s", len(os.listdir(images_dir)), images_dir)


def convert_row(
    row: dict,
    split: str,
    index: int,
    images_dir: str,
) -> Optional[Any]:
    """Convert one ScreenSpot row into a canonical GroundingExample.

    Returns None (with a warning) for rows that cannot be trusted.
    """
    filename = row.get("img_filename")
    bbox = row.get("bbox")
    instruction = (row.get("instruction") or "").strip()

    if not filename or bbox is None or not instruction:
        logger.warning("skipping incomplete row %s", row)
        return None
    if len(bbox) != 4:
        logger.warning("skipping row with malformed bbox: %s", row)
        return None

    image_path = os.path.join(images_dir, filename)
    if not os.path.exists(image_path):
        logger.warning("skipping row, image missing: %s", image_path)
        return None

    width, height = _read_image_size(image_path)
    if not width or not height:
        logger.warning("skipping row, unreadable image: %s", image_path)
        return None

    x, y, w, h = (float(v) for v in bbox)
    if w <= 0 or h <= 0:
        logger.warning("skipping row with non-positive box size: %s", row)
        return None

    # Boxes are clamped to the image, not dropped: a handful of annotations
    # overshoot by a pixel or two from rounding (e.g. [645, 625, 1716, 965] on a
    # 2360x1640 screenshot overshoots by exactly 1 px). Clamping is the standard
    # fix and keeps the benchmark at full size. Only boxes that end up with no
    # area at all are rejected - that really does indicate a misread format.
    x_min, y_min = max(0.0, x), max(0.0, y)
    x_max, y_max = min(float(width), x + w), min(float(height), y + h)
    if x_max <= x_min or y_max <= y_min:
        logger.warning(
            "skipping row whose box %s has no overlap with %dx%d: %s",
            bbox, width, height, filename,
        )
        return None
    x, y = x_min, y_min
    w, h = x_max - x_min, y_max - y_min

    # bbox is [x, y, w, h] in pixels -> normalized [x_min, y_min, x_max, y_max].
    bbox_norm = [
        normalize_coordinate(x, width),
        normalize_coordinate(y, height),
        normalize_coordinate(x + w, width),
        normalize_coordinate(y + h, height),
    ]

    from gui_post_training.dataset import GroundingExample

    return GroundingExample(
        image_path=image_path,
        instruction=instruction,
        action=ClickAction(
            x=normalize_coordinate(x + w / 2.0, width),
            y=normalize_coordinate(y + h / 2.0, height),
        ),
        # `bbox` is a read-only property derived from metadata["bbox"].
        metadata={
            "source": "screenspot_v2",
            "original_id": f"{split}-{index:05d}",
            "split": split,
            "data_type": row.get("data_type"),
            "data_source": row.get("data_source"),
            "width": width,
            "height": height,
            "has_bbox": True,
            "bbox": bbox_norm,
        },
    )


def _read_image_size(path: str):
    from PIL import Image

    with Image.open(path) as image:
        return image.size


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    unknown = [s for s in splits if s not in SPLITS]
    if unknown:
        raise SystemExit(f"unknown split(s) {unknown}; expected any of {SPLITS}")

    images_dir = os.path.join(args.output_dir, "images")
    fetch_images(args.dataset_name, images_dir)
    annotations = fetch_annotations(args.dataset_name, splits)

    rng = random.Random(args.seed)
    per_split: Dict[str, List[Any]] = {}
    for split, rows in annotations.items():
        if args.max_samples_per_split is not None and len(rows) > args.max_samples_per_split:
            rows = rng.sample(rows, args.max_samples_per_split)

        examples: List[Any] = []
        for index, row in enumerate(rows):
            example = convert_row(row, split, index, images_dir)
            if example is not None:
                examples.append(example)
        per_split[split] = examples
        logger.info(
            "split %s: kept %d/%d rows", split, len(examples), len(rows)
        )

    os.makedirs(args.output_dir, exist_ok=True)
    all_examples: List[Any] = []
    for split, examples in per_split.items():
        path = os.path.join(args.output_dir, f"{split}.jsonl")
        save_grounding_jsonl(examples, path)
        logger.info("wrote %d samples -> %s", len(examples), path)
        all_examples.extend(examples)

    all_path = os.path.join(args.output_dir, "all.jsonl")
    save_grounding_jsonl(all_examples, all_path)
    logger.info("wrote %d samples -> %s", len(all_examples), all_path)

    stats = {
        "dataset_name": args.dataset_name,
        "splits": {split: len(items) for split, items in per_split.items()},
        "num_samples": len(all_examples),
        "num_unique_screenshots": len({e.image_path for e in all_examples}),
        "seed": args.seed,
        "max_samples_per_split": args.max_samples_per_split,
        "bbox_format": "source [x, y, w, h] in pixels -> normalized [x_min, y_min, x_max, y_max]",
        "bbox_format_verified_against": "Voxel51/ScreenSpot-v2 (FiftyOne normalized boxes)",
        "gold_action_point": "bbox centre (representative only); primary metric is click-in-bbox",
        "image_format": "as shipped in screenspotv2_image.zip",
    }
    stats_path = os.path.join(args.output_dir, "prepare_stats.json")
    with open(stats_path, "w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    logger.info("wrote %s", stats_path)

    if all_examples:
        sample = all_examples[0]
        logger.info(
            "first sample: %s -> %s bbox=%s (%dx%d)",
            sample.instruction, serialize_action(sample.action), sample.bbox,
            sample.metadata["width"], sample.metadata["height"],
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
