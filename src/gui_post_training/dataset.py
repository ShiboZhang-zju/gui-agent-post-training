"""Canonical GUI-grounding dataset: JSONL schema -> Qwen2.5-VL model inputs.

Canonical schema (one JSON object per line)
-------------------------------------------
.. code-block:: json

    {
      "image": "images/000001.png",
      "instruction": "Click the search button",
      "action": {"type": "click", "x": 0.731, "y": 0.124},
      "metadata": {"source": "aguvis:omniact", "original_id": "omniact-000123",
                   "width": 1440, "height": 900}
    }

``image`` is a path **relative to the directory containing the JSONL file**, so
the whole subset stays movable and no absolute path ever ends up in git.
``metadata`` may optionally carry ``bbox`` (normalized ``[x0, y0, x1, y1]``);
when it is absent the evaluator simply does not report bbox accuracy instead of
inventing one (see :mod:`gui_post_training.eval_grounding`).

The pipeline implemented here is::

    raw jsonl -> load screenshot -> build multimodal messages
              -> Qwen VL processor -> input_ids / pixel_values / labels

The last step (tokenization + assistant-only masking) lives in
:mod:`gui_post_training.collator` so that training and evaluation share one
implementation.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from .actions import ACTION_TYPE_CLICK, ClickAction, parse_action, serialize_action
from .collator import encode_grounding_example

logger = logging.getLogger(__name__)

#: Short system prompt stating the output contract. It is intentionally tiny:
#: Milestone 1 optimizes for a reproducible pipeline, not for prompt tuning.
#: Train and eval MUST use the same value - it is stored in the run config.
GROUNDING_SYSTEM_PROMPT = (
    "You are a GUI grounding assistant. Given a screenshot and an instruction, "
    "output exactly one click action with normalized coordinates in [0, 1], "
    "in the form click(x=0.1234, y=0.5678)."
)


class DatasetError(ValueError):
    """Raised when the canonical JSONL file is malformed."""


@dataclass
class GroundingExample:
    """One grounding task: a screenshot, an instruction, and the target click."""

    image_path: str
    instruction: str
    action: ClickAction
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def bbox(self) -> Optional[Sequence[float]]:
        """Normalized ``[x0, y0, x1, y1]`` when the source data provides one."""
        bbox = self.metadata.get("bbox")
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            return [float(v) for v in bbox]
        return None

    def to_record(self, root: str) -> Dict[str, Any]:
        """Serialize back to the canonical schema (image path kept relative)."""
        # Always resolve first: `image_path` may be relative to the current
        # working directory, but the record must be relative to `root` so the
        # dataset stays movable.
        image = os.path.relpath(os.path.abspath(self.image_path), root)
        return {
            "image": image,
            "instruction": self.instruction,
            "action": self.action.as_dict(),
            "metadata": self.metadata,
        }


def load_grounding_jsonl(path: str) -> List[GroundingExample]:
    """Read a canonical grounding JSONL file.

    ``image`` paths inside the file are resolved relative to the file's
    directory, so the returned examples carry usable absolute paths.
    """
    root = os.path.dirname(os.path.abspath(path))
    examples: List[GroundingExample] = []

    with open(path, "r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
            examples.append(_record_to_example(record, root, path, line_no))

    if not examples:
        raise DatasetError(f"{path}: no records found")
    return examples


def _record_to_example(
    record: Dict[str, Any], root: str, path: str, line_no: int
) -> GroundingExample:
    def fail(reason: str) -> DatasetError:
        return DatasetError(f"{path}:{line_no}: {reason}")

    image = record.get("image")
    instruction = record.get("instruction")
    action = record.get("action")
    if not isinstance(image, str) or not image:
        raise fail("'image' must be a non-empty string path")
    if not isinstance(instruction, str) or not instruction.strip():
        raise fail("'instruction' must be a non-empty string")
    if not isinstance(action, dict):
        raise fail("'action' must be an object")

    if action.get("type") != ACTION_TYPE_CLICK:
        raise fail(f"unsupported action type {action.get('type')!r}")
    try:
        click = ClickAction(x=float(action["x"]), y=float(action["y"]))
        # Round-trip through the canonical parser so illegal coordinates are
        # rejected here, at load time, not halfway through a training run.
        click = parse_action(serialize_action(click))
    except (KeyError, TypeError, ValueError) as exc:
        raise fail(f"invalid action {action!r}: {exc}") from exc

    metadata = record.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise fail("'metadata' must be an object")

    image_path = image if os.path.isabs(image) else os.path.join(root, image)
    # Normalize 'a/../b' so two paths to the same file compare equal.
    image_path = os.path.normpath(image_path)
    return GroundingExample(
        image_path=image_path,
        instruction=instruction,
        action=click,
        metadata=metadata,
    )


def save_grounding_jsonl(examples: Sequence[GroundingExample], path: str) -> None:
    """Write examples in canonical schema with image paths relative to ``path``."""
    root = os.path.dirname(os.path.abspath(path))
    os.makedirs(root, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example.to_record(root), ensure_ascii=False) + "\n")


def build_processor(
    model_name_or_path: str,
    min_pixels: Optional[int] = None,
    max_pixels: Optional[int] = None,
):
    """Instantiate the Qwen2.5-VL processor with an explicit pixel budget.

    ``min_pixels`` / ``max_pixels`` bound how many tokens a single screenshot
    may become, which is the dominant term in both memory use and step time for
    GUI SFT (see ``docs/m1_gui_grounding.md``).

    Gotcha worth knowing: passing ``None`` for one of them makes
    ``AutoProcessor.from_pretrained`` silently fall back to its **default**
    budget for both (a 1080x1920 screenshot then costs ~2700 image tokens
    instead of ~480). So only the values that are actually set are forwarded.
    """
    from transformers import AutoProcessor

    kwargs: Dict[str, int] = {}
    if min_pixels is not None:
        kwargs["min_pixels"] = int(min_pixels)
    if max_pixels is not None:
        kwargs["max_pixels"] = int(max_pixels)
    return AutoProcessor.from_pretrained(model_name_or_path, **kwargs)


def load_image(example: GroundingExample) -> Image.Image:
    """Open a screenshot as RGB (drops alpha/palette, which the VLM cannot use)."""
    return Image.open(example.image_path).convert("RGB")


def build_messages(
    example: GroundingExample,
    image: Image.Image,
    system_prompt: Optional[str] = GROUNDING_SYSTEM_PROMPT,
) -> List[Dict[str, Any]]:
    """Build the Qwen2.5-VL multimodal chat template input for one example.

    Resulting structure::

        [{"role": "system", "content": [{"type": "text", ...}]},
         {"role": "user",   "content": [{"type": "image", "image": <PIL>},
                                        {"type": "text", "text": instruction}]},
         {"role": "assistant", "content": "click(x=0.7310, y=0.1240)"}]

    The assistant content is the *canonical* serialization, never the raw
    dataset string, so the model is always trained on one fixed formatting.
    """
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append(
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]}
        )
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": example.instruction},
            ],
        }
    )
    messages.append({"role": "assistant", "content": serialize_action(example.action)})
    return messages


class GroundingSFTDataset(Dataset):
    """Lazily turns canonical grounding records into Qwen2.5-VL model inputs.

    Processing happens in ``__getitem__`` (not in ``__init__``) because the
    ``pixel_values`` of a few thousand screenshots do not fit in RAM.

    Examples whose encoded sequence exceeds ``max_length`` are skipped: they
    return ``None`` and :class:`~gui_post_training.collator.MultimodalSFTDataCollator`
    filters them out. ``num_skipped`` counts how many were dropped.
    """

    def __init__(
        self,
        jsonl_path: str,
        processor,
        max_length: Optional[int] = None,
        system_prompt: Optional[str] = GROUNDING_SYSTEM_PROMPT,
        limit: Optional[int] = None,
    ):
        self.processor = processor
        self.max_length = max_length
        self.system_prompt = system_prompt
        self.examples = load_grounding_jsonl(jsonl_path)
        if limit is not None:
            self.examples = self.examples[:limit]
        self.num_skipped = 0
        # Purely observational: accumulated in __getitem__ so that a run can
        # report how many image tokens its pixel budget actually cost.
        self._image_tokens_total = 0
        self._image_tokens_count = 0

    def __len__(self) -> int:
        return len(self.examples)

    @property
    def avg_image_tokens(self) -> Optional[float]:
        """Mean number of image tokens per successfully encoded sample."""
        if not self._image_tokens_count:
            return None
        return self._image_tokens_total / self._image_tokens_count

    def __getitem__(self, index: int) -> Optional[Dict[str, torch.Tensor]]:
        example = self.examples[index]
        image = load_image(example)
        messages = build_messages(example, image, self.system_prompt)
        encoded = encode_grounding_example(self.processor, messages, image, self.max_length)
        if encoded is None:
            self.num_skipped += 1
            logger.warning(
                "skipping example %s: encoded length exceeds max_length=%s",
                example.image_path,
                self.max_length,
            )
            return None
        grid = encoded["image_grid_thw"][0]
        # After patch merging the LLM consumes one token per 2x2 patch group.
        merge = int(getattr(self.processor.image_processor, "merge_size", 2))
        self._image_tokens_total += int(grid.prod().item()) // (merge * merge)
        self._image_tokens_count += 1
        return encoded
