"""Shared generation loop for the grounding evaluators.

Both evaluators (`eval_grounding`, `eval_screenspot`) and both model variants
(base, SFT) go through this one code path. That is deliberate: the whole point
of M1.5 is to answer "did grounding improve, or only formatting?", which is
unanswerable if the two models are measured by different code.

Nothing here computes metrics - it only turns (screenshot, instruction) pairs
into raw model text.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from ..collator import encode_grounding_prompt
from ..dataset import GroundingExample, build_messages, load_image

logger = logging.getLogger("evaluation.runner")


@dataclass
class GenerationConfig:
    """Everything that must match between two models being compared."""

    system_prompt: str
    max_new_tokens: int = 32
    device: str = "cpu"


def load_eval_model(model_name_or_path: str, adapter_path: Optional[str], device: str):
    """Load the base VLM and, when given, attach a LoRA adapter on top."""
    from transformers import Qwen2_5_VLForConditionalGeneration

    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    # `trainer.save_model()` on a PEFT model writes the adapter only, so a
    # checkpoint directory is either an adapter or a full model.
    if adapter_path and os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        logger.info("loading base %s + LoRA adapter %s", model_name_or_path, adapter_path)
        # Merge in fp32 even when we end up evaluating in bf16: the adapter
        # delta is small relative to the base weight, and adding it *after*
        # rounding the base to bf16 would round much of the fine-tuning away.
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name_or_path, torch_dtype=torch.float32, attn_implementation="sdpa"
        )
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
        # Merging is exact for inference (W' = W + B@A * scaling). It is done
        # here because a *live* adapter makes generation on this stack
        # pathologically slow - measured at >9 minutes for one ScreenSpot
        # sample versus ~2 s merged - a runtime artefact, not a model property.
        logger.info("merging LoRA adapter into the base weights (fp32)")
        model = model.merge_and_unload()
        model = model.to(dtype)
    else:
        source = adapter_path or model_name_or_path
        logger.info("loading full model %s", source)
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            source, torch_dtype=dtype, attn_implementation="sdpa"
        )

    model.config.use_cache = True
    model.eval()
    model = model.to(device)

    # `PeftModel.from_pretrained` raises the *root* logger's level to WARNING
    # (verified: root.level goes 20 -> 30 across that call), which silences
    # every INFO message for the rest of the process. Without this, an SFT
    # evaluation runs silently while a base-model run logs normally, which is
    # indistinguishable from a hang.
    if logging.getLogger().level > logging.INFO:
        logging.getLogger().setLevel(logging.INFO)
    return model


@torch.no_grad()
def generate_raw_output(
    model,
    processor,
    example: GroundingExample,
    config: GenerationConfig,
) -> Tuple[str, Tuple[int, int]]:
    """Run one sample and return ``(raw_text, (processed_h, processed_w))``.

    ``processed_h/w`` is the size of the image *after* the processor's
    smart-resize, i.e. the resolution the vision tower actually saw. It is
    returned because it is the coordinate frame a pixel-space answer is most
    likely to live in, and both evaluators need it to resolve such answers.
    """
    image = load_image(example)
    messages = build_messages(example, image, config.system_prompt)
    # Drop the assistant turn: the model must produce the action itself.
    inputs = encode_grounding_prompt(processor, messages[:-1], image)
    inputs = {key: value.to(config.device) for key, value in inputs.items()}

    generated = model.generate(
        **inputs,
        max_new_tokens=config.max_new_tokens,
        do_sample=False,
        pad_token_id=processor.tokenizer.pad_token_id,
    )
    prompt_len = int(inputs["input_ids"].shape[1])
    completion = generated[0][prompt_len:]
    text = processor.tokenizer.decode(completion, skip_special_tokens=True).strip()

    grid = inputs["image_grid_thw"][0]
    patch = int(getattr(processor.image_processor, "patch_size", 14))
    processed = (int(grid[1]) * patch, int(grid[2]) * patch)  # (h, w)
    return text, processed


def original_image_size(example: GroundingExample) -> Tuple[Optional[int], Optional[int]]:
    """(width, height) of the on-disk screenshot, from metadata when available."""
    width = example.metadata.get("width")
    height = example.metadata.get("height")
    if width and height:
        return int(width), int(height)
    image = load_image(example)
    return image.size


def run_predictions(
    model,
    processor,
    examples: List[GroundingExample],
    config: GenerationConfig,
    dataset_path: str,
    experiment_label: str = "model",
) -> List[Dict[str, Any]]:
    """Generate an answer for every example and return raw per-sample records."""
    root = os.path.dirname(os.path.abspath(dataset_path))
    records: List[Dict[str, Any]] = []

    for index, example in enumerate(examples):
        raw_output, processed = generate_raw_output(model, processor, example, config)
        width, height = original_image_size(example)

        record: Dict[str, Any] = {
            "index": index,
            "instruction": example.instruction,
            "image": os.path.relpath(example.image_path, root),
            "raw_output": raw_output,
            "gold_action": example.action.as_dict(),
            "bbox": list(example.bbox) if example.bbox else None,
            "image_width": width,
            "image_height": height,
            "processed_width": processed[1],
            "processed_height": processed[0],
            # Propagated so both evaluators can break results down the same way.
            "source": example.metadata.get("source"),
            "split": example.metadata.get("split"),
        }
        records.append(record)
        logger.info(
            "[%s %d/%d] %s | raw=%r",
            experiment_label, index + 1, len(examples),
            example.instruction[:60], raw_output[:80],
        )

    return records
