#!/usr/bin/env python3
"""Inspect one grounding sample end-to-end through the Milestone 1 pipeline.

This is the tool to reach for when something smells wrong: it prints every
stage between the raw JSONL record and the tensors that reach the model, and
-- most importantly -- shows exactly **which tokens are masked out of the loss
and which tokens are supervised**, with the supervised tokens decoded back to
text so a human can eyeball them.

Run it after :mod:`scripts.prepare_aguvis_subset`::

    python scripts/inspect_sample.py \
        --dataset-path data/aguvis_grounding/train.jsonl --index 0
"""

from __future__ import annotations

import argparse
import os
import sys

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_REPO_ROOT, "src"))

from gui_post_training.collator import (  # noqa: E402
    IGNORE_INDEX,
    build_full_text,
    build_prompt_text,
    encode_grounding_example,
)
from gui_post_training.dataset import (  # noqa: E402
    GROUNDING_SYSTEM_PROMPT,
    build_messages,
    build_processor,
    load_grounding_jsonl,
    load_image,
)
from gui_post_training.actions import serialize_action  # noqa: E402

SEPARATOR = "=" * 78


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect one GUI grounding sample.")
    parser.add_argument("--dataset-path", required=True, help="Canonical grounding JSONL.")
    parser.add_argument("--index", type=int, default=0, help="Index of the sample to inspect.")
    parser.add_argument(
        "--model-name-or-path",
        default="Qwen/Qwen2.5-VL-3B-Instruct",
        help="Only the processor/tokenizer is downloaded from this repo (no weights).",
    )
    parser.add_argument("--min-pixels", type=int, default=None)
    parser.add_argument("--max-pixels", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--system-prompt", default=GROUNDING_SYSTEM_PROMPT)
    parser.add_argument(
        "--context",
        type=int,
        default=8,
        help="How many masked tokens to show immediately before the supervised region.",
    )
    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=1200,
        help="Truncate the printed prompt/full text after this many characters.",
    )
    return parser.parse_args(argv)


def _clip(text: str, limit: int) -> str:
    text = text.replace("<|image_pad|>", "<|image_pad|*N>")
    return text if len(text) <= limit else text[:limit] + f" ... [+{len(text) - limit} chars]"


def main(argv=None) -> int:
    args = parse_args(argv)

    examples = load_grounding_jsonl(args.dataset_path)
    if not 0 <= args.index < len(examples):
        raise SystemExit(f"--index {args.index} out of range (dataset has {len(examples)} samples)")
    example = examples[args.index]

    processor = build_processor(args.model_name_or_path, args.min_pixels, args.max_pixels)
    tokenizer = processor.tokenizer

    image = load_image(example)
    messages = build_messages(example, image, args.system_prompt)

    print(SEPARATOR)
    print("1. RAW EXAMPLE")
    print(SEPARATOR)
    print(f"jsonl            : {args.dataset_path}  [index {args.index}]")
    print(f"image path       : {example.image_path}")
    print(f"image size       : {image.size[0]} x {image.size[1]}  (mode={image.mode})")
    print(f"instruction      : {example.instruction!r}")
    print(f"gold action      : {serialize_action(example.action)}")
    print(f"metadata         : {example.metadata}")

    print()
    print(SEPARATOR)
    print("2. MULTIMODAL CHAT TEMPLATE")
    print(SEPARATOR)
    prompt_text = build_prompt_text(processor, messages)
    full_text = build_full_text(processor, messages)
    print("--- prompt (what the model sees at inference) ---")
    print(_clip(prompt_text, args.max_text_chars))
    print("--- full text (prompt + assistant answer, used for training) ---")
    print(_clip(full_text, args.max_text_chars))

    print()
    print(SEPARATOR)
    print("3. QWEN VL PROCESSOR OUTPUT")
    print(SEPARATOR)
    encoded = encode_grounding_example(processor, messages, image, args.max_length)
    if encoded is None:
        print(
            f"sample was DROPPED: encoded length exceeds max_length={args.max_length}. "
            "Raise --max-length or lower --max-pixels."
        )
        return 1

    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    total = int(input_ids.numel())
    supervised = [i for i in range(total) if labels[i].item() != IGNORE_INDEX]
    masked = total - len(supervised)
    first_supervised = supervised[0] if supervised else total

    print(f"input_ids shape   : {tuple(input_ids.shape)}")
    print(f"pixel_values      : {tuple(encoded['pixel_values'].shape)}  (num_patches x patch_dim)")
    print(f"image_grid_thw    : {encoded['image_grid_thw'].tolist()}")
    num_image_tokens = int((encoded["input_ids"] == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).sum())
    print(f"image pad tokens  : {num_image_tokens}")
    print(f"total tokens      : {total}")
    print(f"masked tokens     : {masked}  (labels == {IGNORE_INDEX})")
    print(f"supervised tokens : {len(supervised)}  (labels != {IGNORE_INDEX})")

    print()
    print(SEPARATOR)
    print("4. LOSS MASKING (token level)")
    print(SEPARATOR)
    start = max(0, first_supervised - args.context)
    end = min(total, first_supervised + len(supervised) + args.context)
    print(f"{'pos':>6}  {'token_id':>9}  {'loss':>6}  token")
    for position in range(start, end):
        token_id = int(input_ids[position])
        in_loss = labels[position].item() != IGNORE_INDEX
        token_text = repr(tokenizer.decode([token_id]))
        print(f"{position:>6}  {token_id:>9}  {'YES' if in_loss else 'no':>6}  {token_text}")
    if end < total:
        print(f"... {total - end} trailing tokens omitted (all masked padding, if any)")

    print()
    print(SEPARATOR)
    print("5. SUPERVISED (ASSISTANT) TOKENS, DECODED")
    print(SEPARATOR)
    supervised_ids = [int(input_ids[i]) for i in supervised]
    print(f"token ids : {supervised_ids}")
    print(f"decoded   : {tokenizer.decode(supervised_ids)!r}")
    print()
    print("This is the ONLY text the model is trained to produce for this sample.")
    print("It must be exactly the canonical action string plus the end-of-turn token.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
