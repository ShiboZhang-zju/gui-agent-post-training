"""Tests for multimodal encoding and assistant-only label masking.

This is the highest-value test file in Milestone 1: if the masking regresses,
the model is trained on screenshots and instructions instead of on the click
action, and the run still looks healthy (loss goes down, checkpoints are
written).
"""

from __future__ import annotations

import torch

import pytest

from conftest import write_image

from gui_post_training.actions import ClickAction, serialize_action
from gui_post_training.collator import (
    IGNORE_INDEX,
    MultimodalSFTDataCollator,
    build_full_text,
    build_prompt_text,
    encode_grounding_example,
    encode_grounding_prompt,
)
from gui_post_training.dataset import GROUNDING_SYSTEM_PROMPT, GroundingExample, build_messages


def make_example(tmp_path, synthetic_image, x=0.731, y=0.124, instruction="Click the search button"):
    image_path = write_image(synthetic_image, tmp_path / "images")
    return GroundingExample(
        image_path=str(image_path),
        instruction=instruction,
        action=ClickAction(x=x, y=y),
    )


def build(processor, example, image):
    return build_messages(example, image, GROUNDING_SYSTEM_PROMPT)


# --------------------------------------------------------------------------- #
# prompt / full text
# --------------------------------------------------------------------------- #


def test_prompt_text_is_a_prefix_of_full_text(processor, tmp_path, synthetic_image):
    example = make_example(tmp_path, synthetic_image)
    messages = build(processor, example, synthetic_image)
    prompt_text = build_prompt_text(processor, messages)
    full_text = build_full_text(processor, messages)

    assert full_text.startswith(prompt_text)
    # The supervised part is exactly the canonical action + end-of-turn token.
    assert full_text[len(prompt_text) :].startswith("click(x=0.7310, y=0.1240)<|im_end|>")


def test_prompt_text_does_not_leak_the_answer(processor, tmp_path, synthetic_image):
    """The prompt must not contain the gold action (that would trivialize the task)."""
    example = make_example(tmp_path, synthetic_image)
    messages = build(processor, example, synthetic_image)
    prompt_text = build_prompt_text(processor, messages)
    # The system prompt legitimately shows the *format*, so we check for the
    # actual target string rather than for any "click(x=" occurrence.
    assert serialize_action(example.action) not in prompt_text
    assert "<|im_start|>assistant\n" in prompt_text


# --------------------------------------------------------------------------- #
# assistant-only masking
# --------------------------------------------------------------------------- #


def test_only_assistant_tokens_are_supervised(processor, tmp_path, synthetic_image):
    example = make_example(tmp_path, synthetic_image)
    messages = build(processor, example, synthetic_image)
    encoded = encode_grounding_example(processor, messages, synthetic_image)

    input_ids = encoded["input_ids"]
    labels = encoded["labels"]
    assert input_ids.shape == labels.shape

    supervised = [int(input_ids[i]) for i in range(len(labels)) if labels[i].item() != IGNORE_INDEX]
    decoded = processor.tokenizer.decode(supervised)

    # The supervised region is exactly the canonical action + <|im_end|> (+ the
    # template's trailing newline).
    assert decoded.startswith(serialize_action(example.action))
    assert "<|im_end|>" in decoded
    # Nothing else leaks into the loss.
    assert "Click the search button" not in decoded
    assert "You are a helpful" not in decoded


def test_image_tokens_are_masked(processor, tmp_path, synthetic_image):
    messages = build(processor, make_example(tmp_path, synthetic_image), synthetic_image)
    encoded = encode_grounding_example(processor, messages, synthetic_image)

    image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    image_positions = (encoded["input_ids"] == image_token_id).nonzero(as_tuple=True)[0]
    assert len(image_positions) > 0, "expected the image placeholder to be expanded"
    for position in image_positions:
        assert encoded["labels"][position].item() == IGNORE_INDEX


def test_instruction_tokens_are_masked(processor, tmp_path, synthetic_image):
    messages = build(processor, make_example(tmp_path, synthetic_image), synthetic_image)
    encoded = encode_grounding_example(processor, messages, synthetic_image)
    labels = encoded["labels"]

    instruction_ids = processor.tokenizer(
        "Click the search button", add_special_tokens=False
    )["input_ids"]
    ids = encoded["input_ids"].tolist()
    # The instruction appears inside the prompt, so every occurrence is masked.
    found = False
    for start in range(len(ids) - len(instruction_ids) + 1):
        if ids[start : start + len(instruction_ids)] == instruction_ids:
            found = True
            assert all(labels[start + k].item() == IGNORE_INDEX for k in range(len(instruction_ids)))
    assert found, "instruction tokens not found in the encoded sequence"


def test_supervised_token_count_is_small_and_stable(processor, tmp_path, synthetic_image):
    """The action is ~20 tokens out of ~1000; masking must not silently invert."""
    messages = build(processor, make_example(tmp_path, synthetic_image), synthetic_image)
    encoded = encode_grounding_example(processor, messages, synthetic_image)
    labels = encoded["labels"]

    supervised = int((labels != IGNORE_INDEX).sum())
    assert 5 <= supervised <= 40
    assert supervised < len(labels) // 3


def test_changing_the_action_changes_the_supervised_tokens_only(
    processor, tmp_path, synthetic_image
):
    """Two samples that differ only in the target must share the masked prefix."""
    first = encode_grounding_example(
        processor, build(processor, make_example(tmp_path, synthetic_image, 0.1, 0.2), synthetic_image), synthetic_image
    )
    second = encode_grounding_example(
        processor, build(processor, make_example(tmp_path, synthetic_image, 0.9, 0.8), synthetic_image), synthetic_image
    )
    a, b = first["labels"].tolist(), second["labels"].tolist()
    assert len(a) == len(b)
    split = next(i for i, v in enumerate(a) if v != IGNORE_INDEX)
    assert a[:split] == b[:split] == [IGNORE_INDEX] * split
    assert a[split:] != b[split:]


def test_over_long_examples_are_dropped_not_truncated(processor, tmp_path, synthetic_image):
    messages = build(processor, make_example(tmp_path, synthetic_image), synthetic_image)
    assert encode_grounding_example(processor, messages, synthetic_image, max_length=16) is None


# --------------------------------------------------------------------------- #
# prompt-only encoding (used by the evaluator)
# --------------------------------------------------------------------------- #


def test_encode_grounding_prompt_has_no_labels(processor, tmp_path, synthetic_image):
    example = make_example(tmp_path, synthetic_image)
    messages = build(processor, example, synthetic_image)
    encoded = encode_grounding_prompt(processor, messages[:-1], synthetic_image)

    assert "labels" not in encoded
    assert encoded["input_ids"].dim() == 2 and encoded["input_ids"].shape[0] == 1
    decoded = processor.tokenizer.decode(encoded["input_ids"][0])
    # The user turn (image + instruction) is present ...
    assert "Click the search button" in decoded
    assert "<|vision_start|>" in decoded
    # ... the answer is not, and the header is open for generation.
    assert serialize_action(example.action) not in decoded
    assert decoded.rstrip().endswith("<|im_start|>assistant")
    assert int(encoded["attention_mask"].sum()) == encoded["input_ids"].shape[1]


def test_encode_grounding_prompt_rejects_assistant_turn(processor, tmp_path, synthetic_image):
    """Passing the full conversation would silently drop the user turn."""
    messages = build(processor, make_example(tmp_path, synthetic_image), synthetic_image)
    with pytest.raises(ValueError, match="assistant turn"):
        encode_grounding_prompt(processor, messages, synthetic_image)


# --------------------------------------------------------------------------- #
# batch padding
# --------------------------------------------------------------------------- #


def _collate(processor, features):
    return MultimodalSFTDataCollator(pad_token_id=processor.tokenizer.pad_token_id)(features)


def _features(processor, tmp_path, synthetic_image, specs):
    out = []
    for index, (x, y, instruction) in enumerate(specs):
        example = make_example(
            tmp_path, synthetic_image, x, y, instruction=instruction
        )
        write_image(synthetic_image, tmp_path / f"img{index}", f"{index:06d}.png")
        out.append(
            encode_grounding_example(
                processor, build(processor, example, synthetic_image), synthetic_image
            )
        )
    return out


def test_collator_pads_and_builds_attention_mask(processor, tmp_path, synthetic_image):
    specs = [(0.1, 0.2, "Click the search button"), (0.3, 0.4, "Open the menu")]
    batch = _collate(processor, _features(processor, tmp_path, synthetic_image, specs))

    input_ids = batch["input_ids"]
    assert input_ids.shape[0] == 2
    max_len = input_ids.shape[1]
    assert batch["attention_mask"].shape == input_ids.shape
    assert batch["labels"].shape == input_ids.shape

    for row in range(2):
        real = int(batch["attention_mask"][row].sum())
        assert real <= max_len
        # Padding is pad_token_id in input_ids and IGNORE_INDEX in labels.
        assert (input_ids[row, real:] == processor.tokenizer.pad_token_id).all()
        assert (batch["labels"][row, real:] == IGNORE_INDEX).all()
        assert (batch["attention_mask"][row, :real] == 1).all()


def test_collator_preserves_masking_after_padding(processor, tmp_path, synthetic_image):
    specs = [(0.1, 0.2, "Click the search button"), (0.3, 0.4, "Open the menu")]
    features = _features(processor, tmp_path, synthetic_image, specs)
    batch = _collate(processor, features)

    for row, feature in enumerate(features):
        length = len(feature["input_ids"])
        assert batch["labels"][row, :length].tolist() == feature["labels"].tolist()


def test_collator_concatenates_vision_tensors(processor, tmp_path, synthetic_image):
    specs = [(0.1, 0.2, "Click the search button"), (0.3, 0.4, "Open the menu")]
    features = _features(processor, tmp_path, synthetic_image, specs)
    batch = _collate(processor, features)

    expected_patches = sum(f["pixel_values"].shape[0] for f in features)
    assert batch["pixel_values"].shape[0] == expected_patches
    assert batch["pixel_values"].shape[1] == features[0]["pixel_values"].shape[1]
    # image_grid_thw keeps one row per image so the model can split the patches.
    assert batch["image_grid_thw"].shape == (2, 3)


def test_collator_drops_none_features(processor, tmp_path, synthetic_image):
    specs = [(0.1, 0.2, "Click the search button"), (0.3, 0.4, "Open the menu")]
    features = _features(processor, tmp_path, synthetic_image, specs)
    batch = _collate(processor, [features[0], None, features[1]])
    assert batch["input_ids"].shape[0] == 2


def test_collator_rejects_all_dropped_batch(processor):
    with pytest.raises(ValueError, match="max_length|max_pixels"):
        MultimodalSFTDataCollator(pad_token_id=processor.tokenizer.pad_token_id)([None, None])


def test_collator_output_is_directly_model_consumable(processor, tmp_path, synthetic_image):
    """Batch keys must match what Qwen2_5_VLForConditionalGeneration.forward takes."""
    specs = [(0.1, 0.2, "Click the search button"), (0.3, 0.4, "Open the menu")]
    batch = _collate(processor, _features(processor, tmp_path, synthetic_image, specs))
    assert set(batch) == {"input_ids", "attention_mask", "labels", "pixel_values", "image_grid_thw"}
    assert batch["input_ids"].dtype == torch.long
    assert batch["labels"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long
