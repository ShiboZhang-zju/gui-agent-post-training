"""Multimodal encoding + label masking + batch padding for Qwen2.5-VL grounding SFT.

This module owns the single most important correctness property of the whole
Milestone 1 pipeline: **the causal-LM loss is computed on the assistant action
tokens only**.

The masking strategy
--------------------
We do *not* trust the training library to do this for us. Instead we build two
strings from the same message list and let their difference define the
supervised region:

1. ``prompt_text``  - the conversation up to (and including) the
   ``<|im_start|>assistant\\n`` header, i.e. ``apply_chat_template(...,
   add_generation_prompt=True)`` applied to ``messages[:-1]``.
2. ``full_text``    - the same conversation *plus* the assistant answer and the
   closing ``<|im_end|>``.

Both strings go through the same Qwen2.5-VL processor, so both contain an
identically expanded ``<|image_pad|>`` block (the expansion depends only on the
image, which is the same). Therefore ``full_ids[:len(prompt_ids)] == prompt_ids``
holds, and we can mask with a plain slice:

    labels[:, :len(prompt_ids)] = -100

Everything before that boundary - the system prompt, the instruction text and
*all* image/pad tokens - is excluded from the loss. The supervised suffix is
``click(x=..., y=...)<|im_end|>[\\n]``: the model is also trained to emit the
end-of-turn token, which is what makes it stop at inference time.

We verify the prefix property at runtime (see :func:`encode_grounding_example`)
rather than assuming it, because a silent mismatch here would train the model
on the screenshot itself and produce a plausible-looking but wrong run.

Why not TRL's ``DataCollatorForCompletionOnlyLM``?
--------------------------------------------------
See ``docs/m1_gui_grounding.md``. In short: it locates the response by matching
a *fixed* token id sequence, which does not survive the dynamic
``<|image_pad|>`` expansion of Qwen2.5-VL.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import torch
from PIL import Image

IGNORE_INDEX = -100

# Keys the Qwen2.5-VL model needs in addition to the usual LM inputs.
VISION_KEYS = ("pixel_values", "image_grid_thw")


def build_prompt_text(processor, messages: Sequence[Dict[str, Any]]) -> str:
    """Render the *full* conversation up to the assistant header.

    Takes the complete message list (system + user + assistant) and drops the
    assistant turn. Use this when you have the whole conversation; if you
    already hold only the prompt turns, call
    :func:`render_prompt_only` instead.
    """
    return render_prompt_only(processor, list(messages)[:-1])


def render_prompt_only(processor, messages: Sequence[Dict[str, Any]]) -> str:
    """Render a message list that must NOT contain an assistant turn.

    The result ends with the ``<|im_start|>assistant\\n`` header, i.e. exactly
    what is fed to ``generate()`` at inference time.
    """
    messages = list(messages)
    if messages and messages[-1].get("role") == "assistant":
        raise ValueError(
            "render_prompt_only() received an assistant turn; pass the prompt "
            "turns only (e.g. messages[:-1]) or use build_prompt_text()."
        )
    return processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def build_full_text(processor, messages: Sequence[Dict[str, Any]]) -> str:
    """Render the complete conversation including the assistant answer."""
    return processor.apply_chat_template(
        list(messages), tokenize=False, add_generation_prompt=False
    )


def _prompt_length(processor, messages, image: Image.Image, full_text: str) -> int:
    """Number of leading tokens that belong to the prompt (must be masked).

    The image is processed twice on purpose (once for ``full_text``, once for
    ``prompt_text``). Both calls see the *same* image, so both expand
    ``<|image_pad|>`` to the same token count and the prefix property is exact.
    Reusing the already-computed ``pixel_values`` would require re-deriving the
    merge-size arithmetic by hand; for a teaching codebase we prefer the version
    that is obviously correct over the one that is ~2x faster at preprocessing.
    """
    prompt_text = build_prompt_text(processor, messages)
    if not full_text.startswith(prompt_text):
        raise ValueError(
            "prompt text is not a string prefix of the full text; the chat "
            "template changed and the masking strategy is no longer valid."
        )
    prompt_inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    return int(prompt_inputs["input_ids"].shape[1])


def encode_grounding_example(
    processor,
    messages: Sequence[Dict[str, Any]],
    image: Image.Image,
    max_length: Optional[int] = None,
) -> Optional[Dict[str, torch.Tensor]]:
    """Turn one (messages, screenshot) pair into model inputs + masked labels.

    ``messages`` MUST be a single-turn grounding conversation:
    ``[{"role": "user", ...}, {"role": "assistant", "content": "click(x=.., y=..)"}]``.

    Returns ``None`` when the encoded sequence is longer than ``max_length``.
    Truncation is deliberately *not* used: Qwen2.5-VL's processor would cut the
    token sequence while leaving ``pixel_values`` intact, desynchronising the
    two and producing a training crash that is very hard to diagnose. Dropping
    the rare over-long sample is the safer behaviour.
    """
    full_text = build_full_text(processor, messages)
    inputs = processor(text=[full_text], images=[image], return_tensors="pt")

    input_ids = inputs["input_ids"]
    seq_len = int(input_ids.shape[1])
    if max_length is not None and seq_len > max_length:
        return None

    prompt_len = _prompt_length(processor, messages, image, full_text)
    if prompt_len > seq_len:  # pragma: no cover - defensive
        raise ValueError(
            f"prompt ({prompt_len} tokens) is longer than the full sequence "
            f"({seq_len} tokens); refusing to build labels."
        )

    labels = input_ids.clone()
    labels[:, :prompt_len] = IGNORE_INDEX

    encoded: Dict[str, torch.Tensor] = {
        "input_ids": input_ids[0],
        "attention_mask": torch.ones(seq_len, dtype=torch.long),
        "labels": labels[0],
    }
    for key in VISION_KEYS:
        if key in inputs:
            encoded[key] = inputs[key]
    return encoded


def encode_grounding_prompt(
    processor,
    messages: Sequence[Dict[str, Any]],
    image: Image.Image,
) -> Dict[str, torch.Tensor]:
    """Encode an *unanswered* prompt for generation (no labels).

    ``messages`` must already be the prompt turns only - typically
    ``build_messages(...)[:-1]``. Used by the evaluator: we feed the user turn
    and let the model produce the ``click(...)`` call itself.
    """
    prompt_text = render_prompt_only(processor, messages)
    inputs = processor(text=[prompt_text], images=[image], return_tensors="pt")
    encoded: Dict[str, torch.Tensor] = {
        "input_ids": inputs["input_ids"],
        "attention_mask": torch.ones_like(inputs["input_ids"]),
    }
    for key in VISION_KEYS:
        if key in inputs:
            encoded[key] = inputs[key]
    return encoded


class MultimodalSFTDataCollator:
    """Pad a batch of per-example features into a Qwen2.5-VL batch.

    ``pixel_values`` for Qwen2.5-VL is a *flat* ``[total_patches, patch_dim]``
    tensor and ``image_grid_thw`` records how to split it per image, so images
    from different examples are simply concatenated along dim 0 (no padding of
    the vision tower input is needed or possible).
    """

    def __init__(self, pad_token_id: int, ignore_index: int = IGNORE_INDEX):
        self.pad_token_id = pad_token_id
        self.ignore_index = ignore_index

    def __call__(self, features: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        features = [f for f in features if f is not None]
        if not features:
            raise ValueError(
                "every example in this batch was dropped (all exceeded max_length). "
                "Raise max_length or lower max_pixels."
            )

        max_len = max(int(f["input_ids"].shape[0]) for f in features)
        batch_input_ids, batch_attention, batch_labels = [], [], []

        for feature in features:
            seq_len = int(feature["input_ids"].shape[0])
            pad_len = max_len - seq_len

            input_ids = feature["input_ids"]
            labels = feature["labels"]
            attention = torch.ones(seq_len, dtype=torch.long)

            if pad_len > 0:
                input_ids = torch.cat(
                    [input_ids, torch.full((pad_len,), self.pad_token_id, dtype=torch.long)]
                )
                labels = torch.cat(
                    [labels, torch.full((pad_len,), self.ignore_index, dtype=torch.long)]
                )
                attention = torch.cat([attention, torch.zeros(pad_len, dtype=torch.long)])

            batch_input_ids.append(input_ids)
            batch_labels.append(labels)
            batch_attention.append(attention)

        batch: Dict[str, torch.Tensor] = {
            "input_ids": torch.stack(batch_input_ids),
            "attention_mask": torch.stack(batch_attention),
            "labels": torch.stack(batch_labels),
        }
        for key in VISION_KEYS:
            if key in features[0]:
                batch[key] = torch.cat([f[key] for f in features], dim=0)
        return batch
