"""LoRA SFT for GUI grounding: screenshot + instruction -> ``click(x=.., y=..)``.

This is the thinnest possible trainer that still does the right thing for
Qwen2.5-VL:

* plain :class:`transformers.Trainer` - no custom training loop, no DeepSpeed,
  no FSDP, no Ray;
* :class:`~gui_post_training.collator.MultimodalSFTDataCollator` supplies
  ``pixel_values`` / ``image_grid_thw`` and the assistant-only ``labels``;
* PEFT/LoRA on the language-model projections.

We deliberately do **not** use TRL's ``SFTTrainer`` here. The installed TRL is
0.8.6, which predates multimodal SFT support: it has no ``assistant_only_loss``
/ ``completion_only_loss``, assumes a text-only dataset (``dataset_text_field``
/ ``formatting_func``), and would try to re-tokenize rows that already contain
``pixel_values``. See ``docs/m1_gui_grounding.md`` for the full reasoning.

Everything tunable lives in ``configs/sft/*.yaml``; this file only wires things
together.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

import torch
import yaml
from transformers import (
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
)

from .collator import MultimodalSFTDataCollator
from .dataset import (
    GROUNDING_SYSTEM_PROMPT,
    GroundingSFTDataset,
    build_processor as dataset_build_processor,
)

logger = logging.getLogger("train_sft")

# Fallbacks so the script also works with `python src/gui_post_training/train_sft.py`.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def load_config(path: str) -> Dict[str, Any]:
    """Read a run config. Every knob the trainer uses must come from here."""
    with open(path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    for required in ("model_name_or_path", "dataset_path", "output_dir"):
        if not config.get(required):
            raise ValueError(f"{path}: missing required key '{required}'")
    return config


def build_processor(config: Dict[str, Any]):
    """Instantiate the Qwen2.5-VL processor with the configured pixel budget."""
    return dataset_build_processor(
        config["model_name_or_path"],
        min_pixels=config.get("min_pixels"),
        max_pixels=config.get("max_pixels"),
    )


def build_model(config: Dict[str, Any]):
    """Load the VLM in the dtype implied by the config."""
    dtype = torch.bfloat16 if config.get("bf16", False) else torch.float32
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        config["model_name_or_path"],
        torch_dtype=dtype,
        attn_implementation=config.get("attn_implementation", "sdpa"),
    )


def build_lora(model, config: Dict[str, Any]):
    """Wrap the model in LoRA, or return it unchanged when LoRA is disabled."""
    lora_config = config.get("lora") or {}
    if not lora_config.get("enabled", True):
        logger.info("LoRA disabled -> full-parameter fine-tuning")
        return model

    from peft import LoraConfig, get_peft_model

    peft_config = LoraConfig(
        r=lora_config.get("r", 16),
        lora_alpha=lora_config.get("alpha", 32),
        lora_dropout=lora_config.get("dropout", 0.05),
        bias=lora_config.get("bias", "none"),
        task_type=lora_config.get("task_type", "CAUSAL_LM"),
        target_modules=lora_config.get(
            "target_modules",
            # Restricted to the language model on purpose: the vision tower uses
            # the same `gate_proj/up_proj/down_proj` names in its MLP, so a bare
            # suffix list would silently attach adapters there too.
            r"^model\.language_model\..*(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$",
        ),
    )
    model = get_peft_model(model, peft_config)
    logger.info("LoRA applied; trainable parameters:")
    model.print_trainable_parameters()
    return model


def build_training_arguments(config: Dict[str, Any]) -> TrainingArguments:
    """Map the YAML config onto ``TrainingArguments``."""
    return TrainingArguments(
        output_dir=config["output_dir"],
        seed=config.get("seed", 42),
        num_train_epochs=float(config.get("num_train_epochs", 1)),
        max_steps=int(config.get("max_steps", -1)),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 1)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 4)),
        learning_rate=float(config.get("learning_rate", 1e-4)),
        weight_decay=float(config.get("weight_decay", 0.0)),
        warmup_ratio=float(config.get("warmup_ratio", 0.03)),
        lr_scheduler_type=config.get("lr_scheduler_type", "cosine"),
        adam_beta2=float(config.get("adam_beta2", 0.95)),
        max_grad_norm=float(config.get("max_grad_norm", 1.0)),
        logging_steps=int(config.get("logging_steps", 1)),
        save_strategy=config.get("save_strategy", "steps"),
        save_steps=int(config.get("save_steps", 500)),
        save_total_limit=int(config.get("save_total_limit", 2)),
        eval_strategy=config.get("eval_strategy", "no"),
        bf16=bool(config.get("bf16", False)),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        optim=config.get("optim", "adamw_torch"),
        dataloader_num_workers=int(config.get("dataloader_num_workers", 0)),
        report_to=config.get("report_to", []),
        # Our batches carry `pixel_values` / `image_grid_thw`, which Trainer's
        # default column pruning does not understand.
        remove_unused_columns=False,
        label_names=["labels"],
        disable_tqdm=bool(config.get("disable_tqdm", False)),
    )


def parse_args(argv: Optional[list] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA SFT for GUI grounding.")
    parser.add_argument("--config", required=True, help="Path to a configs/sft/*.yaml file.")
    parser.add_argument(
        "--set",
        nargs="*",
        action="append",
        default=[],
        help="Override config values, e.g. --set max_steps=5 per_device_train_batch_size=1. "
        "Repeatable: every occurrence adds more overrides.",
    )
    return parser.parse_args(argv)


def apply_overrides(config: Dict[str, Any], overrides: list) -> Dict[str, Any]:
    """Apply ``key=value`` CLI overrides (values are YAML-parsed).

    ``overrides`` arrives as a list of groups (one per ``--set`` occurrence)
    because argparse uses ``action="append"``; flatten it first.
    """
    for group in overrides:
        for item in group:
            if "=" not in item:
                raise ValueError(f"invalid override {item!r}; expected key=value")
            key, raw = item.split("=", 1)
            config[key] = yaml.safe_load(raw)
    return config


def main(argv: Optional[list] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    config = apply_overrides(load_config(args.config), args.set)

    output_dir = config["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # Experiment convention: the exact config that produced a run is archived
    # next to its metrics, predictions and checkpoints.
    with open(os.path.join(output_dir, "config.yaml"), "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, sort_keys=False)

    system_prompt = config.get("system_prompt", GROUNDING_SYSTEM_PROMPT)
    processor = build_processor(config)

    train_dataset = GroundingSFTDataset(
        jsonl_path=config["dataset_path"],
        processor=processor,
        max_length=config.get("max_length"),
        system_prompt=system_prompt,
        limit=config.get("max_samples"),
    )
    logger.info("train dataset: %d samples", len(train_dataset))

    eval_dataset = None
    if config.get("eval_dataset_path") and os.path.exists(config["eval_dataset_path"]):
        eval_dataset = GroundingSFTDataset(
            jsonl_path=config["eval_dataset_path"],
            processor=processor,
            max_length=config.get("max_length"),
            system_prompt=system_prompt,
            limit=config.get("eval_max_samples"),
        )
        logger.info("eval dataset: %d samples", len(eval_dataset))

    model = build_model(config)
    model.config.use_cache = False
    model = build_lora(model, config)
    if config.get("gradient_checkpointing", False):
        # Required whenever LoRA + gradient checkpointing are combined: without
        # it the input embeddings carry no grad and the checkpointed segments
        # produce no gradients at all.
        model.enable_input_require_grads()

    training_args = build_training_arguments(config)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=MultimodalSFTDataCollator(pad_token_id=processor.tokenizer.pad_token_id),
        processing_class=processor,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    trainer.save_state()

    # Observational only - these do not affect training, they make the
    # resolution/cost trade-off reportable instead of anecdotal.
    peak_gpu_gb = None
    if torch.cuda.is_available():
        peak_gpu_gb = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)

    metrics_path = os.path.join(output_dir, "train_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as handle:
        json.dump(
            {
                "summary": result.metrics,
                "log_history": trainer.state.log_history,
                "num_train_samples": len(train_dataset),
                "num_skipped_samples": train_dataset.num_skipped,
                "avg_image_tokens_per_sample": train_dataset.avg_image_tokens,
                "peak_gpu_memory_gb": peak_gpu_gb,
                "config": config,
            },
            handle,
            indent=2,
        )
    logger.info("wrote %s", metrics_path)

    final_dir = os.path.join(output_dir, "checkpoint")
    trainer.save_model(final_dir)
    processor.save_pretrained(final_dir)
    logger.info("saved model + processor to %s", final_dir)

    if train_dataset.num_skipped:
        logger.warning(
            "%d samples exceeded max_length=%s and were skipped; "
            "raise max_length or lower max_pixels to keep them",
            train_dataset.num_skipped,
            config.get("max_length"),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
