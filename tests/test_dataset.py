"""Tests for the canonical dataset schema and the Aguvis -> canonical conversion."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from conftest import MODEL_ID, write_image
from PIL import Image

from gui_post_training.actions import ClickAction
from gui_post_training.dataset import (
    GROUNDING_SYSTEM_PROMPT,
    DatasetError,
    GroundingExample,
    build_messages,
    load_grounding_jsonl,
    save_grounding_jsonl,
)

# The data-prep script lives under scripts/ (added to sys.path by conftest).
from prepare_aguvis_subset import extract_click_turns  # noqa: E402


@pytest.fixture
def dataset_dir(tmp_path, synthetic_image):
    """A minimal canonical dataset: 2 samples sharing one screenshot."""
    write_image(synthetic_image, tmp_path / "images", "000000.png")
    records = [
        {
            "image": "images/000000.png",
            "instruction": "Click the search button",
            "action": {"type": "click", "x": 0.731, "y": 0.124},
            "metadata": {"source": "aguvis:omniact", "original_id": "omniact-0-0"},
        },
        {
            "image": "images/000000.png",
            "instruction": "Click the profile icon",
            "action": {"type": "click", "x": 0.5, "y": 0.5},
            "metadata": {"source": "aguvis:omniact", "original_id": "omniact-0-1"},
        },
    ]
    path = tmp_path / "train.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


# --------------------------------------------------------------------------- #
# loading the canonical schema
# --------------------------------------------------------------------------- #


def test_load_resolves_relative_image_paths(dataset_dir, tmp_path):
    examples = load_grounding_jsonl(str(dataset_dir))
    assert len(examples) == 2
    for example in examples:
        assert example.image_path == str(tmp_path / "images" / "000000.png")
        assert example.image_path.endswith("images/000000.png")


def test_load_parses_action_into_click_action(dataset_dir):
    example = load_grounding_jsonl(str(dataset_dir))[0]
    assert isinstance(example.action, ClickAction)
    assert example.action == ClickAction(x=0.731, y=0.124)
    assert example.action.type == "click"
    assert example.instruction == "Click the search button"
    assert example.metadata["source"] == "aguvis:omniact"


def test_save_then_load_round_trips(tmp_path, dataset_dir):
    examples = load_grounding_jsonl(str(dataset_dir))
    out = tmp_path / "sub" / "copy.jsonl"
    save_grounding_jsonl(examples, str(out))

    # Paths are stored relative to the jsonl, so the copy stays self-contained.
    with open(out, "r", encoding="utf-8") as handle:
        record = json.loads(handle.readline())
    assert record["image"] == "../images/000000.png"

    reloaded = load_grounding_jsonl(str(out))
    assert len(reloaded) == len(examples)
    for original, copy in zip(examples, reloaded):
        assert original.action == copy.action
        assert original.instruction == copy.instruction
        assert os.path.realpath(original.image_path) == os.path.realpath(copy.image_path)


def test_save_writes_paths_relative_to_the_jsonl_not_the_cwd(tmp_path, dataset_dir, monkeypatch):
    """Regression: a relative --output-dir must not leak into the records."""
    monkeypatch.chdir(tmp_path)
    examples = load_grounding_jsonl(str(dataset_dir))
    out = Path(tmp_path) / "nested" / "copy.jsonl"
    save_grounding_jsonl(examples, "nested/copy.jsonl")

    record = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert record["image"] == "../images/000000.png"
    # Reloading from the new location must point at the very same file.
    reloaded = load_grounding_jsonl(str(out))
    assert os.path.realpath(reloaded[0].image_path) == os.path.realpath(examples[0].image_path)


def test_bbox_is_none_without_metadata(dataset_dir):
    example = load_grounding_jsonl(str(dataset_dir))[0]
    assert example.bbox is None


def test_bbox_is_read_when_present(tmp_path, synthetic_image):
    write_image(synthetic_image, tmp_path / "images", "000001.png")
    path = tmp_path / "with_bbox.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(
            json.dumps(
                {
                    "image": "images/000001.png",
                    "instruction": "click it",
                    "action": {"type": "click", "x": 0.5, "y": 0.5},
                    "metadata": {"bbox": [0.4, 0.4, 0.6, 0.6]},
                }
            )
            + "\n"
        )
    assert load_grounding_jsonl(str(path))[0].bbox == [0.4, 0.4, 0.6, 0.6]


# --------------------------------------------------------------------------- #
# malformed records
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "record",
    [
        {"instruction": "click", "action": {"type": "click", "x": 0.5, "y": 0.5}},  # no image
        {"image": "a.png", "action": {"type": "click", "x": 0.5, "y": 0.5}},  # no instruction
        {"image": "a.png", "instruction": "click"},  # no action
        {"image": "a.png", "instruction": "click", "action": {"type": "drag"}},
        {"image": "a.png", "instruction": "click", "action": {"type": "click", "x": 5.0, "y": 0.5}},
        {"image": "a.png", "instruction": "", "action": {"type": "click", "x": 0.5, "y": 0.5}},
    ],
)
def test_malformed_records_raise(tmp_path, record):
    path = tmp_path / "bad.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    with pytest.raises(DatasetError):
        load_grounding_jsonl(str(path))


def test_invalid_json_raises(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("{not json}\n", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_grounding_jsonl(str(path))


def test_empty_file_raises(tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    with pytest.raises(DatasetError):
        load_grounding_jsonl(str(path))


# --------------------------------------------------------------------------- #
# Aguvis raw row -> canonical (instruction, action) pairs
# --------------------------------------------------------------------------- #


def test_extract_click_turns_keeps_only_clicks():
    texts = [
        {"user": "Click on 'More'", "assistant": "click(x=0.337, y=0.6483)"},
        {"user": "Double-click on 'Best'", "assistant": "double_click(x=0.4358, y=0.8844)"},
        {"user": "Drag to select", "assistant": "drag(from_coord=[0.1, 0.2], to_coord=[0.3, 0.4])"},
    ]
    pairs = extract_click_turns(texts)
    assert len(pairs) == 1
    instruction, action = pairs[0]
    assert instruction == "Click on 'More'"
    assert action == ClickAction(x=0.337, y=0.6483)


def test_extract_click_turns_handles_multiple_turns():
    texts = [
        {"user": "click on the mike", "assistant": "click(x=0.9319, y=0.0656)"},
        {"user": "click on the send", "assistant": "click(x=0.5, y=0.5)"},
    ]
    assert len(extract_click_turns(texts)) == 2


def test_extract_click_turns_rejects_garbage():
    assert extract_click_turns(None) == []
    assert extract_click_turns("not a list") == []
    assert extract_click_turns([{"user": "hi"}]) == []
    assert extract_click_turns([{"user": "hi", "assistant": "click(x=oops, y=0.5)"}]) == []


# --------------------------------------------------------------------------- #
# message construction
# --------------------------------------------------------------------------- #


def test_build_messages_structure(tmp_path, synthetic_image):
    image_path = write_image(synthetic_image, tmp_path / "images")
    example = GroundingExample(
        image_path=str(image_path),
        instruction="Click the search button",
        action=ClickAction(x=0.731, y=0.124),
    )
    image = synthetic_image
    messages = build_messages(example, image, GROUNDING_SYSTEM_PROMPT)

    assert [m["role"] for m in messages] == ["system", "user", "assistant"]

    user_content = messages[1]["content"]
    assert user_content[0]["type"] == "image"
    assert user_content[0]["image"] is image
    assert user_content[1] == {"type": "text", "text": "Click the search button"}

    # The assistant target is always the canonical string, never a raw variant.
    assert messages[2]["content"] == "click(x=0.7310, y=0.1240)"


def test_processor_pixel_budget_is_actually_applied(tmp_path, synthetic_image):
    """Regression: passing min_pixels=None silently resets max_pixels too.

    `AutoProcessor.from_pretrained(min_pixels=None, max_pixels=401408)` ignores
    *both* values in transformers 4.57, so a screenshot balloons from ~480 to
    ~2700 image tokens. `build_processor` must forward only the keys that are
    set. We assert on the image grid, not on the processor attribute, because
    the attribute can look right while the resize config does not.
    """
    from gui_post_training.dataset import build_processor

    image_path = write_image(synthetic_image, tmp_path / "images")
    image = Image.open(str(image_path)).convert("RGB")

    tiny = build_processor(MODEL_ID, max_pixels=28 * 28 * 16)
    big = build_processor(MODEL_ID, max_pixels=28 * 28 * 256)
    tiny_tokens = int(tiny.image_processor(images=[image], return_tensors="pt")["image_grid_thw"].prod() // 4)
    big_tokens = int(big.image_processor(images=[image], return_tensors="pt")["image_grid_thw"].prod() // 4)
    assert tiny_tokens < big_tokens

    unbounded = build_processor(MODEL_ID)
    unbounded_tokens = int(
        unbounded.image_processor(images=[image], return_tensors="pt")["image_grid_thw"].prod() // 4
    )
    assert tiny_tokens <= unbounded_tokens


def test_build_messages_without_system_prompt(tmp_path, synthetic_image):
    image_path = write_image(synthetic_image, tmp_path / "images")
    example = GroundingExample(
        image_path=str(image_path), instruction="go", action=ClickAction(x=0.5, y=0.5)
    )
    messages = build_messages(example, synthetic_image, None)
    assert [m["role"] for m in messages] == ["user", "assistant"]
