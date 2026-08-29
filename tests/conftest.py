"""Shared fixtures for the Milestone 1 test suite.

Only the Qwen2.5-VL **processor** (tokenizer + image processor configs, ~11 MB)
is fetched from the Hub - never the model weights. It is required to test the
multimodal chat template and the label masking for real, and it is cached by
``huggingface_hub`` after the first run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"

# Keep test images tiny so the vision tower produces very few patches.
MIN_PIXELS = 28 * 28 * 4
MAX_PIXELS = 28 * 28 * 16


@pytest.fixture(scope="session")
def processor():
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(MODEL_ID, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS)


@pytest.fixture
def synthetic_image():
    """A tiny deterministic screenshot stand-in."""
    image = Image.new("RGB", (240, 160), (210, 210, 210))
    # Draw a rough "button" so the image is not a flat constant (which would
    # make some resize/normalize paths degenerate).
    for x in range(40, 100):
        for y in range(30, 60):
            image.putpixel((x, y), (30, 80, 200))
    return image


def write_image(image: Image.Image, directory: Path, name: str = "000000.png") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    image.save(path, format="PNG")
    return path
