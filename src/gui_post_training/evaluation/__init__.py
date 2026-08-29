"""Evaluation-only helpers.

Everything here is used to *score* model output, never to build training
targets. The distinction matters: `gui_post_training.actions` defines the
contract the model is trained to obey, while this package defines how
tolerantly we are willing to read whatever the model actually emitted.
"""

from .parsing import (
    CoordinateSpace,
    ExtractedPoint,
    ExtractionOutcome,
    extract_point_tolerant,
    extract_point_with_reason,
    normalize_to_unit,
)

__all__ = [
    "CoordinateSpace",
    "ExtractedPoint",
    "ExtractionOutcome",
    "extract_point_tolerant",
    "extract_point_with_reason",
    "normalize_to_unit",
]
