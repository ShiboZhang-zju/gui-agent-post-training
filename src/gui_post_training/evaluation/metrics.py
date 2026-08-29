"""Shared two-layer scoring for the grounding evaluators.

Milestone 1.5 exists because a single `parse_success_rate` conflated two
different capabilities. So every evaluator reports two bundles computed from the
same raw outputs:

**Protocol layer** (`strict_parse_rate`)
    Does the output obey the exact contract the model was trained on,
    `click(x=0.1234, y=0.5678)`? Uses `actions.parse_action`, which requires the
    whole string to be one canonical action. This is what a rule-based reward in
    M3/M4 will use, and it is the thing SFT is directly optimising.

**Grounding layer** (`tolerant_point_extract_rate`, distance metrics, bbox hits)
    Did the model point at the right element? Uses
    `parsing.extract_point_tolerant`, which accepts whatever point-like output
    the model produced. This is what we actually care about, and it is measured
    identically for base and SFT.

The gap between the two layers is the answer to "how much of the improvement was
just formatting?".
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

from ..actions import ClickAction, try_parse_action
from .parsing import (
    CoordinateSpace,
    ExtractionOutcome,
    extract_point_with_reason,
)

__all__ = [
    "ACCURACY_THRESHOLDS",
    "ErrorCategory",
    "classify_error",
    "point_in_bbox",
    "coordinate_error",
    "score_records",
]


#: Distance thresholds (normalized units) reported as point_accuracy@<t>.
ACCURACY_THRESHOLDS = (0.05, 0.10)


class ErrorCategory:
    """Simple, hand-checkable failure classes.

    Deliberately mechanical: each category is decided by one boolean test on
    data that is already in `predictions.jsonl`, so a human can re-derive any
    count without re-running the model.
    """

    FORMAT_ERROR = "FORMAT_ERROR"            # no point could be recovered at all
    GROUNDING_ERROR = "GROUNDING_ERROR"      # a point was recovered, but it missed
    OUT_OF_RANGE = "OUT_OF_RANGE"            # coordinates are not legal
    AMBIGUOUS_OUTPUT = "AMBIGUOUS_OUTPUT"    # several disagreeing points
    OTHER = "OTHER"                          # e.g. no ground-truth box to test against
    NONE = None                              # correct sample, not an error


def point_in_bbox(x: float, y: float, bbox: Optional[Sequence[float]]) -> bool:
    """Whether a normalized point falls inside normalized ``[x0, y0, x1, y1]``."""
    if bbox is None or len(bbox) != 4:
        return False
    x0, y0, x1, y1 = bbox
    return min(x0, x1) <= x <= max(x0, x1) and min(y0, y1) <= y <= max(y0, y1)


def coordinate_error(x: float, y: float, gold: ClickAction) -> float:
    """Normalized Euclidean distance from the predicted point to the gold point."""
    return math.hypot(x - gold.x, y - gold.y)


#: Distance used *only* for datasets without bounding boxes (Aguvis), where
#: there is no box to test the point against. Never used on ScreenSpot-v2.
NO_BBOX_HIT_THRESHOLD = 0.10


def classify_error(
    outcome: ExtractionOutcome,
    has_bbox: bool,
    in_bbox: bool,
    error: Optional[float] = None,
) -> Optional[str]:
    """Map an extraction outcome onto the error taxonomy.

    Order matters: OUT_OF_RANGE and AMBIGUOUS are properties of the *output*,
    so they take precedence over "did it hit the target".

    On box-free datasets (Aguvis) there is no box to test, so the distance
    criterion is used as a documented stand-in instead of dumping every sample
    into OTHER - which would make the taxonomy useless there.
    """
    if outcome is ExtractionOutcome.NO_CANDIDATE:
        return ErrorCategory.FORMAT_ERROR
    if outcome is ExtractionOutcome.OUT_OF_RANGE:
        return ErrorCategory.OUT_OF_RANGE
    if outcome is ExtractionOutcome.AMBIGUOUS:
        return ErrorCategory.AMBIGUOUS_OUTPUT
    if has_bbox:
        return ErrorCategory.NONE if in_bbox else ErrorCategory.GROUNDING_ERROR
    if error is None:
        return ErrorCategory.OTHER
    return ErrorCategory.NONE if error <= NO_BBOX_HIT_THRESHOLD else ErrorCategory.GROUNDING_ERROR


def annotate_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Add the per-sample derived fields both evaluators report on.

    Mutates and returns `record`. The extractor is given the **processed**
    image size, i.e. the resolution the vision tower actually saw - see
    `docs/m1_5_grounding_evaluation.md` for the calibration that established
    this is the frame pixel-space answers live in.
    """
    raw_output = record["raw_output"]

    # --- protocol layer: the strict contract we trained on -----------------
    strict = try_parse_action(raw_output)
    record["strict_parsed"] = strict is not None
    record["strict_action"] = strict.as_dict() if strict else None

    # --- grounding layer: whatever point the model actually gave us --------
    point, outcome = extract_point_with_reason(
        raw_output, record.get("processed_width"), record.get("processed_height")
    )
    record["tolerant_extracted"] = point is not None
    record["extraction_outcome"] = outcome.value
    record["point"] = {"x": round(point.x, 6), "y": round(point.y, 6)} if point else None
    record["point_space"] = point.space.value if point else None
    record["point_raw"] = list(point.raw) if point else None

    # --- correctness -------------------------------------------------------
    gold = record["gold_action"]
    record["error"] = (
        round(coordinate_error(point.x, point.y, ClickAction(x=gold["x"], y=gold["y"])), 6)
        if point else None
    )
    record["in_bbox"] = (
        point_in_bbox(point.x, point.y, record.get("bbox")) if point else False
    )

    has_bbox = record.get("bbox") is not None
    record["error_category"] = classify_error(
        outcome, has_bbox, record["in_bbox"], record["error"]
    )
    record["correct"] = record["error_category"] is None
    return record


def score_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate annotated records into the two-layer metric bundle."""
    total = len(records)
    if total == 0:
        return {"num_samples": 0}

    n_strict = sum(1 for r in records if r["strict_parsed"])
    with_point = [r for r in records if r["tolerant_extracted"]]
    n_points = len(with_point)

    # --- protocol ----------------------------------------------------------
    protocol: Dict[str, Any] = {
        "strict_parse_rate": round(n_strict / total, 6),
        "num_strict_parsed": n_strict,
    }

    # --- grounding ---------------------------------------------------------
    grounding: Dict[str, Any] = {
        "tolerant_point_extract_rate": round(n_points / total, 6),
        "num_points_extracted": n_points,
        "mean_coordinate_error": (
            round(sum(r["error"] for r in with_point) / n_points, 6)
            if n_points else None
        ),
    }
    for threshold in ACCURACY_THRESHOLDS:
        hits = sum(1 for r in with_point if r["error"] <= threshold)
        # Denominator is the full set: an unreadable output is a miss.
        grounding[f"point_accuracy@{threshold}"] = round(hits / total, 6)

    scored_bbox = [r for r in records if r.get("bbox") is not None]
    if scored_bbox:
        bbox_hits = sum(1 for r in scored_bbox if r["in_bbox"])
        grounding["click_in_bbox_accuracy"] = round(bbox_hits / len(scored_bbox), 6)
        grounding["click_in_bbox_num_scored"] = len(scored_bbox)
    else:
        grounding["click_in_bbox_accuracy"] = None
        grounding["click_in_bbox_note"] = (
            "no bounding boxes in this dataset; metric deliberately not computed"
        )

    # --- error taxonomy ----------------------------------------------------
    taxonomy = {
        category: 0
        for category in (
            ErrorCategory.FORMAT_ERROR,
            ErrorCategory.GROUNDING_ERROR,
            ErrorCategory.OUT_OF_RANGE,
            ErrorCategory.AMBIGUOUS_OUTPUT,
            ErrorCategory.OTHER,
        )
    }
    n_correct = 0
    for record in records:
        category = record["error_category"]
        if category is None:
            n_correct += 1
        else:
            taxonomy[category] += 1
    taxonomy["CORRECT"] = n_correct

    space_counts: Dict[str, int] = {}
    for record in with_point:
        space = record.get("point_space") or "unknown"
        space_counts[space] = space_counts.get(space, 0) + 1

    return {
        "num_samples": total,
        "protocol": protocol,
        "grounding": grounding,
        "error_taxonomy": taxonomy,
        "point_space_distribution": space_counts,
    }


def breakdown_by(records: List[Dict[str, Any]], key: str) -> Dict[str, Any]:
    """Per-group metrics (e.g. by ScreenSpot split) for a fairer comparison."""
    groups: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get(key, "unknown")), []).append(record)
    return {
        name: {
            "num_samples": len(items),
            "strict_parse_rate": score_records(items)["protocol"]["strict_parse_rate"],
            "tolerant_point_extract_rate": (
                score_records(items)["grounding"]["tolerant_point_extract_rate"]
            ),
            "click_in_bbox_accuracy": score_records(items)["grounding"].get(
                "click_in_bbox_accuracy"
            ),
        }
        for name, items in sorted(groups.items())
    }


def space_label(space: Optional[str]) -> str:
    """Human-readable name for a coordinate space value."""
    if space == CoordinateSpace.NORMALIZED.value:
        return "normalized [0,1]"
    if space == CoordinateSpace.NORMALIZED_1000.value:
        return "normalized [0,1000]"
    if space == CoordinateSpace.PIXEL.value:
        return "pixel (processed frame)"
    return "n/a"
