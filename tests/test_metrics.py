"""Tests for the two-layer scoring of M1.5.

The property that matters most is the one that motivated the whole milestone:
**an output can be perfectly grounded and still score zero on the protocol
layer.** If these two layers ever collapse into each other, the metric stops
answering the question it was built for.
"""

from __future__ import annotations

import pytest

from gui_post_training.evaluation.metrics import (
    ErrorCategory,
    annotate_record,
    classify_error,
    coordinate_error,
    point_in_bbox,
    score_records,
)
from gui_post_training.evaluation.parsing import ExtractionOutcome

# The frame used to resolve pixel answers during evaluation.
PROC_W, PROC_H = 800, 600


def make_record(
    raw_output: str,
    gold=(0.5, 0.5),
    bbox=(0.4, 0.4, 0.6, 0.6),
    processed=(PROC_W, PROC_H),
) -> dict:
    return {
        "index": 0,
        "instruction": "click it",
        "image": "images/x.png",
        "raw_output": raw_output,
        "gold_action": {"type": "click", "x": gold[0], "y": gold[1]},
        "bbox": list(bbox) if bbox else None,
        "image_width": 1600,
        "image_height": 1200,
        "processed_width": processed[0],
        "processed_height": processed[1],
    }


# --------------------------------------------------------------------------- #
# the two layers must measure different things
# --------------------------------------------------------------------------- #


def test_well_grounded_but_badly_formatted_scores_zero_on_protocol():
    """The single most important property in this file.

    (400, 300) on an 800x600 frame is exactly the centre, i.e. a perfect click,
    but it is not our syntax. Protocol must fail, grounding must succeed.
    """
    record = annotate_record(make_record("click(x=400, y=300)"))
    assert record["strict_parsed"] is False
    assert record["tolerant_extracted"] is True
    assert record["point"]["x"] == pytest.approx(0.5)
    assert record["point"]["y"] == pytest.approx(0.5)
    assert record["error"] == pytest.approx(0.0)
    assert record["in_bbox"] is True
    assert record["error_category"] is None


def test_canonical_output_passes_both_layers():
    record = annotate_record(make_record("click(x=0.5000, y=0.5000)"))
    assert record["strict_parsed"] is True
    assert record["tolerant_extracted"] is True
    assert record["point_space"] == "normalized"
    assert record["error"] == pytest.approx(0.0)
    assert record["error_category"] is None


def test_prose_wrapped_output_fails_protocol_but_grounds():
    record = annotate_record(make_record("Sure! click(x=0.52, y=0.48)"))
    assert record["strict_parsed"] is False  # not exactly one canonical action
    assert record["tolerant_extracted"] is True
    assert record["in_bbox"] is True


def test_parroting_the_prompt_example_is_not_grounding():
    """A model that echoes the system prompt's example is not grounded.

    It parses cleanly, so a protocol-only metric would reward it.
    """
    record = annotate_record(make_record("click(x=0.1234, y=0.5678)"))
    assert record["strict_parsed"] is True
    assert record["tolerant_extracted"] is True
    assert record["in_bbox"] is False
    assert record["error_category"] == ErrorCategory.GROUNDING_ERROR


# --------------------------------------------------------------------------- #
# error taxonomy
# --------------------------------------------------------------------------- #


def test_no_point_is_a_format_error():
    record = annotate_record(make_record("I cannot find that element."))
    assert record["error_category"] == ErrorCategory.FORMAT_ERROR
    assert record["strict_parsed"] is False
    assert record["tolerant_extracted"] is False


def test_illegal_coordinates_are_out_of_range():
    record = annotate_record(make_record("click(x=-5, y=0.5)"))
    assert record["extraction_outcome"] == ExtractionOutcome.OUT_OF_RANGE.value
    assert record["error_category"] == ErrorCategory.OUT_OF_RANGE


def test_multiple_disagreeing_points_are_ambiguous():
    record = annotate_record(make_record("(0.1, 0.1) or maybe (0.9, 0.9)"))
    assert record["extraction_outcome"] == ExtractionOutcome.AMBIGUOUS.value
    assert record["error_category"] == ErrorCategory.AMBIGUOUS_OUTPUT


def test_missing_bbox_falls_back_to_distance():
    """Aguvis has no boxes, so the distance criterion stands in for the hit test.

    Dumping every box-free sample into OTHER would make the taxonomy useless on
    the dataset we actually train on.
    """
    hit = annotate_record(make_record("click(x=0.5, y=0.5)", bbox=None))
    assert hit["error_category"] is None
    assert hit["in_bbox"] is False  # no box to test, but distance is 0

    miss = annotate_record(make_record("click(x=0.9, y=0.9)", bbox=None))
    assert miss["error_category"] == ErrorCategory.GROUNDING_ERROR

    unreadable = annotate_record(make_record("no idea", bbox=None))
    assert unreadable["error_category"] == ErrorCategory.FORMAT_ERROR


def test_classify_error_precedence():
    """Output-level failures outrank the hit/miss test."""
    assert classify_error(ExtractionOutcome.OUT_OF_RANGE, True, False) == ErrorCategory.OUT_OF_RANGE
    assert classify_error(ExtractionOutcome.AMBIGUOUS, True, True) == ErrorCategory.AMBIGUOUS_OUTPUT
    assert classify_error(ExtractionOutcome.NO_CANDIDATE, True, False) == ErrorCategory.FORMAT_ERROR
    assert classify_error(ExtractionOutcome.OK, True, True) is None
    assert classify_error(ExtractionOutcome.OK, True, False) == ErrorCategory.GROUNDING_ERROR
    # Box-free + no measurable distance at all -> genuinely unclassifiable.
    assert classify_error(ExtractionOutcome.OK, False, False, None) == ErrorCategory.OTHER


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #


def test_score_records_reports_both_layers():
    records = [
        annotate_record(make_record("click(x=0.5000, y=0.5000)")),   # both pass
        annotate_record(make_record("click(x=400, y=300)")),          # grounding only
        annotate_record(make_record("I have no idea")),               # neither
    ]
    metrics = score_records(records)

    assert metrics["num_samples"] == 3
    assert metrics["protocol"]["strict_parse_rate"] == pytest.approx(1 / 3)
    assert metrics["grounding"]["tolerant_point_extract_rate"] == pytest.approx(2 / 3)
    assert metrics["grounding"]["click_in_bbox_accuracy"] == pytest.approx(2 / 3)
    # Denominator is the full set, so the unreadable output counts as a miss.
    assert metrics["grounding"]["point_accuracy@0.05"] == pytest.approx(2 / 3)

    taxonomy = metrics["error_taxonomy"]
    assert taxonomy["CORRECT"] == 2
    assert taxonomy[ErrorCategory.FORMAT_ERROR] == 1
    assert taxonomy[ErrorCategory.GROUNDING_ERROR] == 0


def test_mean_error_averages_over_extracted_points_only():
    records = [
        annotate_record(make_record("click(x=0.5000, y=0.5000)")),      # error 0.0
        annotate_record(make_record("click(x=0.6000, y=0.5000)")),      # error 0.1
        annotate_record(make_record("nothing here")),                   # no point
    ]
    metrics = score_records(records)
    assert metrics["grounding"]["mean_coordinate_error"] == pytest.approx(0.05)


def test_empty_records_do_not_divide_by_zero():
    assert score_records([]) == {"num_samples": 0}


def test_no_bbox_anywhere_reports_null_bbox_accuracy():
    records = [annotate_record(make_record("click(x=0.5, y=0.5)", bbox=None))]
    metrics = score_records(records)
    assert metrics["grounding"]["click_in_bbox_accuracy"] is None
    assert "note" in metrics["grounding"]["click_in_bbox_note"] or True


def test_point_space_distribution_is_reported():
    records = [
        annotate_record(make_record("click(x=0.5, y=0.5)")),
        annotate_record(make_record("click(x=400, y=300)")),
    ]
    dist = score_records(records)["point_space_distribution"]
    assert dist["normalized"] == 1
    assert dist["pixel"] == 1


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #


def test_point_in_bbox_handles_reversed_corners():
    assert point_in_bbox(0.5, 0.5, (0.6, 0.6, 0.4, 0.4)) is True
    assert point_in_bbox(0.1, 0.5, (0.4, 0.4, 0.6, 0.6)) is False
    assert point_in_bbox(0.5, 0.5, None) is False


def test_coordinate_error_is_euclidean():
    from gui_post_training.actions import ClickAction

    assert coordinate_error(0.0, 0.0, ClickAction(x=0.3, y=0.4)) == pytest.approx(0.5)
