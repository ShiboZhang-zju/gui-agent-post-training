"""Tests for the tolerant point extractor.

The important property under test is not "does it find a point" but "does it
refuse when it should". An extractor that always guesses would make the base
model look better than it is, which is the exact mistake this module exists to
avoid.
"""

from __future__ import annotations

import pytest

from gui_post_training.evaluation.parsing import (
    CoordinateSpace,
    ExtractionOutcome,
    extract_point_tolerant,
    extract_point_with_reason,
    normalize_to_unit,
)

# A realistic desktop screenshot size; bigger than 1000 on the long side so that
# pixel and 0-1000 readings genuinely differ.
W, H = 1440, 900


def point_of(text, w=W, h=H):
    """Return (x, y) or None."""
    result = extract_point_tolerant(text, w, h)
    return None if result is None else (round(result.x, 4), round(result.y, 4))


def space_of(text, w=W, h=H):
    result = extract_point_tolerant(text, w, h)
    return None if result is None else result.space


# --------------------------------------------------------------------------- #
# the formats called out in the spec
# --------------------------------------------------------------------------- #


def test_click_action_form():
    assert point_of("click(x=0.71, y=0.23)") == (0.71, 0.23)
    assert space_of("click(x=0.71, y=0.23)") is CoordinateSpace.NORMALIZED


def test_bare_tuple():
    assert point_of("(0.71, 0.23)") == (0.71, 0.23)
    assert point_of("[0.71, 0.23]") == (0.71, 0.23)


def test_json_xy_object():
    assert point_of('{"x": 0.71, "y": 0.23}') == (0.71, 0.23)
    assert point_of("{'x': 0.71, 'y': 0.23}") == (0.71, 0.23)


def test_json_point_array_is_pixel_space():
    """[710, 230] inside a 1440x900 image fits the image, so it reads as pixels."""
    point = extract_point_tolerant('{"point": [710, 230]}', W, H)
    assert point.space is CoordinateSpace.PIXEL
    assert (round(point.x, 4), round(point.y, 4)) == (round(710 / W, 4), round(230 / H, 4))


def test_bare_list_is_pixel_space():
    point = extract_point_tolerant("[710, 230]", W, H)
    assert point.space is CoordinateSpace.PIXEL
    assert (round(point.x, 4), round(point.y, 4)) == (round(710 / W, 4), round(230 / H, 4))


def test_qwen_box_is_read_as_its_centre():
    text = "<|box_start|>(100,200),(300,400)<|box_end|>"
    point = extract_point_tolerant(text, W, H)
    assert point is not None
    assert point.space is CoordinateSpace.PIXEL
    assert (point.x, point.y) == (pytest.approx(200 / W), pytest.approx(300 / H))


# --------------------------------------------------------------------------- #
# coordinate space resolution
# --------------------------------------------------------------------------- #


def test_values_in_unit_square_are_normalized():
    assert space_of("click(x=0.999, y=0.001)") is CoordinateSpace.NORMALIZED
    assert point_of("(0.0, 1.0)") == (0.0, 1.0)


def test_values_exceeding_1000_must_be_pixels():
    point = extract_point_tolerant("click(x=1200, y=700)", 1920, 1080)
    assert point.space is CoordinateSpace.PIXEL
    assert point.x == pytest.approx(1200 / 1920)
    assert point.y == pytest.approx(700 / 1080)


def test_without_image_size_pixels_cannot_be_resolved():
    """No geometry -> the only self-describing absolute space is 0-1000."""
    point = extract_point_tolerant("click(x=710, y=230)")
    assert point.space is CoordinateSpace.NORMALIZED_1000
    assert point.x == pytest.approx(0.71)


def test_out_of_image_values_fall_back_to_1000_space():
    # y=950 does not fit a 900-tall image, so it cannot be pixel; it does fit
    # [0, 1000], so it is read as the 0-1000 space.
    point = extract_point_tolerant("click(x=700, y=950)", 900, 900)
    assert point.space is CoordinateSpace.NORMALIZED_1000
    assert point.y == pytest.approx(0.95)


def test_values_beyond_both_image_and_1000_are_out_of_range():
    # 1400 fits neither a 900-tall image nor [0, 1000] -> refuse.
    point, reason = extract_point_with_reason("click(x=700, y=1400)", 900, 900)
    assert point is None
    assert reason is ExtractionOutcome.OUT_OF_RANGE


def test_space_is_recorded_for_auditability():
    point = extract_point_tolerant("click(x=729, y=49)", W, H)
    assert point.raw == (729.0, 49.0)
    assert point.space is CoordinateSpace.PIXEL


# --------------------------------------------------------------------------- #
# refusals
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "",
        "I cannot find that element on the screen.",
        "The button is in the top right corner.",
        "click the search button",  # no numbers at all
        "There are 3 icons and 5 menus.",
    ],
)
def test_no_candidate(text):
    point, reason = extract_point_with_reason(text, W, H)
    assert point is None
    assert reason is ExtractionOutcome.NO_CANDIDATE


def test_negative_coordinates_are_out_of_range():
    point, reason = extract_point_with_reason("click(x=-10, y=0.5)", W, H)
    assert point is None
    assert reason is ExtractionOutcome.OUT_OF_RANGE


def test_absurd_magnitudes_are_out_of_range():
    point, reason = extract_point_with_reason("click(x=999999, y=999999)", W, H)
    assert point is None
    assert reason is ExtractionOutcome.OUT_OF_RANGE


def test_two_disagreeing_points_are_ambiguous():
    text = "Maybe (0.1, 0.1), but it could also be (0.9, 0.9)."
    point, reason = extract_point_with_reason(text, W, H)
    assert point is None
    assert reason is ExtractionOutcome.AMBIGUOUS


def test_distinct_points_in_different_spaces_are_ambiguous():
    # 0.1 vs 700/1440=0.486 -> clearly different intents.
    point, reason = extract_point_with_reason("click(x=0.1, y=0.1) then (700, 500)", W, H)
    assert point is None
    assert reason is ExtractionOutcome.AMBIGUOUS


def test_repeated_identical_points_are_not_ambiguous():
    text = "click(x=0.4, y=0.6) - that is, the point (0.4, 0.6)."
    point, reason = extract_point_with_reason(text, W, H)
    assert reason is ExtractionOutcome.OK
    assert (round(point.x, 4), round(point.y, 4)) == (0.4, 0.6)


def test_near_identical_points_agree_within_tolerance():
    # 0.400 and 0.410 are 1% apart: the same click.
    point, reason = extract_point_with_reason("(0.400, 0.600) vs (0.410, 0.605)", W, H)
    assert reason is ExtractionOutcome.OK


def test_several_formats_agreeing_on_one_point_is_fine():
    text = '{"point": [720, 450]} -> click(x=720, y=450)'
    point, reason = extract_point_with_reason(text, W, H)
    assert reason is ExtractionOutcome.OK
    assert point.x == pytest.approx(0.5)


# --------------------------------------------------------------------------- #
# robustness to realistic model output
# --------------------------------------------------------------------------- #


def test_whitespace_and_case_variants():
    assert point_of("  CLICK( x = 0.5 , y = 0.25 )  ") == (0.5, 0.25)
    assert point_of('{"X": 0.5, "Y": 0.25}') == (0.5, 0.25)


def test_click_call_with_reversed_argument_order():
    point, reason = extract_point_with_reason("click(y=0.25, x=0.5)", W, H)
    assert reason is ExtractionOutcome.OK
    assert (point.x, point.y) == (0.5, 0.25)


def test_prose_wrapped_output():
    text = "Looking at the screenshot, the search box is at the top.\nclick(x=0.7310, y=0.1240)"
    assert point_of(text) == (0.731, 0.124)


def test_named_pair_without_click_wrapper():
    assert point_of("x=0.4, y=0.7") == (0.4, 0.7)


def test_canonical_action_still_parses_unchanged():
    """The extractor must not disagree with the strict parser we trained on."""
    from gui_post_training.actions import parse_action, serialize_action

    text = serialize_action(parse_action("click(x=0.7310, y=0.1240)"))
    assert point_of(text) == (0.731, 0.124)


# --------------------------------------------------------------------------- #
# normalize_to_unit
# --------------------------------------------------------------------------- #


def test_normalize_to_unit_all_spaces():
    assert normalize_to_unit(0.5, 0.25, CoordinateSpace.NORMALIZED) == (0.5, 0.25)
    assert normalize_to_unit(500, 250, CoordinateSpace.NORMALIZED_1000) == (0.5, 0.25)
    assert normalize_to_unit(720, 225, CoordinateSpace.PIXEL, W, H) == (0.5, 0.25)


def test_normalize_to_unit_requires_geometry_for_pixels():
    with pytest.raises(ValueError):
        normalize_to_unit(720, 225, CoordinateSpace.PIXEL)
