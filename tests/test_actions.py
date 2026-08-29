"""Tests for the canonical click-action representation.

These matter more than they look: ``actions.py`` is the contract shared by data
conversion, label construction, evaluation and (later) rule-based rewards. If
parsing drifts from serialization, every downstream number becomes meaningless.
"""

from __future__ import annotations

import pytest

from gui_post_training.actions import (
    COORD_PRECISION,
    ActionParseError,
    ActionValidationError,
    ClickAction,
    extract_action,
    format_coordinate,
    normalize_coordinate,
    parse_action,
    quantize_coordinate,
    serialize_action,
    try_extract_action,
    validate_action,
)


# --------------------------------------------------------------------------- #
# serialize / parse round-trip
# --------------------------------------------------------------------------- #


def test_serialize_is_deterministic_and_fixed_precision():
    action = ClickAction(x=0.731, y=0.124)
    assert serialize_action(action) == "click(x=0.7310, y=0.1240)"
    # Input precision must not leak into the output.
    assert serialize_action(ClickAction(x=0.7310427, y=0.1240111)) == "click(x=0.7310, y=0.1240)"


def test_parse_accepts_variable_input_precision():
    """Aguvis ships 2-4 decimals; all of them must parse to the same action."""
    assert parse_action("click(x=0.95, y=0.1539)") == ClickAction(x=0.95, y=0.1539)
    assert parse_action("click(x=0.337, y=0.6483)") == ClickAction(x=0.337, y=0.6483)
    assert parse_action("click(x=0.4174, y=0.4735)") == ClickAction(x=0.4174, y=0.4735)


def test_parse_tolerates_whitespace():
    assert parse_action("  click( x = 0.5 , y = 0.25 )  ") == ClickAction(x=0.5, y=0.25)


@pytest.mark.parametrize(
    "text",
    [
        "click(x=0.5000, y=0.2500)",
        "click(x=0.5, y=0.25)",
        "click(x=0.0, y=0.0)",
        "click(x=1.0, y=1.0)",
        "click(x=0.9999, y=0.0001)",
    ],
)
def test_serialize_parse_round_trip(text):
    action = parse_action(text)
    assert parse_action(serialize_action(action)) == action


def test_quantization_is_half_up_not_float_dependent():
    """A decimal tie must round up, independent of the float's binary value."""
    assert quantize_coordinate(0.12345, 4) == 0.1235
    assert format_coordinate(0.12345) == "0.1235"
    # 0.00015 is a true decimal tie, but its nearest double is slightly below
    # it, so round() rounds *down* while our Decimal path rounds half-up.
    assert round(0.00015, 4) == 0.0001
    assert quantize_coordinate(0.00015, 4) == 0.0002


# --------------------------------------------------------------------------- #
# malformed input detection
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "click()",
        "click(x=0.5)",
        "click(y=0.5)",
        "click(x=0.5, y=)",
        "click(x=abc, y=0.5)",
        "CLICK(x=0.5, y=0.5)",
        "double_click(x=0.5, y=0.5)",
        "drag(from_coord=[0.1, 0.2], to_coord=[0.3, 0.4])",
        "scroll(direction='down', amount=2)",
        "I will now click(x=0.5, y=0.5)",  # strict parser: no prose allowed
        "click(x=0.5, y=0.5) and then wait()",
        "click(x=0.5, y=0.5",
        "click x=0.5, y=0.5)",
    ],
)
def test_parse_action_rejects_malformed(text):
    with pytest.raises(ActionParseError):
        parse_action(text)


@pytest.mark.parametrize("value", [None, 123, ["click(x=0.5, y=0.5)"], 0.5])
def test_parse_action_rejects_non_string(value):
    with pytest.raises(ActionParseError):
        parse_action(value)


# --------------------------------------------------------------------------- #
# coordinate validation
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "text",
    [
        "click(x=-0.0001, y=0.5)",
        "click(x=0.5, y=-0.1)",
        "click(x=1.0001, y=0.5)",
        "click(x=0.5, y=42.0)",
        "click(x=100, y=200)",
    ],
)
def test_out_of_range_coordinates_rejected(text):
    with pytest.raises((ActionParseError, ActionValidationError)):
        parse_action(text)


def test_validate_action_accepts_boundaries():
    validate_action(ClickAction(x=0.0, y=0.0))
    validate_action(ClickAction(x=1.0, y=1.0))


@pytest.mark.parametrize("action", [ClickAction(x=-0.5, y=0.5), ClickAction(x=0.5, y=1.5)])
def test_validate_action_rejects_out_of_range(action):
    with pytest.raises(ActionValidationError):
        validate_action(action)


def test_validate_action_rejects_unknown_type():
    with pytest.raises(ActionValidationError):
        validate_action(ClickAction(x=0.5, y=0.5, type="double_click"))


def test_validate_action_rejects_non_finite():
    with pytest.raises(ActionValidationError):
        validate_action(ClickAction(x=float("nan"), y=0.5))
    with pytest.raises(ActionValidationError):
        validate_action(ClickAction(x=0.5, y=float("inf")))


def test_serialize_validates_before_writing():
    with pytest.raises(ActionValidationError):
        serialize_action(ClickAction(x=3.0, y=0.5))


# --------------------------------------------------------------------------- #
# coordinate normalization
# --------------------------------------------------------------------------- #


def test_normalize_coordinate_divides_by_extent():
    assert normalize_coordinate(640, 1280) == 0.5
    assert normalize_coordinate(0, 1280) == 0.0
    assert normalize_coordinate(1280, 1280) == 1.0


def test_normalize_coordinate_quantizes_and_clamps():
    # 1/3 = 0.33333... -> 4 decimals, half-up
    assert normalize_coordinate(1, 3) == 0.3333
    # Out-of-image pixels clamp instead of producing an illegal action.
    assert normalize_coordinate(2000, 1280) == 1.0
    assert normalize_coordinate(-10, 1280) == 0.0


def test_normalize_coordinate_rejects_bad_size():
    with pytest.raises(ActionValidationError):
        normalize_coordinate(10, 0)
    with pytest.raises(ActionValidationError):
        normalize_coordinate(10, None)


def test_normalized_action_round_trips_through_serialization():
    """The full pipeline: pixel -> normalized -> canonical string -> parse."""
    action = ClickAction(
        x=normalize_coordinate(936, 1280),
        y=normalize_coordinate(89, 720),
    )
    text = serialize_action(action)
    assert text == "click(x=0.7313, y=0.1236)"
    assert parse_action(text) == action


# --------------------------------------------------------------------------- #
# lenient extraction from free-form model output
# --------------------------------------------------------------------------- #


def test_extract_action_finds_click_inside_prose():
    output = "Looking at the screenshot, the search box is at the top.\nclick(x=0.7310, y=0.1240)\n"
    assert extract_action(output) == ClickAction(x=0.731, y=0.124)


def test_extract_action_returns_first_valid_click():
    output = "click(x=0.9, y=0.9) then click(x=0.1, y=0.1)"
    assert extract_action(output) == ClickAction(x=0.9, y=0.9)


def test_extract_action_rejects_prose_without_click():
    with pytest.raises(ActionParseError):
        extract_action("I cannot find that element on the screen.")


def test_extract_action_rejects_out_of_range_click():
    with pytest.raises(ActionParseError):
        extract_action("click(x=1.5, y=0.2)")


def test_try_extract_action_returns_none_instead_of_raising():
    assert try_extract_action("click(x=0.2, y=0.3)") == ClickAction(x=0.2, y=0.3)
    assert try_extract_action("no action here") is None


def test_precision_constant_is_used_by_default_serialization():
    assert COORD_PRECISION == 4
    assert serialize_action(ClickAction(x=0.5, y=0.5)).count(".") == 2
