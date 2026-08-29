"""Canonical click-action representation for GUI grounding.

Milestone 1 supports exactly one action type::

    click(x=<normalized_x>, y=<normalized_y>)

Both coordinates are floats in ``[0, 1]`` and are always serialized with
``COORD_PRECISION`` decimals, e.g. ``click(x=0.7310, y=0.1240)``.

This module is deliberately separated from the evaluation script: the exact
same parser is reused by

* dataset conversion  (``scripts/prepare_aguvis_subset.py``)
* label construction  (``gui_post_training.dataset``)
* inference scoring   (``gui_post_training.eval_grounding``)
* future rule-based rewards (M3/M4)

so that "what the model is trained to emit" and "what we score" can never
drift apart.

Two entry points are provided on purpose:

``parse_action``
    Strict. The whole string must be exactly one click action. Used for
    dataset labels, where anything else is a data bug.

``extract_action``
    Lenient. Finds the first click action inside a free-form model output.
    Used for scoring real generations, which may contain reasoning text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Union

ACTION_TYPE_CLICK = "click"

#: Number of decimals used when serializing a coordinate.
COORD_PRECISION = 4

#: Canonical serialization template.
CLICK_TEMPLATE = "click(x={x}, y={y})"

# ``click ( x = 0.5 , y = 0.25 )`` with any amount of whitespace.
_STRICT_CLICK_RE = re.compile(
    r"^click\s*\(\s*x\s*=\s*(?P<x>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r",\s*y\s*=\s*(?P<y>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\)$"
)

# Same, but searched anywhere inside a larger string.
_LENIENT_CLICK_RE = re.compile(
    r"click\s*\(\s*x\s*=\s*(?P<x>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r",\s*y\s*=\s*(?P<y>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*\)"
)


class ActionError(ValueError):
    """Base class for every action related failure."""


class ActionParseError(ActionError):
    """Raised when a string cannot be read as a canonical click action."""


class ActionValidationError(ActionError):
    """Raised when an action is structurally valid but semantically illegal."""


@dataclass(frozen=True)
class ClickAction:
    """A single click at normalized screen coordinates."""

    x: float
    y: float
    type: str = ACTION_TYPE_CLICK

    def as_dict(self) -> dict:
        """Canonical JSON-able form used in the dataset schema."""
        return {"type": self.type, "x": self.x, "y": self.y}


CoordinateLike = Union[int, float, str]


def quantize_coordinate(value: float, precision: int = COORD_PRECISION) -> float:
    """Round a coordinate to ``precision`` decimals using ROUND_HALF_UP.

    ``round()`` and f-string formatting both use banker's rounding and are
    sensitive to the binary representation of the float, which makes
    serialization non-deterministic across platforms for values that land
    exactly on a tie. ``Decimal`` + ``ROUND_HALF_UP`` is explicit and stable.
    """
    try:
        quantized = Decimal(str(float(value))).quantize(
            Decimal(1).scaleb(-precision), rounding=ROUND_HALF_UP
        )
    except (InvalidOperation, ValueError, TypeError) as exc:  # NaN / inf / non numeric
        raise ActionValidationError(f"coordinate is not a finite number: {value!r}") from exc
    return float(quantized)


def format_coordinate(value: float, precision: int = COORD_PRECISION) -> str:
    """Render a coordinate with a fixed number of decimals."""
    return f"{quantize_coordinate(value, precision):.{precision}f}"


def normalize_coordinate(value: float, size: float) -> float:
    """Convert an absolute pixel coordinate to the normalized ``[0, 1]`` range.

    ``size`` is the reference extent (image width for ``x``, height for ``y``).
    The result is quantized and clamped, so out-of-image pixels degrade to a
    legal boundary value instead of producing an illegal action.
    """
    if size is None or size <= 0:
        raise ActionValidationError(f"invalid reference size for normalization: {size!r}")
    try:
        normalized = float(value) / float(size)
    except (TypeError, ValueError) as exc:
        raise ActionValidationError(f"coordinate is not numeric: {value!r}") from exc
    if normalized != normalized:  # NaN
        raise ActionValidationError(f"coordinate is NaN: {value!r}")
    return min(1.0, max(0.0, quantize_coordinate(normalized)))


def parse_action(text: str) -> ClickAction:
    """Parse a string that must be *exactly* one canonical click action.

    Raises ``ActionParseError`` for any malformed input, including extra
    surrounding text, unknown action types and out-of-range coordinates.
    """
    if not isinstance(text, str):
        raise ActionParseError(f"expected a string, got {type(text).__name__}")
    match = _STRICT_CLICK_RE.match(text.strip())
    if match is None:
        raise ActionParseError(
            f"not a canonical click action: {text!r} "
            f"(expected 'click(x=0.1234, y=0.5678)')"
        )
    return _build_and_validate(match, text)


def _build_and_validate(match, text: str) -> ClickAction:
    """Materialize a :class:`ClickAction` from a regex match, validating it.

    Validation failures are re-raised as :class:`ActionParseError` so callers of
    ``parse_action`` / ``extract_action`` only ever have to catch one type:
    "this string is not a valid click action", regardless of whether the text
    was structurally malformed or semantically out of range.
    """
    action = ClickAction(x=float(match.group("x")), y=float(match.group("y")))
    try:
        validate_action(action)
    except ActionValidationError as exc:
        raise ActionParseError(f"{exc} (parsed from {text!r})") from exc
    return action


def extract_action(text: str) -> ClickAction:
    """Find the first click action inside a free-form model output.

    Unlike :func:`parse_action` this tolerates surrounding prose (chain of
    thought, markdown fences, ...). Raises ``ActionParseError`` when no
    well-formed and valid click action is present.
    """
    if not isinstance(text, str):
        raise ActionParseError(f"expected a string, got {type(text).__name__}")
    match = _LENIENT_CLICK_RE.search(text)
    if match is None:
        raise ActionParseError(f"no click action found in output: {text!r}")
    return _build_and_validate(match, text)


def try_extract_action(text: str):
    """Like :func:`extract_action` but returns ``None`` instead of raising."""
    try:
        return extract_action(text)
    except ActionParseError:
        return None


def try_parse_action(text: str):
    """Like :func:`parse_action` but returns ``None`` instead of raising.

    This is the *protocol* check used by the evaluator: "is the output exactly
    one canonical action, nothing else?" It must stay strict, because it is what
    a rule-based reward will use in later milestones - a model that wraps its
    answer in prose has not learned the protocol even if a human can read it.
    """
    try:
        return parse_action(text)
    except ActionParseError:
        return None


def serialize_action(action: ClickAction, precision: int = COORD_PRECISION) -> str:
    """Serialize a :class:`ClickAction` to its deterministic canonical form.

    The output is always ``click(x=<p decimals>, y=<p decimals>)`` regardless of
    how many decimals the input coordinates had, so identical actions always
    produce byte-identical strings (and therefore identical token sequences).
    """
    if not isinstance(action, ClickAction):
        raise ActionValidationError(f"expected ClickAction, got {type(action).__name__}")
    validate_action(action)
    return CLICK_TEMPLATE.format(
        x=format_coordinate(action.x, precision),
        y=format_coordinate(action.y, precision),
    )


def validate_action(action: ClickAction) -> None:
    """Validate an action in place-agnostic fashion; raise on any violation.

    Checks: action type is ``click``, both coordinates are finite floats, and
    both lie in ``[0, 1]``.
    """
    if not isinstance(action, ClickAction):
        raise ActionValidationError(f"expected ClickAction, got {type(action).__name__}")
    if action.type != ACTION_TYPE_CLICK:
        raise ActionValidationError(
            f"unsupported action type {action.type!r} "
            f"(Milestone 1 only supports {ACTION_TYPE_CLICK!r})"
        )
    for name in ("x", "y"):
        value = getattr(action, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ActionValidationError(f"coordinate {name} is not a number: {value!r}")
        value = float(value)
        if value != value or value in (float("inf"), float("-inf")):
            raise ActionValidationError(f"coordinate {name} is not finite: {value!r}")
        if not 0.0 <= value <= 1.0:
            raise ActionValidationError(
                f"coordinate {name}={value} is outside the normalized range [0, 1]"
            )
