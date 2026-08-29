"""Tolerant point extraction for *evaluation only*.

Why this module exists
----------------------
`gui_post_training.actions.parse_action` is intentionally strict: it accepts
exactly `click(x=0.7310, y=0.1240)`. That is the contract the model is *trained*
to obey, and strictness is what makes it usable as a reward signal later.

But scoring a **base** model with that parser conflates two different things:

    "can the model find the element?"   (visual grounding)
    "does the model use our syntax?"    (output protocol learning)

`extract_point_tolerant` answers the first question by recovering a point from
whatever the model actually emitted, so the two can be measured separately.

Hard rules
----------
1. **No ground truth is consulted.** The only inputs are the model output plus
   the screenshot's width/height. Looking at the gold point to decide "these
   numbers must be pixels" would be circular.
2. **No guessing on ambiguity.** If the output contains several points that do
   not agree, we return `None` with `AMBIGUOUS` instead of picking our
   favourite. Reporting "we could not decide" is an honest result; silently
   picking one is not.
3. Coordinate spaces are resolved by a **deterministic rule**, documented in
   `_decide_space`, and the chosen space is recorded on the returned point so
   every number can be audited.

Supported coordinate spaces
---------------------------
* `normalized`        - values in [0, 1]
* `normalized_1000`   - values in [0, 1000], a common VLM convention
* `pixel`             - absolute pixel coordinates, needs the image size
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

__all__ = [
    "CoordinateSpace",
    "ExtractionOutcome",
    "ExtractedPoint",
    "extract_point_tolerant",
    "extract_point_with_reason",
    "normalize_to_unit",
]


class CoordinateSpace(str, Enum):
    """The coordinate space a raw pair was interpreted as living in."""

    NORMALIZED = "normalized"
    NORMALIZED_1000 = "normalized_1000"
    PIXEL = "pixel"


class ExtractionOutcome(str, Enum):
    """Why extraction did (or did not) produce a point.

    These map directly onto the error taxonomy in `eval_screenspot.py`:
    OK -> correct or GROUNDING_ERROR depending on the bbox test,
    NO_CANDIDATE -> FORMAT_ERROR, AMBIGUOUS -> AMBIGUOUS_OUTPUT,
    OUT_OF_RANGE -> OUT_OF_RANGE.
    """

    OK = "ok"
    NO_CANDIDATE = "no_candidate"
    AMBIGUOUS = "ambiguous"
    OUT_OF_RANGE = "out_of_range"


@dataclass(frozen=True)
class ExtractedPoint:
    """A point recovered from free-form model output."""

    x: float  # normalized to [0, 1]
    y: float  # normalized to [0, 1]
    space: CoordinateSpace  # how the raw pair was interpreted
    raw: Tuple[float, float]  # the untouched numbers found in the text

    def as_tuple(self) -> Tuple[float, float]:
        return (self.x, self.y)


# Two normalized points closer than this (in [0,1] units) are treated as the
# same point. 0.02 = 2% of the screen, i.e. clearly the same click.
_AGREEMENT_TOLERANCE = 0.02

_NUM = r"(-?\d+(?:\.\d+)?)"

# Qwen2.5-VL's own grounding syntax: <|box_start|>(x1,y1),(x2,y2)<|box_end|>.
# For a click task the natural reading of a predicted box is its centre.
_QWEN_BOX_RE = re.compile(
    r"<\|\s*box_start\s*\|>\s*\(\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*\)\s*,?\s*\(\s*"
    + _NUM + r"\s*,\s*" + _NUM + r"\s*\)\s*<\|\s*box_end\s*\|>"
)

# click(...): we grab the whole argument list and then pull x=/y= out of it, so
# argument order and extra arguments do not matter.
_CLICK_CALL_RE = re.compile(r"\bclick\s*\(([^()]*)\)", re.I)
_X_ARG_RE = re.compile(r"\bx\s*[:=]\s*" + _NUM, re.I)
_Y_ARG_RE = re.compile(r"\by\s*[:=]\s*" + _NUM, re.I)

# {"x": 0.71, "y": 0.23}  (quotes optional)
_JSON_XY_RE = re.compile(
    r"""["']?x["']?\s*:\s*""" + _NUM + r"""\s*,\s*["']?y["']?\s*:\s*""" + _NUM,
    re.I,
)

# {"point": [710, 230]} and friends
_JSON_POINT_RE = re.compile(
    r"""["'](?:point|coordinate|position|location|center|centre)["']\s*:\s*\[\s*"""
    + _NUM + r"""\s*,\s*""" + _NUM + r"""\s*\]""",
    re.I,
)

# x=710, y=230 / x: 710 y: 230 (without a click() wrapper)
_NAMED_XY_RE = re.compile(
    r"\bx\s*[:=]\s*" + _NUM + r"\s*[,;]?\s*(?:and\s+)?\by\s*[:=]\s*" + _NUM, re.I
)
_NAMED_YX_RE = re.compile(
    r"\by\s*[:=]\s*" + _NUM + r"\s*[,;]?\s*(?:and\s+)?\bx\s*[:=]\s*" + _NUM, re.I
)

# (0.71, 0.23) / [710, 230]
_BRACKET_RE = re.compile(r"[\[(]\s*" + _NUM + r"\s*,\s*" + _NUM + r"\s*[\])]")


@dataclass(frozen=True)
class _Candidate:
    a: float
    b: float
    a_str: str
    b_str: str
    span: Tuple[int, int]


def _add(found: List[_Candidate], a_str: str, b_str: str, span: Tuple[int, int]) -> None:
    found.append(_Candidate(float(a_str), float(b_str), a_str, b_str, span))


def _candidates(text: str) -> List[_Candidate]:
    """All point-like fragments in `text`, in order of decreasing specificity."""
    found: List[_Candidate] = []

    # 1. Qwen box -> centre point. The bracket patterns below would otherwise
    # also match the box's two corner tuples, producing two extra "points" that
    # disagree with the centre and making the whole output look ambiguous. So we
    # remember the box spans and skip bracket matches that live inside them.
    box_spans: List[Tuple[int, int]] = []
    for match in _QWEN_BOX_RE.finditer(text):
        a_str, b_str, c_str, d_str = match.groups()
        a, b, c, d = (float(a_str), float(b_str), float(c_str), float(d_str))
        found.append(
            _Candidate((a + c) / 2.0, (b + d) / 2.0, a_str, d_str, match.span())
        )
        box_spans.append(match.span())

    # 2. click(x=..., y=...) - argument order agnostic.
    for call in _CLICK_CALL_RE.finditer(text):
        inner = call.group(1)
        x_match = _X_ARG_RE.search(inner)
        y_match = _Y_ARG_RE.search(inner)
        if x_match and y_match:
            _add(found, x_match.group(1), y_match.group(1), call.span())

    # 3. {"x": ..., "y": ...}
    for match in _JSON_XY_RE.finditer(text):
        _add(found, match.group(1), match.group(2), match.span())

    # 4. {"point": [a, b]}
    for match in _JSON_POINT_RE.finditer(text):
        _add(found, match.group(1), match.group(2), match.span())

    # 5. bare x=..., y=...
    for regex in (_NAMED_XY_RE, _NAMED_YX_RE):
        for match in regex.finditer(text):
            first = match.group(1)
            second = match.group(2)
            a_str, b_str = (first, second) if regex is _NAMED_XY_RE else (second, first)
            _add(found, a_str, b_str, match.span())

    # 6. (a, b) / [a, b] - skipped when nested inside an already-matched box.
    for match in _BRACKET_RE.finditer(text):
        start, end = match.span()
        if any(box_start <= start and end <= box_end for box_start, box_end in box_spans):
            continue
        _add(found, match.group(1), match.group(2), match.span())

    return found


def _decide_space(
    a: float,
    b: float,
    a_str: str,
    b_str: str,
    width: Optional[int],
    height: Optional[int],
) -> Optional[CoordinateSpace]:
    """Pick the coordinate space for a raw pair, or None if none is plausible.

    The rule, in order:

    1. Both values inside [0, 1] -> `normalized`. This is unambiguous: a pixel
       click at (0, 0) or (1, 1) agrees with the unit-square reading to within a
       pixel anyway, and no other space produces values that small.
    2. No image size available -> the only self-describing absolute space left
       is `normalized_1000` (pixels cannot be resolved without the image).
    3. Image size known -> `pixel` if the pair fits inside the image, else
       `normalized_1000` if it fits in [0, 1000], else None.

    Step 3 prefers `pixel` when both readings fit. That is a deliberate choice:
    Qwen2.5-VL's native grounding convention is absolute pixel coordinates, and
    the 0-1000 convention exists precisely *because* the image size is unknown.
    It is a prior, not a fact, which is why every result carries its `space`.
    """
    if not (math.isfinite(a) and math.isfinite(b)):
        return None

    if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0:
        return CoordinateSpace.NORMALIZED

    if width is None or height is None or width <= 0 or height <= 0:
        if 0.0 <= a <= 1000.0 and 0.0 <= b <= 1000.0:
            return CoordinateSpace.NORMALIZED_1000
        return None

    if 0.0 <= a <= width and 0.0 <= b <= height:
        return CoordinateSpace.PIXEL
    if 0.0 <= a <= 1000.0 and 0.0 <= b <= 1000.0:
        return CoordinateSpace.NORMALIZED_1000
    return None


def normalize_to_unit(
    a: float,
    b: float,
    space: CoordinateSpace,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> Tuple[float, float]:
    """Convert a raw pair in `space` to normalized [0, 1] coordinates."""
    if space is CoordinateSpace.NORMALIZED:
        return (a, b)
    if space is CoordinateSpace.NORMALIZED_1000:
        return (a / 1000.0, b / 1000.0)
    if space is CoordinateSpace.PIXEL:
        if not width or not height:
            raise ValueError("pixel coordinates require width and height")
        return (a / float(width), b / float(height))
    raise ValueError(f"unknown coordinate space: {space!r}")


def _dedupe(points: List[ExtractedPoint]) -> List[ExtractedPoint]:
    """Collapse points that agree to within `_AGREEMENT_TOLERANCE`."""
    unique: List[ExtractedPoint] = []
    for point in points:
        if all(
            math.hypot(point.x - kept.x, point.y - kept.y) > _AGREEMENT_TOLERANCE
            for kept in unique
        ):
            unique.append(point)
    return unique


def extract_point_with_reason(
    text: str,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Tuple[Optional[ExtractedPoint], ExtractionOutcome]:
    """Extract a normalized point from free-form output, with a reason code.

    Returns `(point, ExtractionOutcome.OK)` on success, or `(None, reason)`
    describing why extraction failed.
    """
    if not text:
        return None, ExtractionOutcome.NO_CANDIDATE

    points: List[ExtractedPoint] = []
    saw_out_of_range = False

    for candidate in _candidates(text):
        space = _decide_space(
            candidate.a, candidate.b, candidate.a_str, candidate.b_str,
            image_width, image_height,
        )
        if space is None:
            # A number pair was found but cannot live in any known space
            # (negative, or far larger than both the image and 1000).
            saw_out_of_range = True
            continue
        x, y = normalize_to_unit(candidate.a, candidate.b, space, image_width, image_height)
        if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
            saw_out_of_range = True
            continue
        points.append(ExtractedPoint(x=x, y=y, space=space, raw=(candidate.a, candidate.b)))

    if not points:
        return None, (
            ExtractionOutcome.OUT_OF_RANGE if saw_out_of_range
            else ExtractionOutcome.NO_CANDIDATE
        )

    unique = _dedupe(points)
    if len(unique) > 1:
        # Several genuinely different points: the model did not commit to one.
        return None, ExtractionOutcome.AMBIGUOUS

    return unique[0], ExtractionOutcome.OK


def extract_point_tolerant(
    text: str,
    image_width: Optional[int] = None,
    image_height: Optional[int] = None,
) -> Optional[ExtractedPoint]:
    """Extract a normalized point from free-form model output, or None.

    `image_width` / `image_height` are the *original* screenshot dimensions and
    are only used to resolve pixel coordinates. Nothing about the gold answer
    is consulted.
    """
    point, _ = extract_point_with_reason(text, image_width, image_height)
    return point
