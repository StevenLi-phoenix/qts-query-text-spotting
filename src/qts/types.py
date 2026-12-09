"""Shared data contracts between the synthetic generator, the model/loss code and the evaluators.

Every module exchanges these types; change them only together with docs/DESIGN.md.

Conventions
-----------
* Image coordinates are pixels, origin top-left, x to the right, y down, float32.
* A ``quad`` is a ``(4, 2)`` float32 array ordered **in reading orientation**:
  top-left, top-right, bottom-right, bottom-left of the glyph/line as a reader sees it
  (so a line rotated by 180 degrees has its "top-left" at the bottom-right of the image).
* Frames are ``uint8`` RGB, shape ``(H, W, 3)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

Quad = np.ndarray  # (4, 2) float32, reading order tl, tr, br, bl

# Fuzzy matching (docs/DESIGN.md section 1): a query that differs by ONE such edit from an on-screen string of
# at least ``fuzzy_min_len`` inked characters counts as that string (it is reported, with the string's box).
FUZZY_KINDS = ("substitute", "confusable", "swap", "insert", "delete")


def is_fuzzy_variant(text: str, neg_kind: str | None, fuzzy_min_len: int) -> bool:
    """True for a negative query of an eval set that fuzzy matching would report: a one-edit variant long enough.

    The length is taken on the query itself (the on-screen original differs by at most one character)."""
    return fuzzy_min_len > 0 and neg_kind in FUZZY_KINDS and sum(1 for c in text if not c.isspace()) >= fuzzy_min_len


@dataclass
class CharBox:
    """One rendered character of a text line."""

    char: str
    quad: Quad
    # Fraction of the glyph that is actually visible in the final frame (1.0 = fully visible,
    # 0.0 = hidden by an occluder / outside the frame / fully faded out).
    vis: float = 1.0


@dataclass
class TextInstance:
    """One rendered text line (a single visual line, never multi-line).

    ``text`` is the full string of the line. ``chars`` is aligned with ``text`` one-to-one:
    ``chars[i]`` describes ``text[i]``; it is ``None`` for characters without ink (spaces).
    """

    text: str
    chars: list[CharBox | None]
    quad: Quad  # tight rotated rectangle around the whole line
    track_id: int  # stable across the frames of one clip
    kind: str = "generic"  # nameplate | killfeed | chat | card | scoreboard | subtitle | generic ...
    # True when the UI cut the string (the line is a prefix of a longer string and ends with an
    # ellipsis that is part of ``text``); ``full_text`` then holds the untruncated string.
    truncated: bool = False
    full_text: str | None = None
    style: dict[str, Any] = field(default_factory=dict)  # font, px height, colors, alpha ... (debug/analysis)
    # Lines that belong to one wrapped paragraph (a subtitle or chat message broken over several
    # visual lines) share a ``block_id`` >= 0 and are numbered by ``line_index`` in reading order.
    # A query may match across the line breaks of one block (see docs/DESIGN.md section 1).
    block_id: int = -1
    line_index: int = 0


@dataclass
class FrameLabel:
    instances: list[TextInstance]
    # Regions where text may exist but is not labelled (e.g. known HUD of a background clip).
    ignore: list[Quad] = field(default_factory=list)


@dataclass
class ClipSample:
    """A short clip produced by the generator (after all degradation / video coding)."""

    frames: np.ndarray  # (T, H, W, 3) uint8 RGB
    labels: list[FrameLabel]  # length T
    meta: dict[str, Any] = field(default_factory=dict)  # seed, bitrate, background id, ...


@dataclass
class Span:
    """One occurrence of a query string inside a frame."""

    quad: Quad  # quadrilateral covering exactly the matched characters (may be perspective-distorted)
    # Aligned with the query string: char_quads[i] is where query[i] is drawn, None for spaces,
    # for characters that are not visible (occluded / truncated away) and, when the occurrence is
    # wrapped over several lines, for the characters that sit on another line (one Span per line).
    char_quads: list[Quad | None]
    track_id: int = -1
    instance_index: int = -1  # index into FrameLabel.instances, -1 for hand labels
    # Fraction of the query's inked characters that are visible in this occurrence.
    coverage: float = 1.0


@dataclass
class QueryTarget:
    """A query together with its ground truth for one frame."""

    text: str
    spans: list[Span]  # positives
    ignore_spans: list[Span] = field(default_factory=list)  # ambiguous: no loss, not counted in metrics
    # None for positives; otherwise how the negative was built:
    # "random" | "substitute" | "confusable" | "swap" | "insert" | "delete" | "shuffle" | "other_image"
    neg_kind: str | None = None

    @property
    def present(self) -> bool:
        return len(self.spans) > 0


@dataclass
class Detection:
    """Model / baseline output for one query in one frame."""

    quad: Quad
    score: float
    track_id: int = -1

    def rbox(self) -> tuple[float, float, float, float, float]:
        """(cx, cy, w, h, theta_radians): w along the reading direction, theta = its angle to +x."""
        q = np.asarray(self.quad, dtype=np.float32)
        cx, cy = q.mean(axis=0)
        top = q[1] - q[0]
        left = q[3] - q[0]
        w = float(np.linalg.norm(top))
        h = float(np.linalg.norm(left))
        theta = float(np.arctan2(top[1], top[0]))
        return float(cx), float(cy), w, h, theta

    def xxyy(self) -> tuple[float, float, float, float]:
        """Axis-aligned envelope as (x1, x2, y1, y2)."""
        q = np.asarray(self.quad, dtype=np.float32)
        return float(q[:, 0].min()), float(q[:, 0].max()), float(q[:, 1].min()), float(q[:, 1].max())
