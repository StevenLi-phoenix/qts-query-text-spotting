"""Shared helpers of the subtitle-tracking labeller: video decoding, geometry, clip definitions, paths."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import av
import cv2
import numpy as np

log = logging.getLogger("label_sub")

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "data" / "eval_src" / "yt_J6ZHrNRN6UQ" / "src.mp4"
OUT = REPO / "data" / "eval" / "ksp_subs"
WORK = Path("/tmp/yolo-ocr-ksp")
W, H = 1280, 720


@dataclass(frozen=True)
class ClipDef:
    """One continuous clip of the source video (frame range is in decoded-frame numbers, end exclusive)."""

    name: str
    f0: int
    f1: int
    desc: str


CLIPS: dict[str, ClipDef] = {
    "ksp_a": ClipDef("ksp_a", 4230, 4492, "2:21-2:29 a lot of power / Bill / Bill's Mun Rocket / Bob's Mun rocket"),
    "ksp_b": ClipDef("ksp_b", 25800, 25950, "14:20-14:25 EVE slides out / GILLY / split-in-two subtitle"),
    "ksp_c": ClipDef("ksp_c", 9840, 9972, "5:28-5:32 two-line centre subtitle, vertical MUN, two-line bottom subtitle"),
    "ksp_d": ClipDef("ksp_d", 23385, 23496, "12:59-13:03 static Bye + small static Damn it label over a tumbling-astronaut background"),
}


def decode_range(src: Path, f0: int, f1: int, fps: float = 30.0) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield ``(frame_index, pts_seconds, rgb_1080p)`` for decoded frames ``f0 <= index < f1``.

    ``frame_index`` is the 0-based decode-order index (= round(pts * fps) for this constant-frame-rate source).
    """
    with av.open(str(src)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        tb = float(s.time_base)
        t0 = max(0.0, f0 / fps - 1.0)
        c.seek(int(t0 / tb), stream=s, backward=True, any_frame=False)
        for fr in c.decode(s):
            pts = float(fr.pts) * tb
            idx = int(round(pts * fps))
            if idx < f0:
                continue
            if idx >= f1:
                break
            yield idx, pts, fr.to_ndarray(format="rgb24")


def to_720(rgb: np.ndarray) -> np.ndarray:
    """Equal-aspect downscale 1920x1080 -> 1280x720 (INTER_AREA)."""
    return cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)


def order_quad(q: np.ndarray) -> np.ndarray:
    """Return the 4 points in reading order tl,tr,br,bl for an upright-ish quad (sorted by angle around centre)."""
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    return q


def quad_height(q: np.ndarray) -> float:
    """Mean of the left and right edge lengths = text-line height in px."""
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


def quad_width(q: np.ndarray) -> float:
    q = np.asarray(q, dtype=np.float64).reshape(4, 2)
    return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)


def lerp_quad(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    return (1 - t) * np.asarray(a, np.float64) + t * np.asarray(b, np.float64)


def sub_quad(q: np.ndarray, f0: float, f1: float) -> np.ndarray:
    """Part ``[f0, f1]`` (fractions 0..1 along the reading direction) of a line quad, bilinear on the edges."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    top0, top1 = q[0] + (q[1] - q[0]) * f0, q[0] + (q[1] - q[0]) * f1
    bot0, bot1 = q[3] + (q[2] - q[3]) * f0, q[3] + (q[2] - q[3]) * f1
    return np.array([top0, top1, bot1, bot0])


def char_fractions(text: str) -> list[tuple[float, float] | None]:
    """Approximate horizontal extent of every character as fractions of the line width (spaces -> None).

    Proportional-font widths are guessed by a crude class table; good to a few % of the line width for the
    geometric sans used by the video (the label tool lets a human fix the ends, interior boundaries are approximate).
    """
    narrow = set("iljtf.,'!|:;I")
    wide = set("mwMW@")
    caps_wide = set("ABCDEGHKNOPQRSUVXYZ0123456789")
    ws: list[float] = []
    for ch in text:
        if ch == " ":
            ws.append(0.32)
        elif ch in narrow:
            ws.append(0.36)
        elif ch in wide:
            ws.append(1.5)
        elif ch in caps_wide:
            ws.append(1.12)
        else:
            ws.append(0.95)
    tot = sum(ws)
    out: list[tuple[float, float] | None] = []
    acc = 0.0
    for ch, w in zip(text, ws):
        a, b = acc / tot, (acc + w) / tot
        out.append(None if ch == " " else (a, b))
        acc += w
    return out
