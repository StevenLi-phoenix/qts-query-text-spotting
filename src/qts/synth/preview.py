"""Drawing helpers for inspecting synthetic samples (and any FrameLabel / QueryTarget)."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qts.types import FrameLabel, QueryTarget

log = logging.getLogger(__name__)


@lru_cache(maxsize=4)
def _label_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    ):
        if Path(p).is_file():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def _vis_color(v: float) -> tuple[int, int, int]:
    v = float(np.clip(v, 0, 1))
    return int(255 * (1 - v)), int(255 * v), 40


def draw_label(frame: np.ndarray, label: FrameLabel, *, chars: bool = True, text: bool = True) -> np.ndarray:
    """Line quads (cyan; orange if truncated), char quads colored by vis (red=0 → green=1)."""
    img = frame.copy()
    for inst in label.instances:
        q = np.round(inst.quad).astype(np.int32)
        col = (255, 160, 0) if inst.truncated else (0, 220, 255)
        cv2.polylines(img, [q], True, col, 1, cv2.LINE_AA)
        cv2.circle(img, tuple(int(v) for v in q[0]), 2, (255, 0, 255), -1)
        if chars:
            for c in inst.chars:
                if c is not None:
                    cv2.polylines(img, [np.round(c.quad).astype(np.int32)], True, _vis_color(c.vis), 1)
    if text and label.instances:
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        f = _label_font(11)
        for inst in label.instances:
            x, y = float(inst.quad[:, 0].min()), float(inst.quad[:, 1].min()) - 13
            tag = f"{inst.track_id}{'/b' + str(inst.block_id) + '.' + str(inst.line_index) if inst.block_id >= 0 else ''} {inst.text[:40]}"
            d.text((x + 1, y + 1), tag, font=f, fill=(0, 0, 0))
            d.text((x, y), tag, font=f, fill=(255, 255, 0))
        img = np.asarray(pil)
    return img


def draw_queries(frame: np.ndarray, queries: list[QueryTarget], max_q: int = 8) -> np.ndarray:
    """Positive spans magenta, ignore spans yellow; a legend of the queries at the top-left."""
    img = frame.copy()
    for q in queries[:max_q]:
        for s in q.spans:
            cv2.polylines(img, [np.round(s.quad).astype(np.int32)], True, (255, 0, 255), 2, cv2.LINE_AA)
        for s in q.ignore_spans:
            cv2.polylines(img, [np.round(s.quad).astype(np.int32)], True, (255, 255, 0), 1, cv2.LINE_AA)
    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    f = _label_font(13)
    y = 4
    for q in queries[:max_q]:
        tag = f"{'POS' if q.present else (q.neg_kind or 'IGN')} n={len(q.spans)}/{len(q.ignore_spans)}: {q.text}"
        d.rectangle((2, y, 2 + 8 * min(len(tag), 90), y + 16), fill=(0, 0, 0))
        d.text((4, y), tag[:90], font=f, fill=(255, 0, 255) if q.present else (200, 200, 200))
        y += 17
    return np.asarray(pil)


def crop_zoom(frame: np.ndarray, quad: np.ndarray, zoom: int = 4, margin: int = 12) -> np.ndarray:
    h, w = frame.shape[:2]
    x0 = max(0, int(quad[:, 0].min()) - margin)
    y0 = max(0, int(quad[:, 1].min()) - margin)
    x1 = min(w, int(quad[:, 0].max()) + margin)
    y1 = min(h, int(quad[:, 1].max()) + margin)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((8, 8, 3), np.uint8)
    c = frame[y0:y1, x0:x1]
    return cv2.resize(c, ((x1 - x0) * zoom, (y1 - y0) * zoom), interpolation=cv2.INTER_CUBIC)


def save_rgb(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
