"""Image building blocks of the review pack: ruler-annotated zoom tiles, tile sheets, annotated full frames.

Rulers always show *frame* pixel coordinates, so a reviewer can read a box edge straight off a tile.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw

from tools.label.common import FRAME_H, FRAME_W, Box, draw_label, font

log = logging.getLogger("label.render")

PALETTE = [
    (0, 255, 255),
    (255, 255, 0),
    (0, 255, 0),
    (255, 0, 255),
    (255, 160, 0),
    (120, 200, 255),
    (255, 255, 255),
    (160, 255, 120),
    (255, 120, 160),
    (200, 160, 255),
]
SHEET_MAX_W = 1100  # tile image width cap (+ left ruler)
SHEET_MAX_H = 1480  # keep under the ~1568 px long edge that vision models downscale beyond
RULER_W = 30
RULER_H = 15
HEADER_H = 17
BG = (24, 24, 24)


def color_of(idx: int) -> tuple[int, int, int]:
    return PALETTE[(idx - 1) % len(PALETTE)]


@dataclass
class Tile:
    img: np.ndarray  # RGB, includes header + rulers
    w: int
    h: int


def r_channel_stretch(crop: np.ndarray) -> np.ndarray:
    """Stretched R plane as RGB gray: best view of dark red text on dark backgrounds (chroma is half-res, luma-ish R is not)."""
    r = crop[..., 0].astype(np.float32)
    lo, hi = np.percentile(r, 2), np.percentile(r, 99.8)
    g = np.clip((r - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    return np.dstack([g, g, g])


def stretch_range(crop: np.ndarray) -> np.ndarray:
    """Joint brightness stretch of a crop (p1..p99.5 -> 0..255) so dark nameplates are legible; no-op for bright crops."""
    lo, hi = float(np.percentile(crop, 1)), float(np.percentile(crop, 99.5))
    if hi >= 200 or hi - lo < 8:
        return crop
    return np.clip((crop.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)


def _upscale(crop: np.ndarray, s: float) -> np.ndarray:
    up = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(up, (0, 0), 1.2 * s / 3)
    return cv2.addWeighted(up, 1.5, blur, -0.5, 0)  # mild unsharp mask


def _ruler(pil: Image.Image, x0: int, y0: int, scale: float, w: int, h: int, off_x: int, off_y: int) -> None:
    """Draw ticks + labels (frame coordinates) on a canvas whose image area starts at (off_x, off_y)."""
    d = ImageDraw.Draw(pil)
    f = font(10)
    step_lab = 10 if scale >= 3 else 20 if scale >= 1.8 else 50
    for fx in range(((x0 + 9) // 10) * 10, x0 + int(w / scale) + 1, 10):
        px = off_x + (fx - x0) * scale
        long = fx % 50 == 0
        d.line([(px, off_y - (7 if long else 4)), (px, off_y - 1)], fill=(255, 255, 255), width=1)
        if fx % step_lab == 0 and (fx % 20 == 0 or scale >= 3):
            d.text((px - 8, off_y - 15), str(fx), font=f, fill=(255, 220, 120))
    for fy in range(((y0 + 4) // 5) * 5, y0 + int(h / scale) + 1, 5):
        py = off_y + (fy - y0) * scale
        long = fy % 10 == 0
        d.line([(off_x - (7 if long else 4), py), (off_x - 1, py)], fill=(255, 255, 255), width=1)
        if long and scale * 10 >= 22:
            d.text((2, py - 6), str(fy), font=f, fill=(255, 220, 120))


def make_tile(
    rgb: np.ndarray,
    roi: Box,
    label: str,
    boxes: list[tuple[Box, int]] | None = None,
    rchan: bool = False,
    stretch: bool = False,
    max_scale: float = 4.0,
    min_scale: float = 2.0,
) -> Tile:
    """Magnified crop of ``roi`` with a header ``label``, frame-coordinate rulers and candidate outlines.

    ``boxes`` = [(box, candidate_id)] outlines drawn 1 px outside the box.  With ``stretch`` the tile's brightness
    range is stretched (dark nameplates); with ``rchan`` the stretched R-plane version is stacked under the colour crop.
    """
    x0 = int(max(0, np.floor(roi[0])))
    y0 = int(max(0, np.floor(roi[1])))
    x1 = int(min(FRAME_W, np.ceil(roi[0] + roi[2])))
    y1 = int(min(FRAME_H, np.ceil(roi[1] + roi[3])))
    cw, ch = max(1, x1 - x0), max(1, y1 - y0)
    scale = float(min(max_scale, (SHEET_MAX_W) / cw))
    scale = max(scale, min(min_scale, SHEET_MAX_W / cw))
    crop = rgb[y0:y1, x0:x1]
    if stretch:
        crop = stretch_range(crop)
    up = _upscale(crop, scale)
    uh, uw = up.shape[:2]
    rows = [up]
    if rchan:
        rows.append(_upscale(r_channel_stretch(crop), scale))
    body_h = uh * len(rows) + (3 if rchan else 0)
    canvas = np.full((HEADER_H + RULER_H + body_h, RULER_W + uw, 3), BG, np.uint8)
    y = HEADER_H + RULER_H
    for k, r in enumerate(rows):
        canvas[y : y + uh, RULER_W : RULER_W + uw] = r
        y += uh + 3
    pil = Image.fromarray(canvas)
    d = ImageDraw.Draw(pil)
    for box, cid in boxes or []:
        c = color_of(cid)
        bx0 = RULER_W + (box[0] - x0) * scale - 1
        by0 = HEADER_H + RULER_H + (box[1] - y0) * scale - 1
        bx1 = RULER_W + (box[0] + box[2] - x0) * scale + 1
        by1 = HEADER_H + RULER_H + (box[1] + box[3] - y0) * scale + 1
        d.rectangle([bx0, by0, bx1, by1], outline=c, width=1)
    _ruler(pil, x0, y0, scale, uw, uh, RULER_W, HEADER_H + RULER_H)
    draw_label(d, (2, 1), label, size=12, fg=(255, 255, 255), bg=None)
    out = np.asarray(pil)
    return Tile(out, out.shape[1], out.shape[0])


def pack_sheets(tiles: list[Tile], gap: int = 6, max_h: int = SHEET_MAX_H) -> list[np.ndarray]:
    """Stack tiles vertically, starting a new sheet when the next tile would exceed ``max_h``."""
    sheets: list[list[Tile]] = [[]]
    h = 0
    for t in tiles:
        if sheets[-1] and h + gap + t.h > max_h:
            sheets.append([])
            h = 0
        sheets[-1].append(t)
        h += t.h + gap
    out = []
    for grp in sheets:
        if not grp:
            continue
        w = max(t.w for t in grp)
        total = sum(t.h for t in grp) + gap * (len(grp) - 1)
        canvas = np.full((total, w, 3), (60, 60, 60), np.uint8)
        y = 0
        for t in grp:
            canvas[y : y + t.h, : t.w] = t.img
            y += t.h + gap
        out.append(canvas)
    return out


def annotate_full(rgb: np.ndarray, boxes: list[tuple[Box, int]]) -> np.ndarray:
    """Full frame at 1:1 with thin outlines (1 px outside the box) + number tags, and edge rulers every 100 px."""
    pil = Image.fromarray(rgb.copy())
    d = ImageDraw.Draw(pil)
    f = font(10)
    for x in range(0, FRAME_W + 1, 50):
        n = 7 if x % 100 == 0 else 3
        d.line([(x, 0), (x, n)], fill=(255, 255, 255))
        d.line([(x, FRAME_H - 1 - n), (x, FRAME_H - 1)], fill=(255, 255, 255))
        if x % 100 == 0 and x > 0:
            d.text((x + 2, 8), str(x), font=f, fill=(255, 230, 120))
    for y in range(0, FRAME_H + 1, 50):
        n = 7 if y % 100 == 0 else 3
        d.line([(0, y), (n, y)], fill=(255, 255, 255))
        d.line([(FRAME_W - 1 - n, y), (FRAME_W - 1, y)], fill=(255, 255, 255))
        if y % 100 == 0 and y > 0:
            d.text((9, y - 5), str(y), font=f, fill=(255, 230, 120))
    for box, cid in boxes:
        c = color_of(cid)
        x, y, w, h = box
        d.rectangle([x - 2, y - 2, x + w + 1, y + h + 1], outline=c, width=1)
        tw, th = (14 if cid < 10 else 22), 17
        tx = min(max(0, x - 2), FRAME_W - tw)
        ty = y - 2 - th if y - 2 - th >= 0 else y + h + 2
        d.rectangle([tx, ty, tx + tw, ty + th], fill=c)
        d.text((tx + 3, ty + 1), str(cid), font=font(13), fill=(0, 0, 0))
    return np.asarray(pil)


def label_strip_row(img: np.ndarray, text: str) -> np.ndarray:
    """Prefix an image with a one-line caption bar."""
    h, w = img.shape[:2]
    bar = np.full((HEADER_H, w, 3), BG, np.uint8)
    pil = Image.fromarray(bar)
    draw_label(ImageDraw.Draw(pil), (2, 1), text, size=12, fg=(255, 255, 255), bg=None)
    return np.vstack([np.asarray(pil), img])
