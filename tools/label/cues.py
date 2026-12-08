"""Independent cues used to build the pre-annotation (none of them reads the legacy results):

* ``ocr_lines``   - RapidOCR (PP-OCR, ONNX) detection+recognition on the frame and on 2.5x crops of the
                    kill-feed and chat corners.  Good on bright text (cards, white killfeed, chat, UI),
                    blind to the dark red 3D nameplates.
* ``red_lines``   - colour / morphology: runs of "reddish" ink that form a wide text line.  This is where
                    nameplates and red killfeed rows live; a recognizer pass (``rec_text``) gives a weak
                    "does it read like the target" score.
* ``track``       - template tracking of a box through consecutive frames (used to propagate a hit to the
                    neighbouring frames of a hard window).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from tools.label.common import FRAME_H, FRAME_W, Box, clip_box
from tools.label.legacy import target_chars, target_sim

log = logging.getLogger("label.cues")

KILLFEED_ROI = (880, 575, 1280, 720)  # x0, y0, x1, y1
CHAT_ROI = (0, 400, 480, 705)  # stops above the debug line (FPS / ping) at the very bottom


@dataclass(frozen=True)
class OcrLine:
    box: Box
    text: str
    conf: float
    region: str  # full | killfeed | chat


@lru_cache(maxsize=1)
def _engine():  # type: ignore[no-untyped-def]
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


def _poly_box(poly: list[list[float]], sx: float, ox: float, oy: float) -> Box:
    a = np.asarray(poly, dtype=np.float32)
    x0, y0, x1, y1 = a[:, 0].min() / sx + ox, a[:, 1].min() / sx + oy, a[:, 0].max() / sx + ox, a[:, 1].max() / sx + oy
    return (float(x0), float(y0), float(x1 - x0), float(y1 - y0))


def ocr_lines(rgb: np.ndarray) -> list[OcrLine]:
    """OCR the frame + the kill-feed / chat corners (2.5x); duplicates across passes are merged."""
    eng = _engine()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    found: list[OcrLine] = []
    for region, roi, scale in (("full", (0, 0, FRAME_W, FRAME_H), 1.0), ("killfeed", KILLFEED_ROI, 2.5), ("chat", CHAT_ROI, 2.5)):
        x0, y0, x1, y1 = roi
        crop = bgr[y0:y1, x0:x1]
        if scale != 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        res, _ = eng(crop)
        for poly, text, conf in res or []:
            found.append(OcrLine(_poly_box(poly, scale, x0, y0), str(text), float(conf), region))
    # merge duplicates: same line seen by several passes -> keep the highest confidence
    found.sort(key=lambda o: -o.conf)
    kept: list[OcrLine] = []
    for o in found:
        dup = False
        for k in kept:
            ix = max(0.0, min(o.box[0] + o.box[2], k.box[0] + k.box[2]) - max(o.box[0], k.box[0]))
            iy = max(0.0, min(o.box[1] + o.box[3], k.box[1] + k.box[3]) - max(o.box[1], k.box[1]))
            if ix * iy > 0.5 * min(o.box[2] * o.box[3], k.box[2] * k.box[3]):
                dup = True
                break
        if not dup:
            kept.append(o)
    return kept


# --------------------------------------------------------------------------- text <-> target alignment


def _char_w(ch: str) -> float:
    if ch.isspace():
        return 0.3
    return 1.0 if ord(ch) > 0x2E80 or ch in "（）：，。" else 0.56


def lcs_span(text: str) -> tuple[int, int, int] | None:
    """Indices (i0, i1 exclusive) in ``text`` of the first..last character that is part of an LCS with the
    target, and the LCS length; None when fewer than 4 target characters are matched."""
    tc = target_chars()
    t = text
    n, m = len(t), len(tc)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            dp[i + 1][j + 1] = dp[i][j] + 1 if t[i] == tc[j] and not t[i].isspace() else max(dp[i][j + 1], dp[i + 1][j])
    if dp[n][m] < 4:
        return None
    i, j, idx = n, m, []
    while i > 0 and j > 0:
        if t[i - 1] == tc[j - 1] and dp[i][j] == dp[i - 1][j - 1] + 1 and not t[i - 1].isspace():
            idx.append(i - 1)
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return min(idx), max(idx) + 1, dp[n][m]


def subspan_box(text: str, box: Box) -> Box:
    """Estimate where the target-like part of an OCR line sits inside the line box (proportional to
    character widths).  Returns the whole box when the match covers the whole line."""
    sp = lcs_span(text)
    if sp is None:
        return box
    i0, i1, _ = sp
    widths = np.array([_char_w(c) for c in text], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(widths)])
    x0 = box[0] + box[2] * cum[i0] / cum[-1]
    x1 = box[0] + box[2] * cum[i1] / cum[-1]
    return (float(x0), box[1], float(x1 - x0), box[3])


# --------------------------------------------------------------------------------------- red text lines


def red_lines(rgb: np.ndarray, thr: int = 22, min_w: int = 40, max_w: int = 330) -> list[tuple[Box, float]]:
    """Wide runs of reddish ink: (box, fill ratio).  Pure colour + morphology, no OCR."""
    c = rgb.astype(np.int16)
    r = c[..., 0] - np.maximum(c[..., 1], c[..., 2])
    m = ((r > thr) & (c[..., 0] > 70)).astype(np.uint8)
    d = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 3)))
    n, _, st, _ = cv2.connectedComponentsWithStats(d, connectivity=8)
    out: list[tuple[Box, float]] = []
    for i in range(1, n):
        x, y, w, h, a = (int(v) for v in st[i])
        if min_w <= w <= max_w and 7 <= h <= 26 and a / (w * h) > 0.25:
            out.append(((float(x), float(y), float(w), float(h)), a / (w * h)))
    return out


def rec_text(rgb: np.ndarray, box: Box, pad: int = 3) -> tuple[str, float]:
    """Recognition-only pass (no detector) of a box, trying the raw crop and the stretched R channel at 3x."""
    eng = _engine()
    x, y, w, h = clip_box((box[0] - pad, box[1] - pad, box[2] + 2 * pad, box[3] + 2 * pad))
    crop = rgb[int(y) : int(y + h), int(x) : int(x + w)]
    if crop.size == 0:
        return "", 0.0
    best = ("", 0.0)
    r = crop[..., 0].astype(np.float32)
    lo, hi = np.percentile(r, 2), np.percentile(r, 99.8)
    rs = np.clip((r - lo) / (hi - lo + 1e-6) * 255, 0, 255).astype(np.uint8)
    variants = [cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), cv2.cvtColor(rs, cv2.COLOR_GRAY2BGR)]
    for v in variants:
        im = cv2.resize(v, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        res, _ = eng(im, use_det=False, use_cls=False, use_rec=True)
        if res:
            txt, sc = str(res[0][0]), float(res[0][1])
            if target_sim(txt) > target_sim(best[0]) or not best[0]:
                best = (txt, sc)
    return best


# ------------------------------------------------------------------------------------------ tracking


def track_step(prev: np.ndarray, cur: np.ndarray, box: Box, search: int = 7) -> tuple[Box, float]:
    """Move ``box`` from frame ``prev`` to ``cur`` (both single channel float/uint8) by template matching
    inside +-``search`` px; returns (new_box, normalised correlation)."""
    x, y, w, h = (int(round(v)) for v in box)
    x, y = max(0, x), max(0, y)
    w, h = min(w, FRAME_W - x), min(h, FRAME_H - y)
    if w < 8 or h < 5:
        return box, 0.0
    tpl = prev[y : y + h, x : x + w]
    x0, y0 = max(0, x - search), max(0, y - search)
    x1, y1 = min(FRAME_W, x + w + search), min(FRAME_H, y + h + search)
    win = cur[y0:y1, x0:x1]
    if win.shape[0] < tpl.shape[0] or win.shape[1] < tpl.shape[1] or tpl.std() < 1.0:
        return box, 0.0
    res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    return (float(x0 + loc[0]), float(y0 + loc[1]), float(w), float(h)), float(mx)


def red_channel(rgb: np.ndarray) -> np.ndarray:
    """Red-ness plane used for tracking nameplates (R minus half of G+B, clipped), uint8."""
    c = rgb.astype(np.int16)
    return np.clip(c[..., 0] - (c[..., 1] + c[..., 2]) // 2, 0, 255).astype(np.uint8)
