"""Zoomed, ruled views with optional quad overlay.

``python -m tools.label_sub.zoom CLIP F1 [F2 ...] --box x0,y0,x1,y1 [--scale 3] [--labels] [--out PATH] [--cols 1]``

Every tile shows frame pixels magnified ``scale`` times (INTER_CUBIC) with ruler ticks every 10 px (long every 50) in
frame coordinates along the top and left, and, with ``--labels``, the current labels of the clip drawn on top
(green = positive, yellow = ignore, cyan = interpolated-not-key, one colour per query otherwise; the first corner
of each quad gets a dot, so reading orientation is visible).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from tools.label_sub.common import OUT, WORK, log

PALETTE = [(0, 255, 0), (255, 128, 0), (255, 0, 255), (0, 200, 255), (255, 255, 0), (128, 128, 255)]


def ruler(tile: np.ndarray, x0: int, y0: int, scale: float, pad: int) -> np.ndarray:
    h, w = tile.shape[:2]
    canvas = np.zeros((h + pad, w + pad, 3), np.uint8)
    canvas[pad:, pad:] = tile
    x1, y1 = x0 + w / scale, y0 + h / scale
    for x in range(int(np.ceil(x0 / 10)) * 10, int(x1) + 1, 10):
        px = int(round((x - x0) * scale)) + pad
        ln = pad - 2 if x % 50 == 0 else pad // 2
        cv2.line(canvas, (px, pad), (px, pad - ln), (255, 255, 255), 1)
        if x % 50 == 0:
            cv2.putText(canvas, str(x), (px + 2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    for y in range(int(np.ceil(y0 / 10)) * 10, int(y1) + 1, 10):
        py = int(round((y - y0) * scale)) + pad
        ln = pad - 2 if y % 50 == 0 else pad // 2
        cv2.line(canvas, (pad, py), (pad - ln, py), (255, 255, 255), 1)
        if y % 50 == 0:
            cv2.putText(canvas, str(y), (0, py - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 0), 1)
    return canvas


def draw_quad(img: np.ndarray, quad: np.ndarray, x0: int, y0: int, scale: float, pad: int, col: tuple, thick: int = 1) -> None:
    pts = (np.asarray(quad, np.float64) - [x0, y0]) * scale + pad
    cv2.polylines(img, [np.round(pts).astype(np.int32)], True, col, thick, cv2.LINE_AA)
    p0 = tuple(int(v) for v in np.round(pts[0]))
    cv2.circle(img, p0, 3, col, -1)


def render_tile(clip: str, frame: int, box: tuple[int, int, int, int], scale: float, labels: dict | None,
                label_fn=None, pad: int = 16, root: Path | None = None) -> np.ndarray:
    root = root or OUT
    im = cv2.imread(str(root / "frames" / clip / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    x0, y0, x1, y1 = box
    crop = im[y0:y1, x0:x1]
    tile = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    canvas = ruler(tile, x0, y0, scale, pad)
    if label_fn is not None:
        for qi, (text, state, quads) in enumerate(label_fn(frame)):
            col = (0, 255, 0) if state == "pos" else (0, 255, 255) if state == "ign" else PALETTE[qi % len(PALETTE)]
            for q in quads:
                draw_quad(canvas, q, x0, y0, scale, pad, col)
    cv2.putText(canvas, f"{clip} f{frame}", (pad + 4, canvas.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("frames", nargs="+", type=int)
    ap.add_argument("--box", default="0,0,1280,720")
    ap.add_argument("--scale", type=float, default=3.0)
    ap.add_argument("--cols", type=int, default=1)
    ap.add_argument("--labels", nargs="?", const="final", default=None, help="final (default) or pre")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    box = tuple(int(v) for v in a.box.split(","))
    fn = None
    if a.labels:
        from tools.label_sub.labels import load_labels

        lab = load_labels(a.clip, WORK / a.clip / "pre.json" if a.labels == "pre" else None)
        fn = lab.frame_view
    tiles = [render_tile(a.clip, f, box, a.scale, None, fn) for f in a.frames]
    th, tw = tiles[0].shape[:2]
    rows = (len(tiles) + a.cols - 1) // a.cols
    sheet = np.zeros((rows * th, a.cols * tw, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, a.cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t
    out = a.out or str(WORK / "zoom.png")
    cv2.imwrite(out, sheet)
    print(out, sheet.shape)


if __name__ == "__main__":
    main()
