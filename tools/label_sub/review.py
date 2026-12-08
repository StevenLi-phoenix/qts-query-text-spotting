"""Echo sheets for hand review: the labelled quads drawn on magnified crops.

``python -m tools.label_sub.review CLIP F1 F2 ... [--pre] [--q 0 1] [--cols 2] [--tw 640] [--box x0,y0,x1,y1] [--out PATH]``
One tile per frame: crop = union of the (selected) quads of that frame plus a margin, magnified to ``--tw`` px wide
(<= 6x), ruler ticks in frame px, quads coloured per query (green = pos, yellow = ign), first corner dotted.
``--every N`` with CLIP F1 F2 uses F1..F2 step N as the frame list.
"""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np

from tools.label_sub.common import OUT, WORK, quad_height
from tools.label_sub.labels import Labels, load_labels
from tools.label_sub.zoom import PALETTE, draw_quad, ruler


def tile(clip: str, lab: Labels, frame: int, qsel: list[int] | None, tw: int, box=None, scale_cap: float = 6.0, margin: float = 0.6) -> np.ndarray:
    im = cv2.imread(str(OUT / "frames" / clip / f"{frame:06d}.png"), cv2.IMREAD_COLOR)
    items = []
    for qi, (q, fq) in enumerate(zip(lab.queries, lab.frames[frame])):
        if qsel is not None and qi not in qsel:
            continue
        if fq.state != "absent":
            items.append((qi, fq))
    pts = [np.asarray(l.quad) for _, fq in items for l in fq.lines]
    if box is None:
        if pts:
            P = np.concatenate(pts)
            h = max(quad_height(p) for p in pts)
            m = max(12.0, margin * h)
            x0, y0, x1, y1 = P[:, 0].min() - m, P[:, 1].min() - m, P[:, 0].max() + m, P[:, 1].max() + m
        else:
            x0, y0, x1, y1 = 0, 0, 1280, 720
        x0, y0 = max(0, int(x0)), max(0, int(y0))
        x1, y1 = min(1280, int(np.ceil(x1))), min(720, int(np.ceil(y1)))
    else:
        x0, y0, x1, y1 = box
    scale = float(min(scale_cap, tw / max(x1 - x0, 1)))
    crop = cv2.resize(im[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    pad = 16
    canvas = ruler(crop, x0, y0, scale, pad)
    for qi, fq in items:
        col = (0, 255, 0) if fq.state == "pos" else (0, 255, 255)
        if len(items) > 1:  # distinguish queries by line style via colour tint
            col = tuple(int(c) for c in (np.array(col) * 0.6 + np.array(PALETTE[qi % len(PALETTE)]) * 0.4))
        for l in fq.lines:
            draw_quad(canvas, np.asarray(l.quad), x0, y0, scale, pad, col)
    txt = f"f{frame} " + " ".join(f"q{qi}:{fq.state[0]}{('/' + fq.reason[:3]) if fq.reason else ''}{'' if not fq.lines else ' a%.2f' % min(l.alpha for l in fq.lines)}" for qi, fq in items)
    cv2.putText(canvas, txt, (pad + 4, canvas.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return canvas


def sheet(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    out = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * th : r * th + t.shape[0], c * tw : c * tw + t.shape[1]] = t
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("frames", nargs="+", type=int)
    ap.add_argument("--every", type=int, default=0)
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--q", type=int, nargs="*")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--tw", type=int, default=640)
    ap.add_argument("--box", default="")
    ap.add_argument("--cap", type=float, default=6.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    lab = load_labels(a.clip, WORK / a.clip / "pre.json" if a.pre else None)
    frames = list(range(a.frames[0], a.frames[1] + 1, a.every)) if a.every else a.frames
    box = tuple(int(v) for v in a.box.split(",")) if a.box else None
    tiles = [tile(a.clip, lab, f, a.q, a.tw, box, a.cap) for f in frames]
    out = a.out or str(WORK / "review.png")
    cv2.imwrite(out, sheet(tiles, a.cols))
    print(out)


if __name__ == "__main__":
    main()
