"""Echo images straight from the final ``index.jsonl`` (what a scorer will read): spans, ignore spans, char quads.

``python -m tools.label_sub.echo_index CLIP:FRAME [CLIP:FRAME ...] [--out PATH] [--cols 2] [--tw 760] [--chars] [--box x0,y0,x1,y1]``
Green = positive span quad, yellow = ignore span, cyan = per-character quads (``--chars``), red text = frame, t, queries
present (``+`` positive, ``~`` ignore) with their coverage.  Each tile is the union of the spans of the frame, magnified.
"""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np

from qts.io import EvalItem, read_index
from tools.label_sub.common import OUT, quad_height
from tools.label_sub.review import sheet
from tools.label_sub.zoom import draw_quad, ruler


def tile(it: EvalItem, tw: int, chars: bool, box=None, cap: float = 6.0) -> np.ndarray:
    im = cv2.imread(str(OUT / it.image), cv2.IMREAD_COLOR)
    spans = [(s, "pos", q.text) for q in it.queries for s in q.spans] + [(s, "ign", q.text) for q in it.queries for s in q.ignore_spans]
    if box is None:
        if spans:
            P = np.concatenate([np.asarray(s.quad) for s, _, _ in spans])
            h = max(quad_height(np.asarray(s.quad)) for s, _, _ in spans)
            m = max(14.0, 0.5 * h)
            x0, y0, x1, y1 = P[:, 0].min() - m, P[:, 1].min() - m, P[:, 0].max() + m, P[:, 1].max() + m
        else:
            x0, y0, x1, y1 = 0, 0, 1280, 720
        box = (max(0, int(x0)), max(0, int(y0)), min(1280, int(np.ceil(x1))), min(720, int(np.ceil(y1))))
    x0, y0, x1, y1 = box
    scale = float(min(cap, tw / max(x1 - x0, 1)))
    canvas = ruler(cv2.resize(im[y0:y1, x0:x1], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC), x0, y0, scale, 16)
    for s, kind, _ in spans:
        col = (0, 255, 0) if kind == "pos" else (0, 255, 255)
        draw_quad(canvas, np.asarray(s.quad), x0, y0, scale, 16, col, 1)
        if chars:
            for c in s.char_quads:
                if c is not None:
                    draw_quad(canvas, np.asarray(c), x0, y0, scale, 16, (255, 255, 0), 1)
    desc = " ".join(f"{'+' if q.spans else '~'}{q.text[:12]!r}({(q.spans or q.ignore_spans)[0].coverage:.2f})" for q in it.queries if q.spans or q.ignore_spans)
    cv2.putText(canvas, f"{it.clip} f{it.frame} t={it.t:.3f} {desc}", (20, canvas.shape[0] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="CLIP:FRAME")
    ap.add_argument("--out", default="/tmp/yolo-ocr-ksp/echo.png")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--tw", type=int, default=760)
    ap.add_argument("--chars", action="store_true")
    ap.add_argument("--box", default="")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    want = {tuple(x.split(":")) for x in a.items}
    idx = {(i.clip, str(i.frame)): i for i in read_index(OUT) if (i.clip, str(i.frame)) in want}
    order = [tuple(x.split(":")) for x in a.items]
    box = tuple(int(v) for v in a.box.split(",")) if a.box else None
    tiles = [tile(idx[k], a.tw, a.chars, box) for k in order]
    cv2.imwrite(a.out, sheet(tiles, a.cols))
    print(a.out)


if __name__ == "__main__":
    main()
