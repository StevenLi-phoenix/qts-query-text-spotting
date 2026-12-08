"""Contact sheet of a time range of the source video: ``python -m tools.label_sub.peek T0 T1 STEP [--cols 5] [--crop x0,y0,x1,y1]``."""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np

from tools.label_sub.common import SRC, WORK, decode_range, to_720


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float)
    ap.add_argument("step", type=float, help="seconds between tiles")
    ap.add_argument("--cols", type=int, default=5)
    ap.add_argument("--tw", type=int, default=384)
    ap.add_argument("--crop", default="", help="x0,y0,x1,y1 in 720p px")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO)
    f0, f1 = int(a.t0 * 30), int(a.t1 * 30) + 1
    stride = max(1, round(a.step * 30))
    tiles = []
    for idx, pts, rgb in decode_range(SRC, f0, f1):
        if (idx - f0) % stride:
            continue
        im = to_720(rgb)
        if a.crop:
            x0, y0, x1, y1 = (int(v) for v in a.crop.split(","))
            im = im[y0:y1, x0:x1]
        th = int(a.tw * im.shape[0] / im.shape[1])
        im = cv2.resize(im, (a.tw, th), interpolation=cv2.INTER_AREA)
        bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.putText(bgr, f"{idx} {pts:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        tiles.append(bgr)
    rows = (len(tiles) + a.cols - 1) // a.cols
    th, tw = tiles[0].shape[:2]
    sheet = np.zeros((rows * th, a.cols * tw, 3), np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, a.cols)
        sheet[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = t
    out = a.out or str(WORK / f"peek_{int(a.t0 * 100)}.jpg")
    cv2.imwrite(out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(out, len(tiles))


if __name__ == "__main__":
    main()
