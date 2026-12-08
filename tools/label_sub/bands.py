"""Row / column ink bands inside a box: ``python -m tools.label_sub.bands CLIP FRAME x0,y0,x1,y1 [--style plain|outline]``.

Prints runs of rows (and columns) that carry ink, in frame px, so hand seeds of stacked lines can be read off numbers
instead of eyeballed.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from tools.label_sub.common import OUT
from tools.label_sub.ink import ink_mask


def runs(v: np.ndarray, thr: float) -> list[tuple[int, int]]:
    on = v >= thr
    out, s = [], None
    for i, b in enumerate(on):
        if b and s is None:
            s = i
        if not b and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(on)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("frame", type=int)
    ap.add_argument("box")
    ap.add_argument("--style", default="plain")
    ap.add_argument("--scale", type=float, default=2.0)
    a = ap.parse_args()
    x0, y0, x1, y1 = (int(v) for v in a.box.split(","))
    img = cv2.imread(str(OUT / "frames" / a.clip / f"{a.frame:06d}.png"))[y0:y1, x0:x1]
    big = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
    mask, alpha = ink_mask(big, a.scale, (y1 - y0) * 0.6, a.style)
    rows, cols = mask.sum(axis=1), mask.sum(axis=0)
    print("alpha", round(alpha, 2), "ink px", int(mask.sum() / a.scale**2))
    print("row bands (y):", [(round(y0 + s / a.scale, 1), round(y0 + e / a.scale, 1)) for s, e in runs(rows, max(2, 0.02 * rows.max()))])
    print("col bands (x):", [(round(x0 + s / a.scale, 1), round(x0 + e / a.scale, 1)) for s, e in runs(cols, max(2, 0.02 * cols.max()))][:40])


if __name__ == "__main__":
    main()
