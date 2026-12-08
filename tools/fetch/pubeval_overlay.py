"""Draw eval-set ground truth over random frames for visual QA.

Each span quad is drawn in green with its vertex numbers 0..3 (0 = reading-order TL), query text is
written at the first span, ignore regions in red.

  source .venv/bin/activate && python tools/fetch/pubeval_overlay.py <eval_root> <out_dir> [--n 8]
"""

from __future__ import annotations

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pubeval_common as C  # noqa: E402
from qts.io import read_index  # noqa: E402

LG = C.setup_log("pubeval_overlay")


def _font() -> ImageFont.ImageFont:
    for p in ("/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, 16)
    return ImageFont.load_default()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    items = [it for it in read_index(a.root) if it.queries]
    rng = random.Random(a.seed)
    picks = rng.sample(items, min(a.n, len(items)))
    a.out.mkdir(parents=True, exist_ok=True)
    font = _font()
    for it in picks:
        im = Image.open(a.root / it.image).convert("RGB")
        d = ImageDraw.Draw(im)
        for q in it.ignore:
            d.polygon([tuple(p) for p in np.asarray(q)], outline=(255, 0, 0))
        for qt in it.queries:
            for k, s in enumerate(qt.spans):
                pts = [tuple(map(float, p)) for p in np.asarray(s.quad)]
                d.line(pts + [pts[0]], fill=(0, 255, 0), width=2)
                for vi, (x, y) in enumerate(pts):
                    d.text((x + 3, y - 3), str(vi), fill=(255, 255, 0), font=font)
                if k == 0:
                    x, y = pts[0]
                    d.text((x, y - 22), qt.text, fill=(0, 255, 255), font=font)
            for s in qt.ignore_spans:
                pts = [tuple(map(float, p)) for p in np.asarray(s.quad)]
                d.line(pts + [pts[0]], fill=(255, 0, 255), width=1)
        dst = a.out / (Path(it.image).stem + "_overlay.png")
        im.save(dst)
        LG.info("overlay %s (queries=%d spans=%d ignore_regions=%d)", dst,
                len(it.queries), sum(len(q.spans) for q in it.queries), len(it.ignore))


if __name__ == "__main__":
    main()
