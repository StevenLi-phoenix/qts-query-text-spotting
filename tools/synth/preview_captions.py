"""Label-fidelity previews of the caption categories (big / long / rotated lines).

Usage:
    python tools/synth/preview_captions.py --out /tmp/yolo-ocr-eval/synth_big --n 4 [--clean] [--full]

For each category (xl, l, long, wide, rot90, rot) writes ``<cat>_<seed>.png``: the decoded frame with
line quads (cyan), char quads (colour = visibility), the reading start corner tl (magenta disc) and
an arrow tl -> tr. ``--full`` keeps the normal game-UI scene around the caption instead of the
caption alone. Stdout lists the files with the caption's size and angle.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import cv2
import numpy as np

from qts.synth import SynthConfig, SynthGenerator
from qts.synth.captions import CATEGORIES
from qts.synth.preview import draw_label, save_rgb

log = logging.getLogger("preview_captions")


def mark(img: np.ndarray, inst) -> np.ndarray:
    q = np.asarray(inst.quad, np.float64)
    tl, tr = q[0], q[1]
    cv2.circle(img, tuple(int(round(v)) for v in tl), 7, (255, 0, 255), -1, cv2.LINE_AA)
    cv2.arrowedLine(img, tuple(int(round(v)) for v in tl), tuple(int(round(v)) for v in (tl + (tr - tl) * 0.25)), (255, 0, 255), 2, cv2.LINE_AA, tipLength=0.25)
    return img


def crop_of(img: np.ndarray, inst, max_w: int = 640, margin: int = 24) -> np.ndarray:
    q = np.asarray(inst.quad)
    h, w = img.shape[:2]
    x0, y0 = max(0, int(q[:, 0].min()) - margin), max(0, int(q[:, 1].min()) - margin)
    x1, y1 = min(w, int(q[:, 0].max()) + margin), min(h, int(q[:, 1].max()) + margin)
    c = img[y0:y1, x0:x1]
    k = min(max_w / c.shape[1], 360 / c.shape[0], 3.0)
    return cv2.resize(c, (max(1, int(c.shape[1] * k)), max(1, int(c.shape[0] * k))), interpolation=cv2.INTER_CUBIC)


def sheet(tiles: list[np.ndarray], cols: int = 2, cell: tuple[int, int] = (640, 360)) -> np.ndarray:
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * cell[1], cols * cell[0], 3), 30, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        out[r * cell[1] : r * cell[1] + t.shape[0], c * cell[0] : c * cell[0] + t.shape[1]] = t[: cell[1], : cell[0]]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/tmp/yolo-ocr-eval/synth_big"))
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--full", action="store_true", help="keep the game-UI scene around the caption")
    ap.add_argument("--min-h", type=float, default=0.0, help="keep only captions at least this tall (px)")
    ap.add_argument("--prefix", default="", help="file name prefix (e.g. big_ for the size-filtered set)")
    ap.add_argument("--cats", default=",".join(CATEGORIES))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    for cat in a.cats.split(","):
        cfg = SynthConfig(clean=a.clean)
        if a.full:
            cfg.caption_probs = {k: (1.0 if k == cat else 0.0) for k in cfg.caption_probs}
        else:
            cfg.only_kinds = (f"caption:{cat}",)
        gen = SynthGenerator(cfg)
        tiles: list[np.ndarray] = []
        kept, seed = 0, a.seed - 1
        while kept < a.n and seed < a.seed + 400:
            seed += 1
            clip = gen.generate(np.random.default_rng(seed), 1)
            lab = clip.labels[0]
            caps = [i for i in lab.instances if i.kind == "caption"]
            if not caps:
                continue
            q0 = np.asarray(caps[0].quad, np.float64)
            vis = np.mean([c.vis for c in caps[0].chars if c is not None])
            if vis < 0.8 or (np.linalg.norm(q0[3] - q0[0]) + np.linalg.norm(q0[2] - q0[1])) / 2 < a.min_h:
                continue
            kept += 1
            img = draw_label(clip.frames[0], lab, text=False)
            for inst in lab.instances:
                if inst.kind == "caption":
                    mark(img, inst)
                    tiles.append(crop_of(img, inst))
                    q = np.asarray(inst.quad, np.float64)
                    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
                    w = np.linalg.norm(q[1] - q[0])
                    ang = math.degrees(math.atan2(*(q[1] - q[0])[::-1])) % 360
                    print(f"{cat}_{seed:03d}.png  h={h:.0f} w={w:.0f} angle={ang:.0f} len={len(inst.text)} mode={inst.style.get('mode')}")
            save_rgb(a.out / f"{a.prefix}{cat}_{seed:03d}.png", img)
        if tiles:
            save_rgb(a.out / f"{a.prefix}{cat}_sheet.png", sheet(tiles))
    return 0


if __name__ == "__main__":
    sys.exit(main())
