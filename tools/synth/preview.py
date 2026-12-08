"""Render synthetic clips with their labels and query ground truth to PNG files for inspection.

Usage:
    python tools/synth/preview.py --out /tmp/yolo-ocr-synth/preview --n 6 --T 3 [--seed 0] [--split train]
        [--clean] [--wt] [--kinds fancy,crawl]

Writes per clip: f{k}.png (decoded frame), f{k}_label.png (quads: cyan lines, char quads colored by
vis), f0_queries.png (positive spans magenta, ignore yellow, legend), crops.png (×4 zoom of a few
instances), and meta.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

from qts.synth import SynthConfig, SynthGenerator, sample_queries
from qts.synth.preview import crop_zoom, draw_label, draw_queries, save_rgb

log = logging.getLogger("preview")


def _sheet(imgs: list[np.ndarray], width: int = 1600) -> np.ndarray:
    rows, row, rw, rh = [], [], 0, 0
    for im in imgs:
        if rw + im.shape[1] > width and row:
            rows.append((row, rh))
            row, rw, rh = [], 0, 0
        row.append(im)
        rw += im.shape[1] + 4
        rh = max(rh, im.shape[0])
    if row:
        rows.append((row, rh))
    H = sum(h + 4 for _, h in rows)
    out = np.full((max(H, 8), width, 3), 40, np.uint8)
    y = 0
    for r, h in rows:
        x = 0
        for im in r:
            w = min(im.shape[1], width - x)
            out[y : y + im.shape[0], x : x + w] = im[:, :w]
            x += im.shape[1] + 4
        y += h + 4
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("/tmp/yolo-ocr-synth/preview"))
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="train", choices=["train", "heldout"])
    ap.add_argument("--clean", action="store_true", help="no codec / degradation")
    ap.add_argument("--wt", action="store_true", help="force the War Thunder theme")
    ap.add_argument("--no-wt", action="store_true", help="disable the War Thunder theme")
    ap.add_argument("--k", type=int, default=8, help="queries per frame")
    ap.add_argument("--kinds", default="", help="comma list: build only these layout kinds (e.g. fancy,crawl)")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = SynthConfig(clean=a.clean)
    if a.wt:
        cfg.p_war_thunder_theme = 1.0
    if a.no_wt:
        cfg.p_war_thunder_theme = 0.0
    if a.kinds:
        cfg.only_kinds = tuple(k.strip() for k in a.kinds.split(",") if k.strip())
    gen = SynthGenerator(cfg, split=a.split)
    a.out.mkdir(parents=True, exist_ok=True)
    for i in range(a.n):
        seed = a.seed + i
        rng = np.random.default_rng(seed)
        t0 = time.perf_counter()
        clip = gen.generate(rng, T=a.T)
        dt = time.perf_counter() - t0
        d = a.out / f"clip_{seed:05d}"
        for k in range(a.T):
            save_rgb(d / f"f{k}.png", clip.frames[k])
            save_rgb(d / f"f{k}_label.png", draw_label(clip.frames[k], clip.labels[k]))
        qs = sample_queries(clip.labels[0], np.random.default_rng(seed + 10_000), a.k)
        save_rgb(d / "f0_queries.png", draw_queries(clip.frames[0], qs, a.k))
        insts = clip.labels[0].instances
        crops = [crop_zoom(clip.frames[0], inst.quad, 3) for inst in insts[:: max(1, len(insts) // 10)][:10]]
        if crops:
            save_rgb(d / "crops.png", _sheet([c for c in crops if c.shape[1] <= 1600]))
        meta = dict(clip.meta)
        meta["queries"] = [
            {"text": q.text, "present": q.present, "spans": len(q.spans), "ignore": len(q.ignore_spans), "neg_kind": q.neg_kind}
            for q in qs
        ]
        meta["gen_s"] = round(dt, 3)
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        log.info("clip %d: %d instances, %.0f ms, kinds=%s -> %s", seed, len(insts), dt * 1e3, clip.meta["kinds"], d)
    return 0


if __name__ == "__main__":
    sys.exit(main())
