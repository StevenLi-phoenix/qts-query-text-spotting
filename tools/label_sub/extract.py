"""Decode the clips of ``common.CLIPS`` to 1280x720 lossless PNG: ``<OUT>/frames/<clip>/<frame>.png`` + ``<WORK>/<clip>/frames.json``."""

from __future__ import annotations

import argparse
import json
import logging

import cv2

from tools.label_sub.common import CLIPS, OUT, SRC, WORK, decode_range, log, to_720


def extract(clip: str) -> int:
    cd = CLIPS[clip]
    d = OUT / "frames" / clip
    d.mkdir(parents=True, exist_ok=True)
    (WORK / clip).mkdir(parents=True, exist_ok=True)
    meta = []
    for idx, pts, rgb in decode_range(SRC, cd.f0, cd.f1):
        im = to_720(rgb)
        cv2.imwrite(str(d / f"{idx:06d}.png"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 3])
        meta.append({"frame": idx, "t": round(pts, 6)})
    (WORK / clip / "frames.json").write_text(json.dumps(meta))
    expect = cd.f1 - cd.f0
    log.info("%s: %d frames written (expected %d) %s..%s", clip, len(meta), expect, meta[0], meta[-1])
    if len(meta) != expect or [m["frame"] for m in meta] != list(range(cd.f0, cd.f1)):
        raise SystemExit(f"{clip}: frame sequence is not contiguous")
    return len(meta)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", default=list(CLIPS))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for c in a.clips:
        extract(c)


if __name__ == "__main__":
    main()
