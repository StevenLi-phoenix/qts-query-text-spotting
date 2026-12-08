"""ICDAR2015 Challenge 4 (incidental scene text, word level) test set -> data/eval/ic15_500.

Reads ch4_test_images.zip and Challenge4_Test_Task1_GT.zip directly (no extraction).
GT line format: x1,y1,...,x4,y4,text   ("###" = unreadable).

  source .venv/bin/activate && python tools/fetch/pubeval_ic15.py [--limit 500]
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pubeval_common as C  # noqa: E402

LG = C.setup_log("pubeval_ic15")
DATASET = "ic15"
DL_DIR = C.DL_ROOT / "ic15"
GT_ZIP = DL_DIR / "Challenge4_Test_Task1_GT.zip"
IMG_ZIP = DL_DIR / "ch4_test_images.zip"


def parse_gt(text: str) -> list[C.SrcInstance]:
    out: list[C.SrcInstance] = []
    for lineno, line in enumerate(text.lstrip("﻿").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        parts = line.split(",", 8)
        if len(parts) != 9:
            LG.warning("malformed GT line %d skipped: %r", lineno, line[:80])
            continue
        try:
            coords = [float(v) for v in parts[:8]]
        except ValueError:
            LG.warning("non-numeric coords on line %d skipped", lineno)
            continue
        text_ = parts[8]
        out.append(
            C.SrcInstance(
                text=text_,
                poly=C.np.asarray(coords, dtype=C.np.float64).reshape(4, 2),
                readable=text_ != "###",
            )
        )
    return out


def iter_images() -> list[C.SrcImage]:
    with zipfile.ZipFile(GT_ZIP) as gz, zipfile.ZipFile(IMG_ZIP) as iz:
        gt_names = {}
        for n in gz.namelist():
            m = re.search(r"gt_img_(\d+)\.txt$", n)
            if m:
                gt_names[int(m.group(1))] = n
        img_names = {}
        for n in iz.namelist():
            m = re.search(r"img_(\d+)\.jpg$", n)
            if m:
                img_names[int(m.group(1))] = n
        LG.info("GT files=%d, image files=%d", len(gt_names), len(img_names))
        missing = sorted(set(gt_names) ^ set(img_names))
        if missing:
            LG.warning("GT/image id mismatch for %d ids: %s", len(missing), missing[:10])
        out: list[C.SrcImage] = []
        for idx in sorted(set(gt_names) & set(img_names)):
            insts = parse_gt(gz.read(gt_names[idx]).decode("utf-8", errors="replace"))
            out.append(
                C.SrcImage(name=f"img_{idx}.jpg", data=iz.read(img_names[idx]), instances=insts)
            )
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default=str(C.EVAL_ROOT / "ic15_500"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    items = C.write_set("ic15_500", DATASET, iter_images(), out, LG, limit=a.limit)
    LG.info("kept %d images", len(items))
    C.report("ic15_500", out, LG)


if __name__ == "__main__":
    main()
