"""CPU OCR of clip frames (run in ``.venv-ocr``): ``PYTHONPATH=src:. .venv-ocr/bin/python -m tools.label_sub.ocr_clip CLIP [--config x2] [--threads 4]``.

Writes ``/tmp/yolo-ocr-ksp/<clip>/ocr_<config>.jsonl`` (one line per frame, same line schema as ``qts.eval.ocr_worker``:
text / score / quad / per-character boxes).  CPU provider only; intra-op threads capped (default 4).
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import cv2
import numpy as np

from qts.eval.ocr_worker import DEFAULT_MODEL_DIR, ocr_image

log = logging.getLogger("label_sub.ocr")
REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "eval" / "ksp_subs"
WORK = Path("/tmp/yolo-ocr-ksp")


def make_cpu_engine(threads: int, version: str = "v6", model: str = "medium"):
    from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    ver = {"v4": OCRVersion.PPOCRV4, "v5": OCRVersion.PPOCRV5, "v6": OCRVersion.PPOCRV6}[version]
    mt = {"small": ModelType.SMALL, "medium": ModelType.MEDIUM, "server": ModelType.SERVER}[model]
    params = {
        "Global.model_root_dir": str(DEFAULT_MODEL_DIR),
        "Global.text_score": 0.0,
        "Global.max_side_len": 6000,
        "Global.return_word_box": True,
        "Global.return_single_char_box": True,
        "Global.use_cls": False,
        "Global.log_level": "warning",
        "Det.ocr_version": ver, "Det.model_type": mt, "Det.lang_type": LangDet.CH,
        "Det.thresh": 0.25, "Det.box_thresh": 0.4, "Det.unclip_ratio": 1.6,
        "Rec.ocr_version": ver, "Rec.model_type": mt, "Rec.lang_type": LangRec.CH,
        "EngineConfig.onnxruntime.use_cuda": False,
        "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        "EngineConfig.onnxruntime.inter_op_num_threads": 1,
    }
    return RapidOCR(params=params)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--config", default="x2", choices=["orig", "x2"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--model", default="small", choices=["small", "medium", "server"])
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    frames = sorted((OUT / "frames" / a.clip).glob("*.png"))[:: a.step]
    if a.limit:
        frames = frames[: a.limit]
    eng = make_cpu_engine(a.threads, model=a.model)
    out = WORK / a.clip / f"ocr_{a.config}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with out.open("w") as f:
        for k, p in enumerate(frames):
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            lines = ocr_image(eng, img, a.config)
            f.write(json.dumps({"frame": int(p.stem), "lines": lines}, ensure_ascii=False) + "\n")
            f.flush()
            if k % 10 == 0:
                log.info("%s %d/%d %.1fs/frame", a.clip, k + 1, len(frames), (time.time() - t0) / (k + 1))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
