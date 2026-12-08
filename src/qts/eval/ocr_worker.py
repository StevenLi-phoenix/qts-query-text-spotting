"""Full-frame OCR worker: runs inside ``.venv-ocr`` (RapidOCR + onnxruntime-gpu + PP-OCRv6), never imports torch.

``python -m qts.eval.ocr_worker --eval ROOT --config orig|x2|tiles --out raw.jsonl``
(or ``--images a.png b.png``) writes one JSON line per image::

    {"image": ..., "config": "x2", "ms": 143.2,
     "lines": [{"text": "...", "score": 0.99, "quad": [[x, y] * 4],           # tl, tr, br, bl in image pixels
                "chars": [{"c": "大", "s": 0.99, "quad": [[x, y] * 4]}, ...]}]}

``ms`` covers resize / tiling, the detector, the recogniser and the coordinate mapping, not the image read. The
engine is warmed up before the first image so one-off CUDA / cuDNN start-up cost does not pollute the numbers.
Configs: ``orig`` = native resolution, ``x2`` = whole frame upscaled 2x (cubic), ``tiles`` = overlapping tiles
(default 640x360, overlap 96) each upscaled 2x, lines merged afterwards.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

log = logging.getLogger("qts.eval.ocr_worker")
REPO = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_DIR = REPO / "data" / "ocr_models"


def make_engine(
    model_dir: Path,
    version: str = "v6",
    model: str = "medium",
    use_cls: bool = False,
    det_thresh: float = 0.3,
    box_thresh: float = 0.5,
    unclip: float = 1.6,
    gpu: bool = True,
    threads: int = 0,
) -> Any:
    import onnxruntime as ort

    if gpu:
        ort.preload_dlls()
    from rapidocr import LangDet, LangRec, ModelType, OCRVersion, RapidOCR

    ver = {"v4": OCRVersion.PPOCRV4, "v5": OCRVersion.PPOCRV5, "v6": OCRVersion.PPOCRV6}[version]
    mt = {
        "server": ModelType.SERVER,
        "mobile": ModelType.MOBILE,
        "tiny": ModelType.TINY,
        "small": ModelType.SMALL,
        "medium": ModelType.MEDIUM,
    }[model]
    params = {
        "Global.model_root_dir": str(model_dir),
        "Global.text_score": 0.0,  # keep every recognition, the matcher decides
        "Global.max_side_len": 6000,
        "Global.return_word_box": True,
        "Global.return_single_char_box": True,
        "Global.use_cls": use_cls,
        "Global.log_level": "warning",
        "Det.ocr_version": ver,
        "Det.model_type": mt,
        "Det.lang_type": LangDet.CH,
        "Det.thresh": det_thresh,
        "Det.box_thresh": box_thresh,
        "Det.unclip_ratio": unclip,
        "Rec.ocr_version": ver,
        "Rec.model_type": mt,
        "Rec.lang_type": LangRec.CH,
        "EngineConfig.onnxruntime.use_cuda": gpu,
        "EngineConfig.onnxruntime.cuda_ep_cfg.cudnn_conv_algo_search": "HEURISTIC",
    }
    if threads > 0:  # cap the CPU threads of onnxruntime (default: every core)
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = threads
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
    return RapidOCR(params=params)


def _lines_from_result(res: Any, scale: float, dx: float, dy: float) -> list[dict[str, Any]]:
    if res is None or res.boxes is None or res.txts is None:
        return []
    out = []
    words = res.word_results
    for i, (box, txt, sc) in enumerate(zip(res.boxes, res.txts, res.scores)):
        quad = (np.asarray(box, dtype=np.float64).reshape(4, 2) / scale + [dx, dy]).round(2)
        chars = None
        if words is not None and i < len(words) and words[i]:
            chars = [
                {
                    "c": w[0],
                    "s": round(float(w[1]), 4),
                    "quad": (np.asarray(w[2], dtype=np.float64).reshape(4, 2) / scale + [dx, dy])
                    .round(2)
                    .tolist(),
                }
                for w in words[i]
            ]
        out.append({"text": txt, "score": round(float(sc), 4), "quad": quad.tolist(), "chars": chars})
    return out


def _bbox(quad: list[list[float]]) -> tuple[float, float, float, float]:
    a = np.asarray(quad)
    return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())


def merge_lines(lines: list[dict[str, Any]], thr: float = 0.6) -> list[dict[str, Any]]:
    """Drop duplicates produced by overlapping tiles: a line mostly inside a better one is removed."""
    order = sorted(range(len(lines)), key=lambda i: (-len(lines[i]["text"]), -lines[i]["score"]))
    kept: list[int] = []
    for i in order:
        x0, y0, x1, y1 = _bbox(lines[i]["quad"])
        a_i = max((x1 - x0) * (y1 - y0), 1e-6)
        dup = False
        for j in kept:
            u0, v0, u1, v1 = _bbox(lines[j]["quad"])
            iw, ih = min(x1, u1) - max(x0, u0), min(y1, v1) - max(y0, v0)
            if iw > 0 and ih > 0 and iw * ih / min(a_i, max((u1 - u0) * (v1 - v0), 1e-6)) > thr:
                dup = True
                break
        if not dup:
            kept.append(i)
    return [lines[i] for i in sorted(kept)]


def ocr_image(
    engine: Any,
    img: np.ndarray,
    config: str,
    tile: tuple[int, int] = (640, 360),
    overlap: int = 96,
    tile_scale: float = 2.0,
) -> list[dict[str, Any]]:
    h, w = img.shape[:2]
    if config == "orig":
        return _lines_from_result(engine(img), 1.0, 0.0, 0.0)
    if config == "x2":
        big = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return _lines_from_result(engine(big), 2.0, 0.0, 0.0)
    if config == "tiles":
        tw, th = tile
        xs = _starts(w, tw, overlap)
        ys = _starts(h, th, overlap)
        lines: list[dict[str, Any]] = []
        for y in ys:
            for x in xs:
                crop = img[y : y + th, x : x + tw]
                big = cv2.resize(crop, None, fx=tile_scale, fy=tile_scale, interpolation=cv2.INTER_CUBIC)
                lines += _lines_from_result(engine(big), tile_scale, float(x), float(y))
        return merge_lines(lines)
    raise ValueError(f"unknown config {config!r}")


def _starts(total: int, size: int, overlap: int) -> list[int]:
    if total <= size:
        return [0]
    step = size - overlap
    xs = list(range(0, total - size, step)) + [total - size]
    return sorted(set(xs))


def run(a: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = Path(a.eval) if a.eval else None
    names: list[str] = list(a.images or [])
    if root is not None:
        from qts.io import read_index

        names += [it.image for it in read_index(root)]
    seen: set[str] = set()
    names = [n for n in names if not (n in seen or seen.add(n))]
    if a.limit:
        names = names[: a.limit]
    t0 = time.time()
    if a.threads > 0:
        cv2.setNumThreads(a.threads)
    log.info("provider: %s, threads: %s", "CPU" if a.cpu else "CUDA", a.threads or "all")
    engine = make_engine(
        Path(a.model_dir), a.version, a.model, a.cls, a.det_thresh, a.box_thresh, a.unclip, not a.cpu, a.threads
    )
    warm = np.full((720, 1280, 3), 32, dtype=np.uint8)
    cv2.putText(warm, "warm up 123 abc", (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
    for _ in range(2):
        ocr_image(engine, warm, a.config, tuple(int(x) for x in a.tile.split("x")), a.overlap)
    log.info(
        "engine ready in %.1fs (version=%s model=%s config=%s)",
        time.time() - t0,
        a.version,
        a.model,
        a.config,
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tile = tuple(int(x) for x in a.tile.split("x"))
    ms_all: list[float] = []
    tmp_path = out_path.with_name(out_path.name + ".part")  # renamed when complete: an interrupted run leaves no cache
    with tmp_path.open("w", encoding="utf-8") as f:
        for k, name in enumerate(names):
            path = Path(name) if root is None or Path(name).is_absolute() else root / name
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if img is None:
                log.error("cannot read %s", path)
                continue
            t1 = time.perf_counter()
            lines = ocr_image(engine, img, a.config, tile, a.overlap)
            ms = (time.perf_counter() - t1) * 1000
            ms_all.append(ms)
            f.write(
                json.dumps(
                    {"image": name, "config": a.config, "ms": round(ms, 2), "lines": lines},
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (k + 1) % 50 == 0 or k + 1 == len(names):
                log.info("%d/%d images, mean %.1f ms/frame", k + 1, len(names), float(np.mean(ms_all)))
    tmp_path.replace(out_path)
    log.info(
        "wrote %s (%d images, %.1f ms/frame mean, p95 %.1f)",
        out_path,
        len(ms_all),
        float(np.mean(ms_all)) if ms_all else 0.0,
        float(np.percentile(ms_all, 95)) if ms_all else 0.0,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--eval", help="eval-set root (images of its index are processed)")
    p.add_argument("--images", nargs="*", help="extra image paths")
    p.add_argument("--config", choices=["orig", "x2", "tiles"], default="orig")
    p.add_argument("--out", required=True)
    p.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    p.add_argument("--version", choices=["v4", "v5", "v6"], default="v6")
    p.add_argument("--model", choices=["tiny", "small", "medium", "mobile", "server"], default="medium")
    p.add_argument("--cls", action="store_true", help="enable the 0/180 degree text-line classifier")
    p.add_argument("--cpu", action="store_true", help="CPU provider only (no CUDA)")
    p.add_argument("--threads", type=int, default=0, help="onnxruntime / OpenCV CPU threads (0 = all cores)")
    p.add_argument("--det-thresh", type=float, default=0.3)
    p.add_argument("--box-thresh", type=float, default=0.5)
    p.add_argument("--unclip", type=float, default=1.6)
    p.add_argument("--tile", default="640x360")
    p.add_argument("--overlap", type=int, default=96)
    p.add_argument("--limit", type=int, default=0)
    return run(p.parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
