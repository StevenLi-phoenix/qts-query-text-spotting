"""Convert the legacy (OCR + template tracking) detector's results of ``assets/kaorou-p2`` to prediction JSONL.

Frame / time bookkeeping (verified on ``p2_src.mp4``, see ``docs``-style numbers below)
----------------------------------------------------------------------------------------
* The video has 23590 frames, avg 29.9457 fps (``cv2.CAP_PROP_FPS``), time base 1/16000, and is *not* constant
  frame rate: ``pts[i] - i / 29.9457`` stays within [-0.49, +0.02] frames, whereas the nominal
  ``r_frame_rate`` 30000/1001 drifts up to 19 frames away at the end. ``frame`` = index in presentation order
  (what a sequential ``cv2.VideoCapture.read()`` loop counts) and ``t = pts`` -- never ``frame / fps``.
* ``boxes_v3.json``: keys are exactly that sequential decode index (``track_burn.py`` writes ``i`` of its read
  loop). Boxes are the *censor* boxes, i.e. OCR boxes padded by PAD_X=10 / PAD_Y=7 px on every side.
* ``dets_tpl.jsonl`` (template hits): ``t = index / 29.9457`` to within rounding -> ``index = round(t * 29.9457)``.
* ``dets_a.jsonl`` / ``dets_b.jsonl`` (OCR hits): ``t`` sits on a 1/30 s grid (``t * 30`` is an integer, 3 fps
  sampling) and is a *real time*: the mean text contrast around the box peaks at the frame whose pts is nearest to
  ``t``, not at the frame index ``t * 30``. -> index = frame with the nearest pts. (``round(t * 29.9457)`` would be
  off by one frame for ~27 % of them.)

Because OCR samples are 3 fps and the eval frames are sampled independently, a raw OCR/template source only has a
detection on the eval frames that coincide with one of its samples (``--tolerance`` widens that, in frames);
``boxes_v3`` covers every frame. Only the target query is known to the legacy pipeline: score the result with
``--only-predicted-queries``.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from qts.eval.predictions import PredLine, write_predictions
from qts.io import EvalItem, read_index
from qts.types import Detection

log = logging.getLogger(__name__)

TARGET = "大汉奸陈睿开拍 现招募大汉三名"
CV_FPS = 29.945716248788095  # cv2.CAP_PROP_FPS of p2_src.mp4 = nb_frames / duration
CACHE_DIR = Path("/tmp/yolo-ocr-eval")


def video_timeline(video: Path) -> np.ndarray:
    """Presentation timestamps (seconds) of every frame, in presentation order (cached)."""
    import av

    st = video.stat()
    cache = CACHE_DIR / f"timeline_{video.stem}_{st.st_size}_{int(st.st_mtime)}.npy"
    if cache.exists():
        return np.load(cache)
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        tb = float(s.time_base)
        pts = sorted(p.pts for p in c.demux(s) if p.pts is not None and p.size > 0)
    arr = np.array(pts, dtype=np.float64) * tb
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(cache, arr)
    log.info("video timeline: %d frames, last pts %.3f s (cached in %s)", len(arr), arr[-1], cache)
    return arr


def nearest_frame(pts: np.ndarray, t: float) -> int:
    i = int(np.clip(np.searchsorted(pts, t), 1, len(pts) - 1))
    return i if abs(pts[i] - t) < abs(pts[i - 1] - t) else i - 1


def item_frame(it: EvalItem, pts: np.ndarray, stats: dict[str, int]) -> int | None:
    """Frame index of an eval item: ``frame`` when given (checked against ``t``), else nearest pts of ``t``."""
    if it.frame >= 0:
        if it.t >= 0 and it.frame < len(pts) and abs(pts[it.frame] - it.t) > 0.5 / CV_FPS + 1e-3:
            stats["frame_t_mismatch"] = stats.get("frame_t_mismatch", 0) + 1
        return int(it.frame)
    if it.t >= 0:
        return nearest_frame(pts, it.t)
    return None


def _xywh_quad(x: float, y: float, w: float, h: float) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def load_boxes_v3(path: Path, unpad: tuple[float, float] = (0.0, 0.0)) -> dict[int, list[Detection]]:
    out: dict[int, list[Detection]] = {}
    ux, uy = unpad
    for k, boxes in json.loads(path.read_text()).items():
        out[int(k)] = [
            Detection(quad=_xywh_quad(x + ux, y + uy, max(w - 2 * ux, 1), max(h - 2 * uy, 1)), score=1.0)
            for x, y, w, h in boxes
        ]
    return out


def load_dets(path: Path, pts: np.ndarray, mode: str) -> dict[int, list[Detection]]:
    """``mode``: ``time`` (t is a real time -> nearest pts) or ``index`` (t = index / CV_FPS)."""
    out: dict[int, list[Detection]] = {}
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        d = json.loads(line)
        f = int(round(d["t"] * CV_FPS)) if mode == "index" else nearest_frame(pts, float(d["t"]))
        out.setdefault(f, []).append(
            Detection(quad=_xywh_quad(d["x"], d["y"], d["w"], d["h"]), score=float(d.get("score", 1.0)))
        )
        n += 1
    log.info("%s: %d detections on %d distinct frames (mode=%s)", path.name, n, len(out), mode)
    return out


def convert(
    items: Iterable[EvalItem],
    by_frame: dict[int, list[Detection]],
    pts: np.ndarray,
    query: str,
    tolerance: int = 0,
    clip: str | None = None,
) -> tuple[list[PredLine], dict[str, int]]:
    """One prediction line per eval item whose queries contain ``query``."""
    stats: dict[str, int] = {"items": 0, "lines": 0, "lines_with_dets": 0, "no_frame": 0}
    sorted_frames = np.array(sorted(by_frame), dtype=np.int64)
    lines: list[PredLine] = []
    for it in items:
        if clip is not None and it.clip != clip:
            continue
        if not any(q.text == query for q in it.queries):
            continue
        stats["items"] += 1
        f = item_frame(it, pts, stats)
        if f is None:
            stats["no_frame"] += 1
            continue
        dets: list[Detection] = []
        if tolerance <= 0:
            dets = list(by_frame.get(f, []))
        elif len(sorted_frames):
            j = int(np.argmin(np.abs(sorted_frames - f)))
            if abs(int(sorted_frames[j]) - f) <= tolerance:
                dets = list(by_frame[int(sorted_frames[j])])
        lines.append(PredLine(image=it.image, query=query, dets=dets, ms=None))
        stats["lines"] += 1
        stats["lines_with_dets"] += int(bool(dets))
    return lines, stats


SOURCES = {
    "boxes_v3": "boxes_v3.json",
    "boxes": "boxes.json",
    "dets_a": "dets_a.jsonl",
    "dets_b": "dets_b.jsonl",
    "dets_tpl": "dets_tpl.jsonl",
}


def run(a: argparse.Namespace) -> int:
    old = Path(a.old_dir)
    video = Path(a.video) if a.video else old / "p2_src.mp4"
    pts = video_timeline(video)
    items = list(read_index(Path(a.eval)))
    by_frame: dict[int, list[Detection]] = {}
    for src in a.source:
        path = old / SOURCES.get(src, src)
        if path.suffix == ".json":
            part = load_boxes_v3(path, tuple(float(x) for x in a.unpad.split(",")))
        else:
            mode = a.time_mode if a.time_mode != "auto" else ("index" if "tpl" in path.name else "time")
            part = load_dets(path, pts, mode)
        for f, ds in part.items():
            by_frame.setdefault(f, []).extend(ds)
    lines, stats = convert(items, by_frame, pts, a.query, a.tolerance, a.clip)
    write_predictions(Path(a.out), lines)
    log.info("convert-old: %s", stats)
    if stats.get("frame_t_mismatch"):
        log.warning(
            "%d eval items have |pts[frame] - t| > half a frame: check how the eval set was extracted",
            stats["frame_t_mismatch"],
        )
    print(
        f"wrote {stats['lines']} lines ({stats['lines_with_dets']} with detections) to {a.out}; "
        f"score with --only-predicted-queries"
    )
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "convert-old", help="legacy kaorou-p2 results (boxes_v3.json, dets_*.jsonl) -> prediction JSONL"
    )
    p.add_argument("--eval", required=True, help="eval-set root; its items give the frame <-> image mapping")
    p.add_argument("--old-dir", default="assets/kaorou-p2")
    p.add_argument("--video", help="source video (default <old-dir>/p2_src.mp4), used for the pts timeline")
    p.add_argument(
        "--source",
        nargs="+",
        default=["boxes_v3"],
        help="boxes_v3 | boxes | dets_a | dets_b | dets_tpl or a file name inside --old-dir",
    )
    p.add_argument("--query", default=TARGET)
    p.add_argument("--out", required=True)
    p.add_argument("--clip", default=None, help="only items of this clip id")
    p.add_argument(
        "--time-mode",
        choices=["auto", "time", "index"],
        default="auto",
        help="how dets_*.jsonl 't' maps to a frame: auto = index for dets_tpl, nearest-pts otherwise",
    )
    p.add_argument(
        "--tolerance",
        type=int,
        default=0,
        help="frames: a det source frame within this distance still counts for an eval frame",
    )
    p.add_argument(
        "--unpad", default="0,0", help="shrink boxes_v3 by this many px per side (legacy padding is 10,7)"
    )
    p.set_defaults(fn=run)
