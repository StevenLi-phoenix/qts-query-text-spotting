"""Shared helpers for the case_p2 labelling tools (paths, exact frame access, boxes, drawing).

Frame numbering used everywhere in ``tools/label``:
``frame`` = 0-based index of the picture in presentation order of ``assets/kaorou-p2/p2_src.mp4``
(= what a sequential ``cv2.VideoCapture.read()`` / PyAV decode loop counts). This is the key used by
the legacy ``boxes_v3.json``. ``pts`` is the decoded presentation timestamp in stream time-base units
(1/16000 s) and ``t = pts * time_base`` in seconds — never ``frame / fps``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger("label.common")

REPO = Path(__file__).resolve().parents[2]
VIDEO = REPO / "assets" / "kaorou-p2" / "p2_src.mp4"
LEGACY_DIR = REPO / "assets" / "kaorou-p2"
CASE_ROOT = REPO / "data" / "eval" / "case_p2"
FRAMES_DIR = CASE_ROOT / "frames"
CHUNKS_DIR = CASE_ROOT / "review" / "chunks"
RESULTS_DIR = CASE_ROOT / "review" / "results"
TMP = Path("/tmp/yolo-ocr-label")

TARGET = "大汉奸陈睿开拍 现招募大汉三名"
CLIP_ID = "case_p2"
FRAME_W, FRAME_H = 1280, 720
# fps that the legacy tools used (cv2.CAP_PROP_FPS of the source); only for mapping legacy "t" → frame.
LEGACY_FPS = 29.945716248788095

KINDS = ("nameplate", "killfeed", "chat", "card", "scoreboard", "other")
CERTAINTIES = ("sure", "unsure")

Box = tuple[float, float, float, float]  # x, y, w, h (pixels, top-left origin)

_CJK_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


def setup_logging(name: str, level: int = logging.INFO) -> logging.Logger:
    """Console + file logging (file under /tmp/yolo-ocr-label/logs)."""
    (TMP / "logs").mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    if not root.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        fh = logging.FileHandler(TMP / "logs" / f"{name}.log", encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(sh)
        root.addHandler(fh)
        root.setLevel(level)
    return logging.getLogger(name)


# --------------------------------------------------------------------------------------------- video


@dataclass(frozen=True)
class VideoIndex:
    """Presentation-ordered PTS of every picture of the source video."""

    pts: np.ndarray  # (N,) int64, sorted
    time_base: float

    def __len__(self) -> int:
        return int(self.pts.shape[0])

    def t(self, frame: int) -> float:
        return float(self.pts[frame] * self.time_base)

    def frame_at(self, t: float) -> int:
        """Frame whose PTS is nearest to ``t`` seconds."""
        target = t / self.time_base
        i = int(np.searchsorted(self.pts, target))
        i = min(max(i, 0), len(self) - 1)
        if i > 0 and abs(self.pts[i - 1] - target) <= abs(self.pts[i] - target):
            i -= 1
        return i


@lru_cache(maxsize=2)
def video_index(video: Path = VIDEO) -> VideoIndex:
    """Demux (no decode) the video stream and return the sorted PTS table."""
    with av.open(str(video)) as c:
        vs = c.streams.video[0]
        pts = sorted(p.pts for p in c.demux(vs) if p.pts is not None)
        tb = float(vs.time_base)
    log.info("video index: %d pictures, %.3fs, time_base=%g", len(pts), pts[-1] * tb, tb)
    return VideoIndex(np.asarray(pts, dtype=np.int64), tb)


def iter_frames(frames: Iterable[int], video: Path = VIDEO) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(frame, pts, rgb)`` for the requested frame indices (any order in, ascending out).

    Decodes sequentially from the keyframe before each run of requested frames; the picture is
    identified by its decoded PTS (checked against the PTS table), not by counting from a seek.
    """
    vi = video_index(video)
    want = sorted(set(int(f) for f in frames))
    if not want:
        return
    if want[0] < 0 or want[-1] >= len(vi):
        raise IndexError(f"frame out of range: {want[0]}..{want[-1]} (video has {len(vi)})")
    pts_to_frame = {int(p): i for i, p in enumerate(vi.pts)}
    wanted = set(want)
    with av.open(str(video)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        pos = 0
        while pos < len(want):
            first = want[pos]
            c.seek(int(vi.pts[first]), stream=vs, backward=True, any_frame=False)
            last_idx = -1
            for fr in c.decode(vs):
                idx = pts_to_frame.get(int(fr.pts))
                if idx is None:
                    raise RuntimeError(f"decoded PTS {fr.pts} not in the PTS table")
                last_idx = idx
                if idx in wanted and idx >= first:
                    yield idx, int(fr.pts), fr.to_ndarray(format="rgb24")
                    while pos < len(want) and want[pos] <= idx:
                        pos += 1
                    if pos >= len(want):
                        break
                    # jump when the next wanted frame is far away (beyond ~1 GOP)
                    if want[pos] - idx > 200:
                        break
            if last_idx == -1:
                raise RuntimeError(f"no frame decoded after seeking to frame {first}")
            if pos < len(want) and want[pos] <= last_idx and last_idx >= len(vi) - 1:
                raise RuntimeError("ran off the end of the video")


def read_frames(frames: Sequence[int], video: Path = VIDEO) -> dict[int, np.ndarray]:
    """Decode a (small) set of frames into memory: {frame: rgb}."""
    return {i: img for i, _, img in iter_frames(frames, video)}


# --------------------------------------------------------------------------------------- frame table


def load_frame_table(root: Path = CASE_ROOT) -> list[dict]:
    """Rows of ``frames.jsonl`` (written by sample_frames.py), ordered by frame."""
    rows = [json.loads(line) for line in (root / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    return sorted(rows, key=lambda r: r["frame"])


def frame_png(frame: int, root: Path = CASE_ROOT) -> Path:
    return root / "frames" / f"f{frame:06d}.png"


def load_png_rgb(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def save_png_rgb(path: Path, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 6]):
        raise OSError(f"cannot write {path}")


# --------------------------------------------------------------------------------------------- boxes


def clip_box(b: Box, w: int = FRAME_W, h: int = FRAME_H) -> Box:
    x0, y0 = max(0.0, b[0]), max(0.0, b[1])
    x1, y1 = min(float(w), b[0] + b[2]), min(float(h), b[1] + b[3])
    return (x0, y0, max(0.0, x1 - x0), max(0.0, y1 - y0))


def box_iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def box_cover(a: Box, b: Box) -> float:
    """Fraction of ``a`` covered by ``b``."""
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    area = a[2] * a[3]
    return ix * iy / area if area > 0 else 0.0


def box_union(a: Box, b: Box) -> Box:
    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
    x1, y1 = max(a[0] + a[2], b[0] + b[2]), max(a[1] + a[3], b[1] + b[3])
    return (x0, y0, x1 - x0, y1 - y0)


def box_to_quad(b: Box) -> np.ndarray:
    x, y, w, h = b
    return np.asarray([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def round_box(b: Box) -> list[float]:
    return [round(float(v), 1) for v in b]


# ------------------------------------------------------------------------------------------- drawing


@lru_cache(maxsize=16)
def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _CJK_FONTS:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    log.warning("no CJK font found, falling back to PIL default")
    return ImageFont.load_default()


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    size: int = 14,
    fg: tuple[int, int, int] = (255, 255, 0),
    bg: tuple[int, int, int] | None = (0, 0, 0),
) -> tuple[int, int]:
    """Draw ``text`` with an opaque background; returns its (w, h)."""
    f = font(size)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    w, h = r - l + 4, b - t + 4
    if bg is not None:
        draw.rectangle([xy[0], xy[1], xy[0] + w, xy[1] + h], fill=bg)
    draw.text((xy[0] + 2 - l, xy[1] + 2 - t), text, font=f, fill=fg)
    return int(w), int(h)


def upscale(rgb: np.ndarray, scale: int, mode: str = "lanczos") -> np.ndarray:
    interp = cv2.INTER_NEAREST if mode == "nearest" else cv2.INTER_LANCZOS4
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=interp)


def crop_rgb(rgb: np.ndarray, b: Box, pad: float = 0.0) -> tuple[np.ndarray, tuple[int, int]]:
    """Crop ``b`` (+pad) clipped to the image; returns (crop, (x0, y0) origin in the frame)."""
    h, w = rgb.shape[:2]
    x0 = int(max(0, np.floor(b[0] - pad)))
    y0 = int(max(0, np.floor(b[1] - pad)))
    x1 = int(min(w, np.ceil(b[0] + b[2] + pad)))
    y1 = int(min(h, np.ceil(b[1] + b[3] + pad)))
    return rgb[y0:y1, x0:x1], (x0, y0)


def to_pil(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb)


def fmt_time(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"
