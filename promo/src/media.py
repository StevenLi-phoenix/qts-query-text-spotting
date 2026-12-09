"""Footage access by source timestamp (PTS), traces, privacy masks.

Frames are always picked by the container's PTS: for a requested source time s the shown frame is the last one
with pts <= s. A 30 fps source at 60 fps output therefore shows every frame twice, never skips or reorders one, and
the variable-rate case recording stays in sync with its traces (which carry the same PTS).
"""
from __future__ import annotations

import bisect
import json
import logging
import os
from functools import lru_cache
from pathlib import Path

import av
import cv2
import numpy as np
import skia

import kit

log = logging.getLogger("media")
QTS = Path(os.environ.get("QTS_REPO", Path.home() / "Codes" / "yolo-ocr"))
WORK = kit.ROOT / "work"

SRC = {
    "wt": QTS / "assets/kaorou-p2/p2_src.mp4",                 # War Thunder recording, 1280x720, ~29.95 fps VFR
    "ksp": QTS / "data/eval_src/yt_J6ZHrNRN6UQ/src.mp4",        # KSP video (Kerbas), 1920x1080, 30 fps
}
E2E = QTS / "runs/final/e2e"

# privacy: regions of the War Thunder recording (720p px) that are blurred in every frame we show: the video
# platform's watermark with the uploader's name (top right), the kill feed with account names (bottom right)
# and the session / ID line (bottom left).
WT_PRIVACY = [(930, 0, 1280, 60), (880, 560, 1280, 702), (0, 698, 1280, 720)]


def privacy_wt(rgb: np.ndarray) -> np.ndarray:
    out = rgb.copy()
    for x0, y0, x1, y1 in WT_PRIVACY:
        reg = out[y0:y1, x0:x1]
        if reg.size == 0: continue
        h, w = reg.shape[:2]
        small = cv2.resize(reg, (max(1, w // 12), max(1, h // 12)), interpolation=cv2.INTER_AREA)
        reg[:] = cv2.GaussianBlur(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), 6)
    return out


def redact_quads(rgb: np.ndarray, quads, grow: float = 0.45, block: int = 0) -> np.ndarray:
    """pixelate + blur the given quads (source px), grown by `grow` x text height on every side"""
    out = rgb
    for q in quads:
        q = np.asarray(q, np.float32)
        h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]), 6.0)
        cx, cy = q.mean(0)
        g = q + (q - [cx, cy]) / np.maximum(np.linalg.norm(q - [cx, cy], axis=1, keepdims=True), 1e-3) * h * grow
        x0, y0 = np.floor(g.min(0) - h * 0.2).astype(int); x1, y1 = np.ceil(g.max(0) + h * 0.2).astype(int)
        x0, y0 = max(0, x0), max(0, y0); x1, y1 = min(out.shape[1], x1), min(out.shape[0], y1)
        if x1 <= x0 or y1 <= y0: continue
        reg = out[y0:y1, x0:x1]
        b = block or max(4, int(h * 0.55))
        small = cv2.resize(reg, (max(1, (x1 - x0) // b), max(1, (y1 - y0) // b)), interpolation=cv2.INTER_AREA)
        pix = cv2.resize(small, (x1 - x0, y1 - y0), interpolation=cv2.INTER_NEAREST)
        pix = cv2.GaussianBlur(pix, (0, 0), max(1.5, h * 0.25))
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.fillPoly(mask, [np.round(g - [x0, y0]).astype(np.int32)], 255)
        mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=2)
        m = (cv2.GaussianBlur(mask, (0, 0), 2.0).astype(np.float32) / 255.0)[..., None]
        reg[:] = (pix * m + reg * (1 - m)).astype(np.uint8)
    return out


@lru_cache(maxsize=32)
def packet_pts(path: str) -> list[float]:
    """presentation times of every frame (demux only), sorted"""
    with av.open(path) as c:
        st = c.streams.video[0]
        pts = sorted(float(p.pts * st.time_base) for p in c.demux(st) if p.pts is not None and p.size > 0)
    return pts


class Video:
    """sequential-friendly frame access by source time; `src_offset` maps this file's PTS to the source clock"""

    def __init__(self, path: Path | str, src_offset: float = 0.0, post=None):
        self.path = str(path); self.src_offset = src_offset; self.post = post
        self.pts = packet_pts(self.path)
        self._c = None; self._it = None; self._cur = None; self._next = None
        self._img_key = None; self._img = None; self._rgb = None

    def _open(self, t: float):
        if self._c is None:
            self._c = av.open(self.path); self._st = self._c.streams.video[0]; self._st.thread_type = "AUTO"
        self._c.seek(int(max(0.0, t - 1.5) / self._st.time_base), stream=self._st, backward=True)
        self._it = self._c.decode(self._st); self._cur = None; self._next = None

    def _pull(self):
        try:
            fr = next(self._it)
        except StopIteration:
            return None
        return float(fr.pts * self._st.time_base), fr

    def index_of(self, t_file: float) -> int:
        return max(0, bisect.bisect_right(self.pts, t_file + 1e-6) - 1)

    def frame(self, src_t: float) -> tuple[np.ndarray, int]:
        """RGB frame shown at source time src_t, and its index in this file"""
        i = self.index_of(src_t - self.src_offset)
        want = self.pts[i]
        if self._cur is not None and abs(self._cur[0] - want) < 1e-6:
            return self._rgb, i
        if self._cur is None or want < self._cur[0] - 1e-6 or want > self._cur[0] + 2.5:
            self._open(want)
        while True:
            nxt = self._pull()
            if nxt is None: break
            self._cur = nxt
            if nxt[0] >= want - 1e-6: break
        rgb = self._cur[1].to_ndarray(format="rgb24")
        if self.post is not None: rgb = self.post(rgb, i)
        self._rgb = rgb
        return rgb, i

    def image(self, src_t: float) -> tuple[skia.Image, int]:
        rgb, i = self.frame(src_t)
        if self._img_key != i:
            self._img = kit.to_image(rgb); self._img_key = i
        return self._img, i

    def close(self):
        if self._c is not None: self._c.close(); self._c = None


def load_traces(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path)]


class Demo:
    """an e2e product render (out.mp4) with its traces, plus the matching source clip; both indexed by source time"""

    def __init__(self, name: str, src_key: str, post_src=None, post_out=None):
        d = E2E / name
        self.traces = load_traces(d / "traces.jsonl")
        self.t0 = self.traces[0]["pts"]
        self.t_end = self.traces[-1]["pts"]
        self.out = Video(d / "out.mp4", src_offset=self.t0, post=post_out)
        self.src = Video(SRC[src_key], post=post_src)
        self._tp = [r["pts"] for r in self.traces]

    def items(self, src_t: float) -> list[dict]:
        i = max(0, bisect.bisect_right(self._tp, src_t + 1e-6) - 1)
        return self.traces[i]["items"]

    def close(self):
        self.out.close(); self.src.close()


@lru_cache(maxsize=4)
def npz(path: str):
    return dict(np.load(path, allow_pickle=False))
