"""Render tracked text boxes into a video: mask (mosaic / blur / fill) or replace (translated text pasted into the quad).

    # mask every occurrence of the queries found in a detection JSONL (qts.video output or any detector's JSONL)
    python -m qts.apply mask --video in.mp4 --pred dets.jsonl --out out.mp4 --style mosaic [--start 205 --end 215]

    # replace a string by another one: same position, size, angle and perspective as the tracked quad
    python -m qts.apply replace --video in.mp4 --pred dets.jsonl --out out.mp4 --replace "Bill's Mun Rocket=比尔的登月火箭"

    # the polygons the two commands above would draw, without rendering (tracking + post-processing are identical);
    # --eval-root/--eval-pred turn them into a prediction file of an eval set for `python -m qts.eval score`
    python -m qts.apply export --video in.mp4 --pred dets.jsonl --save-traces traces.jsonl [--eval-root data/eval/X --eval-pred pred.jsonl]

The pipeline is: prediction JSONL -> ``qts.track`` (association + post-processing; ``--no-track`` skips it and renders
the raw detections) -> per-frame quads -> streaming decode / draw / encode (libx264, CRF) -> mux the original audio.
Quads are filled as polygons (not bounding boxes); the replacement text is rendered upright on a canvas and warped
with the homography canvas -> quad, so rotation, scale and perspective follow the tracked corners. Output frames keep
the source presentation timestamps (variable frame rate included) and the audio is stream-copied from the source.

Any prediction JSONL works: times come from ``pts`` / ``frame`` in the lines, else from ``--index`` (an eval-set
``index.jsonl`` with ``t`` per image), else from the trailing number of the image name (as a frame number).
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import logging
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any

import av
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qts.track import (
    KIND_DET,
    KIND_EXTEND,
    Clock,
    PostConfig,
    Trace,
    TrackDet,
    TrackerConfig,
    configs_from_args,
    _ccw,
    expand_quad,
    postprocess,
    quad_area,
    quad_hw,
    read_sequences,
    run_tracker,
    scale_post_config,
    traces_to_frames,
)
from qts.io import detection_to_dict, read_index
from qts.types import Detection
from qts.video import iter_frames, list_frame_times, probe

log = logging.getLogger(__name__)

# replace pastes visible text: a false hit (score 0.4-0.5 on scenery) is worse than a missed one, so tracks start higher than for masking
REPLACE_DEFAULTS = ("tracker.high_score=0.6",)  # user --set values come after and win
NESTED_INSIDE = 0.6  # replace mode: a quad this much inside a longer replaced query's quad is part of it

DEFAULT_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


# --------------------------------------------------------------------------------------------- styles
@dataclass
class MaskStyle:
    mode: str = "mosaic"  # mosaic | blur | fill
    block: float = 0.40  # mosaic cell size, fraction of text height (>= min_block px)
    min_block: int = 4
    blur_sigma: float = 0.45  # gaussian sigma, fraction of text height (>= 2 px)
    color: tuple[int, int, int] | None = (0, 0, 0)  # fill colour; None = mean colour of the region
    feather: float = 0.0  # soft edge, fraction of text height (0 = hard polygon edge)


@dataclass
class ReplaceStyle:
    erase: str = "inpaint"  # inpaint (neighbourhood fill) | blur | bar (solid colour from the surroundings) | none
    erase_pad: float = 0.06  # the erased region extends this fraction of the text height beyond the quad
    font: str | None = None  # path; default Noto Sans CJK Bold
    color: tuple[int, int, int] | None = None  # None = estimated main colour of the original text
    outline: tuple[int, int, int] | None | str = "auto"  # "auto" contrasting colour, None = no outline, or RGB
    outline_w: float = 0.07  # outline width, fraction of text height
    fit: str = "contain"  # contain: keep aspect, squeeze horizontally only when too wide | stretch: fill the quad width
    fill_h: float = 0.9  # ink height of the text as a fraction of the quad height
    align: str = "center"  # left | center | right inside the quad
    opacity: float = 1.0
    color_ema: float = 0.25  # temporal smoothing of the estimated colours per track


@dataclass
class RenderConfig:
    kind: str = "mask"  # mask | replace
    mask: MaskStyle = field(default_factory=MaskStyle)
    replace: ReplaceStyle = field(default_factory=ReplaceStyle)
    mapping: dict[str, str] = field(default_factory=dict)  # query -> replacement text (replace mode)
    debug: bool = False  # draw the quads (green detected, yellow interpolated, red extended) on top


@dataclass
class EncodeConfig:
    codec: str = "libx264"
    crf: int = 18
    preset: str = "medium"
    threads: int = 2
    audio: str = "copy"  # copy | none | aac
    pix_fmt: str = "yuv420p"


# --------------------------------------------------------------------------------------------- drawing
def _roi(quad: np.ndarray, shape: tuple[int, ...], pad: float) -> tuple[int, int, int, int] | None:
    H, W = shape[:2]
    x0 = int(math.floor(quad[:, 0].min() - pad))
    y0 = int(math.floor(quad[:, 1].min() - pad))
    x1 = int(math.ceil(quad[:, 0].max() + pad)) + 1
    y1 = int(math.ceil(quad[:, 1].max() + pad)) + 1
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    return x0, y0, x1, y1


def _poly_mask(quad: np.ndarray, roi: tuple[int, int, int, int], grow: float = 0.0, feather: float = 0.0) -> np.ndarray:
    """Float mask (0..1) of the quad polygon inside ``roi``; ``grow`` px dilation, ``feather`` px soft edge."""
    x0, y0, x1, y1 = roi
    sh = 4  # sub-pixel precision of the polygon fill
    pts = np.round((quad - [x0, y0]) * (1 << sh)).astype(np.int32)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillConvexPoly(m, pts, 255, lineType=cv2.LINE_AA, shift=sh)
    if grow > 0.5:
        k = int(round(grow)) * 2 + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    f = m.astype(np.float32) / 255.0
    if feather > 0.5:
        k = int(feather) * 2 + 1
        f = cv2.GaussianBlur(f, (k, k), feather / 2)
    return f


def mask_frame(img: np.ndarray, quads: Sequence[np.ndarray], st: MaskStyle) -> None:
    """In-place mask of every quad polygon (RGB uint8 frame)."""
    for q in quads:
        h, _ = quad_hw(q)
        h = max(h, 4.0)
        sigma = max(st.blur_sigma * h, 2.0)
        roi = _roi(q, img.shape, pad=3 * sigma if st.mode == "blur" else 0)
        if roi is None:
            continue
        x0, y0, x1, y1 = roi
        patch = img[y0:y1, x0:x1]
        if st.mode == "mosaic":
            b = max(int(round(st.block * h)), st.min_block)
            # cells anchored to the frame grid so a static quad keeps the same cells from frame to frame
            gx0, gy0 = (x0 // b) * b, (y0 // b) * b
            big = img[gy0:y1, gx0:x1]
            big = cv2.copyMakeBorder(big, 0, -big.shape[0] % b, 0, -big.shape[1] % b, cv2.BORDER_REPLICATE)
            small = cv2.resize(big, (big.shape[1] // b, big.shape[0] // b), interpolation=cv2.INTER_AREA)
            eff = cv2.resize(small, (small.shape[1] * b, small.shape[0] * b), interpolation=cv2.INTER_NEAREST)
            eff = eff[y0 - gy0 : y0 - gy0 + (y1 - y0), x0 - gx0 : x0 - gx0 + (x1 - x0)]
        elif st.mode == "blur":
            k = int(sigma * 3) * 2 + 1
            eff = cv2.GaussianBlur(patch, (k, k), sigma, borderType=cv2.BORDER_REPLICATE)
        elif st.mode == "fill":
            mm = _poly_mask(q, roi) > 0.5
            col = np.array(st.color if st.color is not None else (patch[mm].mean(axis=0) if mm.any() else (0, 0, 0)), np.uint8)
            eff = np.empty_like(patch)
            eff[:] = col
        else:
            raise ValueError(f"unknown mask mode {st.mode}")
        m = _poly_mask(q, roi, feather=st.feather * h)[:, :, None]
        patch[:] = (eff * m + patch * (1 - m)).astype(np.uint8)


@functools.lru_cache(maxsize=16)
def _font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    cands = ([path] if path else []) + list(DEFAULT_FONTS)
    for c in cands:
        if c and Path(c).exists():
            return ImageFont.truetype(c, size)
    raise FileNotFoundError(f"no usable font among {cands}")


def _canonical(img: np.ndarray, quad: np.ndarray, wc: int, hc: int) -> np.ndarray:
    """The quad region warped to an upright (hc, wc) rectangle."""
    dst = np.array([[0, 0], [wc, 0], [wc, hc], [0, hc]], np.float32)
    m = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(img, m, (wc, hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def estimate_colors(img: np.ndarray, quad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(text colour, background colour) of the text in ``quad``: background = median of the outer border of the
    upright region, text = mean of the pixels farthest from the background (top 12%)."""
    h, w = quad_hw(quad)
    wc, hc = max(int(w), 8), max(int(h), 8)
    can = _canonical(img, quad, wc, hc).astype(np.float32)
    b = max(int(0.12 * hc), 1)
    ring = np.concatenate([can[:b].reshape(-1, 3), can[-b:].reshape(-1, 3), can[:, :b].reshape(-1, 3), can[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    inner = can[b:-b, b:-b].reshape(-1, 3) if hc > 2 * b + 2 and wc > 2 * b + 2 else can.reshape(-1, 3)
    d = np.linalg.norm(inner - bg, axis=1)
    k = max(int(0.12 * len(d)), 1)
    fg = inner[np.argsort(d)[-k:]].mean(axis=0)
    return fg, bg


def _luma(c: np.ndarray) -> float:
    return float(0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2])


class ReplaceRenderer:
    """Erase the original text and paste a rendered translation into the tracked quad."""

    def __init__(self, st: ReplaceStyle) -> None:
        self.st = st
        self._col: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # track id -> smoothed (text, bg) colours

    def _colors(self, img: np.ndarray, quad: np.ndarray, tid: int) -> tuple[np.ndarray, np.ndarray]:
        fg, bg = estimate_colors(img, quad)
        old = self._col.get(tid)
        if old is not None:
            a = self.st.color_ema
            fg, bg = (1 - a) * old[0] + a * fg, (1 - a) * old[1] + a * bg
        self._col[tid] = (fg, bg)
        return fg, bg

    def erase(self, img: np.ndarray, quad: np.ndarray, bg: np.ndarray) -> None:
        st = self.st
        if st.erase == "none":
            return
        h, _ = quad_hw(quad)
        pad = st.erase_pad * h
        roi = _roi(quad, img.shape, pad + max(h, 6))
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        patch = img[y0:y1, x0:x1]
        m = _poly_mask(quad, roi, grow=pad)
        if st.erase == "inpaint":
            w = quad_hw(quad)[1]
            if w >= 1.5 * h and h >= 8:  # a line of text: interpolate between the rows above and below it, in the quad's own frame
                self._erase_between(img, quad, pad, h)
            else:
                mk = (m > 0.3).astype(np.uint8) * 255
                patch[:] = cv2.inpaint(np.ascontiguousarray(patch), mk, 3, cv2.INPAINT_TELEA)
        elif st.erase == "blur":
            sg = max(0.5 * h, 2.0)
            k = int(sg * 3) * 2 + 1
            eff = cv2.GaussianBlur(patch, (k, k), sg, borderType=cv2.BORDER_REPLICATE)
            patch[:] = (eff * m[:, :, None] + patch * (1 - m[:, :, None])).astype(np.uint8)
        elif st.erase == "bar":
            col = np.clip(bg, 0, 255).astype(np.float32)
            patch[:] = (col * m[:, :, None] + patch * (1 - m[:, :, None])).astype(np.uint8)
        else:
            raise ValueError(f"unknown erase mode {st.erase}")

    def _erase_between(self, img: np.ndarray, quad: np.ndarray, pad: float, h: float) -> None:
        """Fill the (grown) quad by interpolating, column by column, between the context rows just above and just below it in
        the quad's upright frame. Unlike a general inpaint it never drags the colour of a neighbour on the left / right (a face,
        an icon) into a long hole; a vertical structure crossing the text simply continues straight through."""
        hole = expand_quad(quad, pad, pad)
        hh, ww = quad_hw(hole)
        ctx = max(3.0, 0.15 * hh)
        big = expand_quad(hole, 0, ctx)  # hole + context rows above and below
        wc, hb = max(int(round(ww)), 4), max(int(round(hh + 2 * ctx)), 8)
        c = max(int(round(ctx)), 2)
        hc = hb - 2 * c
        can = _canonical(img, big, wc, hb).astype(np.float32)
        sg = max(0.25 * hh, 1.0)
        k = int(sg * 3) * 2 + 1
        top = cv2.GaussianBlur(can[:c].mean(axis=0, keepdims=True), (k, 1), sg, borderType=cv2.BORDER_REPLICATE)  # (1, wc, 3)
        bot = cv2.GaussianBlur(can[hb - c :].mean(axis=0, keepdims=True), (k, 1), sg, borderType=cv2.BORDER_REPLICATE)
        a = ((np.arange(hc, dtype=np.float32) + 0.5) / hc)[:, None, None]
        fill = (1 - a) * top + a * bot  # (hc, wc, 3)
        canv = can.copy()
        canv[c : c + hc] = fill
        roi = _roi(big, img.shape, 2)
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        src = np.array([[0, 0], [wc, 0], [wc, hb], [0, hb]], np.float32)
        m = cv2.getPerspectiveTransform(src, (big - [x0, y0]).astype(np.float32))
        warped = cv2.warpPerspective(canv, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        mask = _poly_mask(hole, roi, feather=max(1.0, 0.04 * h))[:, :, None]
        patch = img[y0:y1, x0:x1]
        patch[:] = np.clip(warped * mask + patch.astype(np.float32) * (1 - mask), 0, 255).astype(np.uint8)

    def canvas(self, text: str, wc: int, hc: int, fg: np.ndarray, bg: np.ndarray) -> np.ndarray:
        """Premultiplied RGBA float canvas (hc, wc, 4) with the text laid out inside the quad rectangle."""
        st = self.st
        ow = max(int(round(st.outline_w * hc)), 1) if st.outline is not None else 0
        # font size: the INK (glyphs + outline, the same convention as the detected quad) fills ``fill_h`` of the quad height
        t0, b0 = _font(st.font, 100).getbbox(text, stroke_width=ow)[1::2]
        ink100 = max(b0 - t0 - 2 * ow, 1)
        size = max(int(round((st.fill_h * hc - 2 * ow) * 100.0 / ink100)), 6)
        font = _font(st.font, size)
        l, t, r, b = font.getbbox(text, stroke_width=ow)
        tw, th = r - l, b - t
        pad = ow + 2
        lay = Image.new("RGBA", (tw + 2 * pad, th + 2 * pad), (0, 0, 0, 0))
        col = tuple(int(round(float(x))) for x in (np.array(st.color) if st.color is not None else np.clip(fg, 0, 255)))
        if st.outline == "auto":
            ocol = (0, 0, 0) if _luma(np.array(col)) > 128 else (255, 255, 255)
        elif st.outline is None:
            ocol = None
        else:
            ocol = tuple(st.outline)  # type: ignore[arg-type]
        d = ImageDraw.Draw(lay)
        if ocol is not None:
            d.text((pad - l, pad - t), text, font=font, fill=col + (255,), stroke_width=ow, stroke_fill=ocol + (255,))
        else:
            d.text((pad - l, pad - t), text, font=font, fill=col + (255,))
        arr = np.asarray(lay, dtype=np.float32) / 255.0
        lw, lh = arr.shape[1], arr.shape[0]
        # scale the laid-out text: the height follows the quad; width squeezes only when the text is too wide
        sx = 1.0
        if st.fit == "stretch":
            sx = wc / max(lw, 1)
        elif lw > wc:
            sx = wc / lw
        nw, nh = max(int(round(lw * sx)), 1), lh
        if th > hc:  # ink taller than the quad (tiny quads, the 6 px font floor)
            s = hc / th
            nw, nh = max(int(round(lw * sx * s)), 1), max(int(round(lh * s)), 1)
        if (nw, nh) != (lw, lh):
            arr = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_AREA)
        can = np.zeros((hc, wc, 4), np.float32)
        ox = {"left": 0, "center": (wc - nw) // 2, "right": wc - nw}[st.align]
        oy = (hc - nh) // 2
        sx0, sy0 = max(-ox, 0), max(-oy, 0)  # the transparent pad around the ink may stick out of the quad: crop it evenly
        x0, y0 = max(ox, 0), max(oy, 0)
        sub = arr[sy0 : sy0 + hc - y0, sx0 : sx0 + wc - x0]
        can[y0 : y0 + sub.shape[0], x0 : x0 + sub.shape[1]] = sub
        can[..., :3] *= can[..., 3:4]  # premultiply
        return can

    def draw(self, img: np.ndarray, erase_quad: np.ndarray, text: str, tid: int, quad: np.ndarray | None = None) -> None:
        st = self.st
        quad = erase_quad if quad is None else quad
        h, w = quad_hw(quad)
        if h < 2 or w < 2:
            return
        fg, bg = self._colors(img, quad, tid)
        self.erase(img, erase_quad, bg)
        wc, hc = max(int(round(w)), 4), max(int(round(h)), 4)
        can = self.canvas(text, wc, hc, fg, bg)
        roi = _roi(quad, img.shape, 2)
        if roi is None:
            return
        x0, y0, x1, y1 = roi
        src = np.array([[0, 0], [wc, 0], [wc, hc], [0, hc]], np.float32)
        dst = (quad - [x0, y0]).astype(np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(can, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        a = np.clip(warped[..., 3:4], 0, 1) * st.opacity
        patch = img[y0:y1, x0:x1].astype(np.float32)
        patch = warped[..., :3] * 255.0 * st.opacity + patch * (1 - a)
        img[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)


def drop_nested(items: Sequence[tuple[Any, np.ndarray, float, int]], mapping: dict[str, str]) -> list[tuple[Any, np.ndarray, float, int]]:
    """Replace mode: an occurrence of a short query that sits inside the occurrence of a longer replaced query it is part of
    ("Bill" at the start of "Bill's Mun Rocket") is already covered by the longer one; drawing both would write twice."""
    out = []
    for it in items:
        tc, q = it[0], it[1]
        nested = False
        for ot in items:
            oc, oq = ot[0], ot[1]
            if oc is not tc and len(oc.query) > len(tc.query) and tc.query in oc.query and oc.query in mapping and _inside(q, oq) >= NESTED_INSIDE:
                nested = True
                break
        if not nested:
            out.append(it)
    return out


def _inside(a: np.ndarray, b: np.ndarray) -> float:
    """Share of quad ``a`` that lies inside convex quad ``b``."""
    aa = quad_area(a)
    if aa < 1e-6 or quad_area(b) < 1e-6:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(_ccw(a).astype(np.float32), _ccw(b).astype(np.float32))
    return float(inter) / aa


def draw_debug(img: np.ndarray, items: Sequence[tuple[int, np.ndarray, int]]) -> None:
    for tid, q, kind in items:
        col = {KIND_DET: (0, 255, 0), KIND_EXTEND: (255, 0, 0)}.get(kind, (255, 255, 0))
        cv2.polylines(img, [np.round(q).astype(np.int32)], True, col, 1, cv2.LINE_AA)
        cv2.putText(img, str(tid), tuple(np.round(q[0]).astype(int)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)


# --------------------------------------------------------------------------------------------- pipeline
def build_traces(
    pred: Path,
    video: Path,
    start: float,
    end: float | None,
    index_root: Path | None,
    queries: Sequence[str] | None,
    tcfg: TrackerConfig,
    pcfg: PostConfig | None,
    clock_times: np.ndarray | None = None,
) -> tuple[list[Trace], Clock]:
    """Prediction JSONL -> traces on the clock of ``video`` frames in ``[start, end)``."""
    times = clock_times if clock_times is not None else list_frame_times(video, start, end)
    info = probe(video)
    n = len(times)
    seqs = read_sequences(pred, index_root)
    observed = np.zeros(n, bool)
    cut = np.zeros(n, bool)
    per_frame: dict[int, dict[str, list[TrackDet]]] = {}
    tol = 0.5 * float(np.median(np.diff(times))) if n > 1 else 0.02
    n_drop = 0
    for seq in seqs:
        in_frames = seq.t_in_frames  # a property that scans every frame: once per sequence, not per frame
        for r in seq.frames:
            t = r.t / info.avg_fps if in_frames else r.t
            i = int(np.searchsorted(times, t))
            cand = [j for j in (i - 1, i) if 0 <= j < n]
            if not cand:
                n_drop += 1
                continue
            j = min(cand, key=lambda k: abs(times[k] - t))
            if abs(times[j] - t) > tol:
                n_drop += 1
                continue
            observed[j] = True
            cut[j] = r.cut >= tcfg.cut_thr
            d = per_frame.setdefault(j, {})
            for q, ds in r.dets.items():
                if queries is not None and q not in queries:
                    continue
                d.setdefault(q, []).extend(TrackDet(np.asarray(x.quad, np.float32), x.score) for x in ds)
    if n_drop:
        log.warning("%d prediction frames fall outside the video range [%.2f, %s) or off the frame grid, ignored", n_drop, start, end)
    clock = Clock(times, observed, cut)
    frames = [(j, float(times[j]), bool(cut[j]), per_frame.get(j, {})) for j in range(n) if observed[j]]
    tracks = run_tracker(frames, tcfg)
    if pcfg is not None:  # margin_px is defined for 720-row frames; the quads are in source pixels
        pcfg = scale_post_config(pcfg, float(info.height))
        log.info("frame height %d -> margin_px %.2f px", info.height, pcfg.margin_px)
    traces = postprocess(tracks, clock, pcfg) if pcfg is not None else postprocess(
        tracks, clock, PostConfig(suppress=False, fill=False, smooth=False, head_extend=0, tail_extend=0, margin_h=0, margin_w=0, margin_px=0, margin_motion=0)
    )
    log.info("observed frames %d/%d, %d traces, %d with cuts", int(observed.sum()), n, len(traces), int(cut.sum()))
    return traces, clock


def _x264_opts(enc: EncodeConfig) -> dict[str, str]:
    o = {"crf": str(enc.crf), "preset": enc.preset}
    if enc.codec == "libx264":
        o["x264-params"] = f"threads={enc.threads}"
    return o


def render_video(
    video: Path,
    out: Path,
    traces: Sequence[Trace],
    clock: Clock,
    rc: RenderConfig,
    enc: EncodeConfig,
    start: float = 0.0,
    end: float | None = None,
) -> dict[str, Any]:
    """Stream decode -> draw -> encode, then mux the source audio. Frame times are preserved (relative to ``start``)."""
    info = probe(video)
    per = traces_to_frames(traces, clock.n)
    tmp = Path(tempfile.mkdtemp(prefix="qts_apply_", dir=str(out.parent)))
    vid_only = tmp / "video_only.mp4"
    out.parent.mkdir(parents=True, exist_ok=True)
    rr = ReplaceRenderer(rc.replace) if rc.kind == "replace" else None
    src = av.open(str(video))
    s_in = src.streams.video[0]
    oc = av.open(str(vid_only), "w")
    s_out = oc.add_stream(enc.codec, rate=Fraction(info.avg_fps).limit_denominator(100000) if info.avg_fps else 30)
    s_out.width, s_out.height = info.width, info.height
    s_out.pix_fmt = enc.pix_fmt
    s_out.codec_context.time_base = s_in.time_base
    s_out.options = _x264_opts(enc)
    cs = s_in.codec_context
    for attr in ("colorspace", "color_range", "color_trc", "color_primaries"):
        try:
            setattr(s_out.codec_context, attr, getattr(cs, attr))
        except Exception:  # noqa: BLE001 - metadata only
            pass
    times = clock.t
    t0 = time.perf_counter()
    t_dec = t_draw = t_enc = 0.0
    n_in, n_items = 0, 0
    pos = 0
    try:
        for d in iter_frames(video, start, end, 1):
            t_dec += d.decode_ms / 1e3
            j = int(np.searchsorted(times, d.pts - 1e-4))
            j = min(max(j, 0), clock.n - 1)
            if abs(times[j] - d.pts) > 5e-3 and j + 1 < clock.n and abs(times[j + 1] - d.pts) < abs(times[j] - d.pts):
                j += 1
            ta = time.perf_counter()
            img = d.rgb  # fresh array per frame, safe to edit in place
            items = per[j]
            if items:
                if rc.kind == "mask":
                    mask_frame(img, [q for _tc, q, _s, _k in items], rc.mask)
                else:
                    assert rr is not None
                    for tc, q, _s, _k in drop_nested(items, rc.mapping):
                        text = rc.mapping.get(tc.query)
                        if text:  # the safety margin is for masking: replacing erases the margin-free quad grown by erase_pad (a margin reaches into the neighbours, inpaint then bleeds their colour in)
                            qt = tc.quads[j - tc.start]
                            rr.draw(img, qt, text, tc.id, qt)
                if rc.debug:
                    draw_debug(img, [(tc.id, q, k) for tc, q, _s, k in items])
                n_items += len(items)
            tb = time.perf_counter()
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = int(round((d.pts - start) / float(s_in.time_base)))
            vf.time_base = s_in.time_base
            for pkt in s_out.encode(vf):
                oc.mux(pkt)
            tc_ = time.perf_counter()
            t_draw += tb - ta
            t_enc += tc_ - tb
            n_in += 1
            pos = j
            if n_in % 100 == 0:
                log.info("rendered %d frames (%.1f fps)", n_in, n_in / (time.perf_counter() - t0))
        for pkt in s_out.encode(None):
            oc.mux(pkt)
    finally:
        oc.close()
        src.close()
    wall = time.perf_counter() - t0
    _ = pos
    log.info("video-only done: %d frames, %d drawn items, %.1f s (%.1f fps); decode %.1f s, draw %.1f s, encode %.1f s", n_in, n_items, wall, n_in / wall, t_dec, t_draw, t_enc)
    mux_audio(vid_only, video, out, start, end, enc.audio, info.has_audio)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    return {"frames": n_in, "drawn_items": n_items, "wall_s": round(wall, 2), "fps": round(n_in / wall, 2), "decode_s": round(t_dec, 2), "draw_s": round(t_draw, 2), "encode_s": round(t_enc, 2)}


def mux_audio(vid_only: Path, src: Path, out: Path, start: float, end: float | None, audio: str, has_audio: bool) -> None:
    """Add the source audio to the encoded video. A sub-range is cut with output-side ``-ss`` (sample-accurate on the
    demuxed packets, timestamps start at 0): input-side ``-ss`` with stream copy leaves ~1 s of pre-roll packets with
    negative timestamps hidden behind an edit list, which some players ignore."""
    if not (has_audio and audio != "none"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(vid_only), "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
        return
    acodec = ["-c:a", "copy"] if audio == "copy" else ["-c:a", "aac", "-b:a", "192k"]
    aud = vid_only.with_name("audio.mka")
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src)]
    if start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    if end is not None:
        cmd += ["-t", f"{end - start:.6f}"]
    cmd += ["-map", "0:a:0", "-vn", *acodec, str(aud)]
    log.info("audio: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(vid_only), "-i", str(aud), "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", "-movflags", "+faststart", str(out)]
    log.info("mux: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_mapping(items: Sequence[str]) -> dict[str, str]:
    m: dict[str, str] = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--replace expects QUERY=TEXT, got {it!r}")
        k, v = it.rsplit("=", 1) if it.count("=") == 1 else it.split("=", 1)
        m[k] = v
    return m


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("mask", "replace", "export"):
        s = sub.add_parser(name, help="write the final per-frame polygons (and an eval-set prediction file) without rendering" if name == "export" else None)
        s.add_argument("--video", required=True)
        s.add_argument("--pred", required=True, help="detection JSONL (qts.video output or any detector in qts.io format)")
        s.add_argument("--out", required=name != "export", help="output video" if name != "export" else argparse.SUPPRESS)
        s.add_argument("--index", default=None, help="eval-set root / index.jsonl that gives the time of each image (for JSONLs without pts)")
        s.add_argument("--start", type=float, default=0.0)
        s.add_argument("--end", type=float, default=None)
        s.add_argument("--query", action="append", help="only these queries (default: all in the file; replace: the mapping keys)")
        s.add_argument("--no-track", action="store_true", help="render the raw detections: no association (every box is its own track), no post-processing")
        s.add_argument("--no-post", action="store_true", help="track but skip interpolation / smoothing / extension / margin")
        s.add_argument("--set", action="append", default=[], metavar="GROUP.FIELD=VALUE", help="tracker.* / post.* overrides")
        s.add_argument("--save-traces", default=None, help="write the post-processed per-frame quads here (JSONL)")
        if name == "export":
            s.add_argument("--eval-root", default=None, help="eval-set root: also write the polygons as a prediction JSONL of its images (--eval-pred)")
            s.add_argument("--eval-scale", type=float, default=1.0, help="multiply the quads by this when writing --eval-pred (1080p source vs a 720p eval set: 0.6667)")
            s.add_argument("--eval-clip", default=None, help="only the images of this eval-set clip")
            s.add_argument("--eval-pred", default=None, help="prediction JSONL for `python -m qts.eval score --eval EVAL_ROOT` (final polygons, margin included)")
            continue
        s.add_argument("--crf", type=int, default=EncodeConfig.crf)
        s.add_argument("--preset", default=EncodeConfig.preset)
        s.add_argument("--codec", default=EncodeConfig.codec)
        s.add_argument("--audio", choices=["copy", "aac", "none"], default="copy")
        s.add_argument("--enc-threads", type=int, default=EncodeConfig.threads)
        s.add_argument("--debug", action="store_true", help="draw the quads and track ids on top")
        if name == "mask":
            s.add_argument("--style", choices=["mosaic", "blur", "fill"], default="mosaic")
            s.add_argument("--block", type=float, default=MaskStyle.block, help="mosaic cell / text height")
            s.add_argument("--blur-sigma", type=float, default=MaskStyle.blur_sigma)
            s.add_argument("--fill-color", default="0,0,0", help="R,G,B or 'mean'")
            s.add_argument("--feather", type=float, default=MaskStyle.feather)
        else:
            s.add_argument("--replace", action="append", required=True, metavar="QUERY=TEXT")
            s.add_argument("--erase", choices=["inpaint", "blur", "bar", "none"], default=ReplaceStyle.erase)
            s.add_argument("--font", default=None)
            s.add_argument("--color", default=None, help="R,G,B (default: estimated from the original text)")
            s.add_argument("--outline", default="auto", help="auto | none | R,G,B")
            s.add_argument("--outline-w", type=float, default=ReplaceStyle.outline_w)
            s.add_argument("--fit", choices=["contain", "stretch"], default=ReplaceStyle.fit)
            s.add_argument("--fill-h", type=float, default=ReplaceStyle.fill_h)
            s.add_argument("--align", choices=["left", "center", "right"], default=ReplaceStyle.align)
            s.add_argument("--opacity", type=float, default=ReplaceStyle.opacity)
    return ap


def _rgb(s: str) -> tuple[int, int, int]:
    v = [int(x) for x in s.split(",")]
    return v[0], v[1], v[2]


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    tcfg, pcfg = configs_from_args([*REPLACE_DEFAULTS, *a.set] if a.cmd == "replace" else a.set)
    if a.cmd == "export":
        return export_main(a, tcfg, pcfg)
    rc = RenderConfig(kind=a.cmd, debug=a.debug)
    queries: list[str] | None = list(a.query) if a.query else None
    if a.cmd == "mask":
        rc.mask = MaskStyle(mode=a.style, block=a.block, blur_sigma=a.blur_sigma, color=None if a.fill_color == "mean" else _rgb(a.fill_color), feather=a.feather)
    else:
        rc.mapping = parse_mapping(a.replace)
        queries = queries or list(rc.mapping)
        rc.replace = ReplaceStyle(
            erase=a.erase, font=a.font, color=_rgb(a.color) if a.color else None,
            outline="auto" if a.outline == "auto" else (None if a.outline == "none" else _rgb(a.outline)),
            outline_w=a.outline_w, fit=a.fit, fill_h=a.fill_h, align=a.align, opacity=a.opacity,
        )
    enc = EncodeConfig(codec=a.codec, crf=a.crf, preset=a.preset, threads=a.enc_threads, audio=a.audio)
    if a.no_track:  # every detection its own one-frame track, nothing else
        tcfg = dataclasses.replace(tcfg, max_gap=-1)
    t0 = time.perf_counter()
    traces, clock = build_traces(Path(a.pred), Path(a.video), a.start, a.end, Path(a.index) if a.index else None, queries, tcfg, None if (a.no_post or a.no_track) else pcfg)
    t_track = time.perf_counter() - t0
    if a.save_traces:
        save_traces(Path(a.save_traces), traces, clock)
    stats = render_video(Path(a.video), Path(a.out), traces, clock, rc, enc, a.start, a.end)
    stats["track_s"] = round(t_track, 2)
    log.info("wrote %s: %s", a.out, stats)
    return 0


def first_frame_queries(pred: Path) -> list[str]:
    """Queries of a detection JSONL, read from the lines of its first frame (qts.video writes every query for every frame)."""
    import json

    qs: list[str] = []
    img = None
    with pred.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            if img is None:
                img = d["image"]
            elif d["image"] != img:
                break
            qs.append(d["query"])
    return qs


def write_eval_pred(
    path: Path, index_root: Path, traces: Sequence[Trace], clock: Clock, queries: Sequence[str], margin: bool = True, scale: float = 1.0, clip: str | None = None
) -> dict[str, int]:
    """The final per-frame polygons (what ``mask`` fills) as a prediction JSONL of an eval set: one line per (image, query),
    the image matched to the video frame by its decoded time ``t`` (else ``frame``). Scores: the track score of that frame.
    ``scale`` multiplies the quads (eval-set coordinates vs source pixels, e.g. 1/1.5 for a 1080p source and a 720p eval set);
    ``clip`` keeps only the images of that eval-set clip (the video range is one clip)."""
    import json

    items = [it for it in read_index(index_root) if clip is None or it.clip == clip]
    per = traces_to_frames(traces, clock.n, margin)
    tol = 0.5 * clock.dt()
    n_lines = n_unmatched = 0
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            if it.t >= 0:
                j = int(np.argmin(np.abs(clock.t - it.t)))
                if abs(clock.t[j] - it.t) > tol:
                    j = -1
            else:
                j = it.frame if 0 <= it.frame < clock.n else -1
            if j < 0:
                n_unmatched += 1
            for q in queries:
                dets = [] if j < 0 else [Detection(quad=np.asarray(qd, np.float32) * scale, score=sc, track_id=tc.id) for tc, qd, sc, _k in per[j] if tc.query == q]
                f.write(json.dumps({"image": it.image, "query": q, "dets": [detection_to_dict(d) for d in dets]}, ensure_ascii=False) + "\n")
                n_lines += 1
    log.info("eval prediction %s: %d items, %d lines, %d items without a video frame", path, len(items), n_lines, n_unmatched)
    return {"items": len(items), "lines": n_lines, "unmatched": n_unmatched}


def export_main(a: argparse.Namespace, tcfg: TrackerConfig, pcfg: PostConfig) -> int:
    """Tracking + post-processing exactly as ``mask`` / ``replace`` run them, then write the polygons instead of rendering."""
    queries: list[str] | None = list(a.query) if a.query else None
    if a.no_track:
        tcfg = dataclasses.replace(tcfg, max_gap=-1)
    traces, clock = build_traces(Path(a.pred), Path(a.video), a.start, a.end, Path(a.index) if a.index else None, queries, tcfg, None if (a.no_post or a.no_track) else pcfg)
    if a.save_traces:
        save_traces(Path(a.save_traces), traces, clock)
    if a.eval_pred:
        if not a.eval_root:
            raise SystemExit("--eval-pred needs --eval-root")
        qs = queries or first_frame_queries(Path(a.pred))
        write_eval_pred(Path(a.eval_pred), Path(a.eval_root), traces, clock, qs, scale=a.eval_scale, clip=a.eval_clip)
    return 0


def save_traces(path: Path, traces: Sequence[Trace], clock: Clock) -> None:
    import json

    per = traces_to_frames(traces, clock.n)
    with path.open("w", encoding="utf-8") as f:
        for j, items in enumerate(per):
            f.write(json.dumps({"frame": j, "pts": round(float(clock.t[j]), 6), "items": [{"track_id": tc.id, "query": tc.query, "quad": np.round(q, 2).tolist(), "score": round(s, 4), "kind": k} for tc, q, s, k in items]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
