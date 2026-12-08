"""Scene graph (elements made of layers) → composited frames + per-frame labels.

Each element owns a :class:`~qts.synth.motion.Motion`; its layers (text lines, panels, icons) are
premultiplied RGBA patches placed in element coordinates. Per frame, every layer is warped with
``H_element(t) · T(layer offset)`` (averaged over exposure sub-samples for motion blur) and
composited bottom-to-top. Labels are then computed top-to-bottom with a coverage map so each
character's ``vis`` accounts for what is drawn above it.

Per-frame label fields written into ``TextInstance.style`` (used by ``sample_queries``):
``fade`` (animation opacity factor, also folded into ``vis``), ``opacity`` (fade × the style's
base alpha) and ``char_px`` (per-character effective em size in image pixels: the font size
times the smaller local scale of the transform, so tiny or edge-on text can be recognised as
illegible).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from qts.synth.motion import Motion, apply_h, blur_samples, translate
from qts.types import CharBox, FrameLabel, TextInstance

log = logging.getLogger(__name__)

Box = tuple[float, float, float, float]


@dataclass
class LineInfo:
    text: str
    boxes: list[Box | None]  # per char, patch coordinates
    kind: str
    track_id: int
    px: float  # em size in output px at scale 1
    style: dict[str, Any] = field(default_factory=dict)
    truncated: bool = False
    full_text: str | None = None
    block_id: int = -1
    line_index: int = 0
    fields: list[tuple[int, int, str]] = field(default_factory=list)


@dataclass
class Layer:
    rgba: np.ndarray  # premultiplied float32 (h, w, 4)
    x: float  # patch top-left in element coordinates
    y: float
    ink: np.ndarray | None = None
    line: LineInfo | None = None
    t_range: tuple[float, float] | None = None  # layer exists for t in [a, b)


@dataclass
class Element:
    kind: str
    layers: list[Layer]
    motion: Motion
    z: float = 0.0


@dataclass
class _Rec:
    layer: Layer
    H: np.ndarray
    fade: float
    x0: int = 0
    y0: int = 0
    alpha: np.ndarray | None = None  # coverage of this layer within its ROI
    ink: np.ndarray | None = None
    order: int = 0


def _is_int_translation(H: np.ndarray) -> bool:
    return (
        abs(H[0, 0] - 1) < 1e-9
        and abs(H[1, 1] - 1) < 1e-9
        and abs(H[0, 1]) < 1e-9
        and abs(H[1, 0]) < 1e-9
        and abs(H[2, 0]) < 1e-12
        and abs(H[2, 1]) < 1e-12
        and abs(H[0, 2] - round(H[0, 2])) < 1e-6
        and abs(H[1, 2] - round(H[1, 2])) < 1e-6
    )


def _warp(src: np.ndarray, Hroi: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if abs(Hroi[2, 0]) < 1e-12 and abs(Hroi[2, 1]) < 1e-12:
        M = (Hroi[:2] / Hroi[2, 2]).astype(np.float32)
        return cv2.warpAffine(src, M, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return cv2.warpPerspective(src, Hroi.astype(np.float32), size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


def _valid_h(H: np.ndarray, w: int, h: int) -> bool:
    c = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], np.float64)
    ws = c @ H[2]
    return bool(np.all(ws > 0.2))


def render_frame(
    elements: list[Element], bg: np.ndarray, t: float, with_labels: bool = True
) -> tuple[np.ndarray, FrameLabel]:
    """Composite all elements at time ``t`` over ``bg`` (uint8 RGB); return frame + label.

    Compositing happens in float32 inside each layer's ROI only (the frame stays uint8).
    """
    Hh, Ww = bg.shape[:2]
    frame = bg.copy()
    recs: list[_Rec] = []
    order = 0
    for e in sorted(elements, key=lambda el: el.z):
        m = e.motion
        fade = m.alpha(t)
        He = m.H(t)
        for L in e.layers:
            if L.t_range is not None and not (L.t_range[0] <= t < L.t_range[1]):
                continue
            ph, pw = L.rgba.shape[:2]
            A = translate(L.x, L.y)
            H = He @ A
            if not _valid_h(H, pw, ph):
                continue
            rec = _Rec(L, H, fade, order=order)
            order += 1
            recs.append(rec)
            if fade <= 0.002:
                continue
            corners = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float64)
            ts = blur_samples(m, t, corners, A) if L.line is not None or not m.is_static else [t]
            Hs = [H] if len(ts) == 1 else [m.H(tt) @ A for tt in ts]
            Hs = [h for h in Hs if _valid_h(h, pw, ph)] or [H]
            pts = np.concatenate([apply_h(h, corners) for h in Hs])
            if not np.all(np.isfinite(pts)):
                continue
            x0 = int(np.floor(pts[:, 0].min())) - 1
            y0 = int(np.floor(pts[:, 1].min())) - 1
            x1 = int(np.ceil(pts[:, 0].max())) + 2
            y1 = int(np.ceil(pts[:, 1].max())) + 2
            x0c, y0c, x1c, y1c = max(0, x0), max(0, y0), min(Ww, x1), min(Hh, y1)
            if x1c <= x0c or y1c <= y0c:
                continue
            rw, rh = x1c - x0c, y1c - y0c
            if len(Hs) == 1 and _is_int_translation(H):
                tx, ty = int(round(H[0, 2])), int(round(H[1, 2]))
                sx0, sy0 = x0c - tx, y0c - ty
                sx1, sy1 = min(pw, sx0 + rw), min(ph, sy0 + rh)
                sx0c, sy0c = max(0, sx0), max(0, sy0)
                if sx1 <= sx0c or sy1 <= sy0c:
                    continue
                rgba = np.zeros((rh, rw, 4), np.float32)
                rgba[sy0c - sy0 : sy1 - sy0, sx0c - sx0 : sx1 - sx0] = L.rgba[sy0c:sy1, sx0c:sx1]
                ink = None
                if L.ink is not None:
                    ink = np.zeros((rh, rw), np.float32)
                    ink[sy0c - sy0 : sy1 - sy0, sx0c - sx0 : sx1 - sx0] = L.ink[sy0c:sy1, sx0c:sx1]
            else:
                T = translate(-x0c, -y0c)
                if len(Hs) == 1:
                    rgba = _warp(L.rgba, T @ H, (rw, rh))
                else:
                    acc = np.zeros((rh, rw, 4), np.float32)
                    for h in Hs:
                        acc += _warp(L.rgba, T @ h, (rw, rh))
                    rgba = acc * (1.0 / len(Hs))
                ink = _warp(L.ink, T @ H, (rw, rh)) if L.ink is not None else None
            if fade < 0.999:
                rgba = rgba * fade
            a = rgba[..., 3]
            roi = frame[y0c:y1c, x0c:x1c].astype(np.float32)
            roi *= (1.0 - a)[..., None]
            roi += rgba[..., :3] * 255.0
            frame[y0c:y1c, x0c:x1c] = cv2.convertScaleAbs(roi)
            rec.x0, rec.y0, rec.alpha, rec.ink = x0c, y0c, a, ink
    if not with_labels:
        return frame, FrameLabel(instances=[])
    # ---- labels, top to bottom
    cover = np.zeros((Hh, Ww), np.float32)
    instances: list[tuple[int, TextInstance]] = []
    for rec in reversed(recs):
        L = rec.layer
        if L.line is not None:
            inst = _label_line(rec, cover, Ww, Hh)
            if inst is not None:
                instances.append((rec.order, inst))
        if rec.alpha is not None:
            ah, aw = rec.alpha.shape
            c = cover[rec.y0 : rec.y0 + ah, rec.x0 : rec.x0 + aw]
            c += rec.alpha * (1.0 - c)
    instances.sort(key=lambda p: p[0])
    return frame, FrameLabel(instances=[i for _, i in instances])


def _label_line(rec: _Rec, cover: np.ndarray, W: int, H_: int) -> TextInstance | None:
    info = rec.layer.line
    assert info is not None
    H = rec.H
    idx = [i for i, b in enumerate(info.boxes) if b is not None]
    if not idx:
        return None
    boxes = np.array([info.boxes[i] for i in idx], np.float64)  # (n, 4)
    n = boxes.shape[0]
    corners = np.stack(
        [boxes[:, [0, 1]], boxes[:, [2, 1]], boxes[:, [2, 3]], boxes[:, [0, 3]]], axis=1
    ).reshape(-1, 2)
    quads = apply_h(H, corners).reshape(n, 4, 2)
    # in-frame fraction from a 4x4 grid inside each glyph box
    g = (np.arange(4) + 0.5) / 4
    gx = boxes[:, 0:1] + (boxes[:, 2:3] - boxes[:, 0:1]) * g[None, :]
    gy = boxes[:, 1:2] + (boxes[:, 3:4] - boxes[:, 1:2]) * g[None, :]
    grid = np.stack(np.broadcast_arrays(gx[:, None, :], gy[:, :, None]), axis=-1).reshape(n, 16, 2)
    gp = apply_h(H, grid.reshape(-1, 2)).reshape(n, 16, 2)
    inside = ((gp[..., 0] >= 0) & (gp[..., 0] < W) & (gp[..., 1] >= 0) & (gp[..., 1] < H_)).mean(axis=1)
    if float(inside.max()) <= 0.0:
        return None
    # effective em size: font size × the smaller local scale at the glyph centre
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    off = np.array([[-0.5, 0], [0.5, 0], [0, -0.5], [0, 0.5]], np.float64)
    sp = apply_h(H, (np.stack([cx, cy], 1)[:, None, :] + off[None]).reshape(-1, 2)).reshape(n, 4, 2)
    sxs = np.linalg.norm(sp[:, 1] - sp[:, 0], axis=1)
    sys_ = np.linalg.norm(sp[:, 3] - sp[:, 2], axis=1)
    char_px = info.px * np.minimum(sxs, sys_)
    # occlusion by what is above (coverage map), weighted by this glyph's own ink
    occl = np.zeros(n, np.float32)
    if rec.ink is not None and rec.alpha is not None:
        ih, iw = rec.ink.shape
        cv_roi = cover[rec.y0 : rec.y0 + ih, rec.x0 : rec.x0 + iw]
        nothing_above = not bool(cv_roi.any())
        for j in range(0 if nothing_above else n):
            q = quads[j]
            qx0 = max(0, int(np.floor(q[:, 0].min())) - rec.x0)
            qy0 = max(0, int(np.floor(q[:, 1].min())) - rec.y0)
            qx1 = min(iw, int(np.ceil(q[:, 0].max())) - rec.x0 + 1)
            qy1 = min(ih, int(np.ceil(q[:, 1].max())) - rec.y0 + 1)
            if qx1 <= qx0 or qy1 <= qy0:
                continue
            wgt = rec.ink[qy0:qy1, qx0:qx1]
            cvr = cv_roi[qy0:qy1, qx0:qx1]
            s = float(wgt.sum())
            occl[j] = float((wgt * cvr).sum() / s) if s > 1e-3 else float(cvr.mean())
    vis = np.clip(inside * (1.0 - occl) * rec.fade, 0.0, 1.0)
    chars: list[CharBox | None] = [None] * len(info.text)
    cpx: list[float | None] = [None] * len(info.text)
    for k, i in enumerate(idx):
        chars[i] = CharBox(char=info.text[i], quad=quads[k].astype(np.float32), vis=float(round(vis[k], 4)))
        cpx[i] = float(round(char_px[k], 2))
    ub = (boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max())
    lq = apply_h(H, np.array([[ub[0], ub[1]], [ub[2], ub[1]], [ub[2], ub[3]], [ub[0], ub[3]]], np.float64))
    style = dict(info.style)
    style["fade"] = round(float(rec.fade), 4)
    style["opacity"] = round(float(rec.fade * style.get("alpha", 1.0)), 4)
    style["char_px"] = cpx
    if info.fields:
        style["fields"] = [list(f) for f in info.fields]
    return TextInstance(
        text=info.text,
        chars=chars,
        quad=lq.astype(np.float32),
        track_id=info.track_id,
        kind=info.kind,
        truncated=info.truncated,
        full_text=info.full_text,
        style=style,
        block_id=info.block_id,
        line_index=info.line_index,
    )
