"""Geometric augmentation with synchronised labels: random crop, any-angle rotation, scale, perspective.

One 3x3 homography maps source pixels to the output view; every quadrilateral of the label goes through
the same matrix (text is never mirrored, so reading order is preserved). Character visibility is scaled by
the fraction of the glyph box that ends up inside the view, so that ``sample_queries`` (called on the
augmented label) applies the usual visibility rules to text cut by the border.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import cv2
import numpy as np

from qts.types import CharBox, FrameLabel, TextInstance

log = logging.getLogger(__name__)


@dataclass
class AugConfig:
    crop: tuple[int, int] = (640, 640)  # (height, width) of the training view, multiples of 32
    p_warp: float = 0.3  # probability of a resampling warp; otherwise a plain (lossless) crop
    p_any_angle: float = 0.35  # among warps: rotation uniform in [-180, 180) instead of a small angle
    small_angle: float = 15.0  # degrees
    scale: tuple[float, float] = (0.7, 1.4)
    p_perspective: float = 0.3  # among warps: add a random perspective (corner jitter)
    perspective: float = 0.25  # max corner displacement as a fraction of the view size
    focus_text: float = 0.7  # probability that the view is centred near a random text instance
    # upright, perspective-free down-scale with area resampling (the resize ``qts.infer`` applies for an input
    # scale below 1): what a frame looks like at a reduced working resolution, e.g. 1280x720 -> 960x540 is
    # 0.75 (16 px text becomes 12 px). Drawn before the other choices; 0 = off.
    p_shrink: float = 0.0
    shrink: tuple[float, float] = (0.6, 0.85)
    # full-frame view: the whole generated frame is the view (``crop`` is ignored, the view has the size of the
    # frame; ``dataset.pad_to_multiple`` then pads it like ``qts.infer`` does). The only resampling is the
    # optional warp ``p_warp`` (rotation about the frame centre, ``scale``, ``perspective``); ``p_shrink`` and
    # ``focus_text`` do not apply.
    full: bool = False


def transform_quads(quads: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography to an array of points (..., 2)."""
    pts = np.asarray(quads, dtype=np.float64)
    flat = pts.reshape(-1, 2)
    hom = flat @ m[:2, :2].T + m[:2, 2]
    den = flat @ m[2, :2] + m[2, 2]
    den = np.where(np.abs(den) < 1e-9, 1e-9, den)
    return (hom / den[:, None]).reshape(pts.shape).astype(np.float32)


def _in_front(quads: np.ndarray, m: np.ndarray) -> np.ndarray:
    """True for source quadrilaterals whose four corners all project in front of the view plane.

    Under a perspective warp a quad that touches the horizon line maps to garbage coordinates; such text
    is treated as outside the view.
    """
    pts = np.asarray(quads, dtype=np.float64).reshape(-1, 4, 2)
    den = pts @ m[2, :2] + m[2, 2]
    return (den > 1e-3 * abs(m[2, 2])).all(1)


def _inside_fraction(quads: np.ndarray, height: int, width: int) -> np.ndarray:
    """Fraction of each quadrilateral's area that lies inside the [0, width] x [0, height] view."""
    n = len(quads)
    out = np.zeros(n, np.float32)
    if n == 0:
        return out
    lo, hi = quads.min(1), quads.max(1)
    inside = (lo[:, 0] >= 0) & (lo[:, 1] >= 0) & (hi[:, 0] <= width) & (hi[:, 1] <= height)
    outside = (hi[:, 0] <= 0) | (hi[:, 1] <= 0) | (lo[:, 0] >= width) | (lo[:, 1] >= height)
    out[inside] = 1.0
    rect = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float32)
    for i in np.nonzero(~inside & ~outside)[0]:
        area = abs(cv2.contourArea(quads[i]))
        if area < 1e-6:
            continue
        inter, _ = cv2.intersectConvexConvex(quads[i], rect)
        out[i] = min(max(inter / area, 0.0), 1.0)
    return out


def apply_view(
    image: np.ndarray, label: FrameLabel, m: np.ndarray, size: tuple[int, int], rng: np.random.Generator | None = None
) -> tuple[np.ndarray, FrameLabel]:
    """Warp ``image`` by homography ``m`` into a (height, width) view and move the label along."""
    height, width = size
    translation = np.allclose(m[:2, :2], np.eye(2)) and np.allclose(m[2], [0, 0, 1])
    if translation and float(m[0, 2]).is_integer() and float(m[1, 2]).is_integer():
        x0, y0 = -int(m[0, 2]), -int(m[1, 2])
        out = np.zeros((height, width, 3), np.uint8)
        sx0, sy0 = max(x0, 0), max(y0, 0)
        sx1, sy1 = min(x0 + width, image.shape[1]), min(y0 + height, image.shape[0])
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = image[sy0:sy1, sx0:sx1]
    else:
        border = [int(v) for v in rng.integers(0, 64, 3)] if rng is not None else [0, 0, 0]
        out = cv2.warpPerspective(
            image, m, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=border
        )
    instances: list[TextInstance] = []
    for inst in label.instances:
        boxes = [c for c in inst.chars if c is not None]
        quad = transform_quads(inst.quad, m)
        if boxes:
            src = np.stack([c.quad for c in boxes])
            cq = transform_quads(src, m)
            frac = _inside_fraction(cq, height, width) * _in_front(src, m)
            if not (frac > 0).any():
                continue  # the whole line left the view
            it = iter(zip(cq, frac))
            chars: list[CharBox | None] = []
            for c in inst.chars:
                if c is None:
                    chars.append(None)
                else:
                    q, f = next(it)
                    chars.append(CharBox(char=c.char, quad=q, vis=float(c.vis) * float(f)))
        else:
            if _inside_fraction(quad[None], height, width)[0] <= 0 or not _in_front(inst.quad, m)[0]:
                continue
            chars = list(inst.chars)
        instances.append(replace(inst, chars=chars, quad=quad))
    ignore = [transform_quads(q, m) for q in label.ignore if _in_front(q, m)[0]]
    ignore = [q for q in ignore if _inside_fraction(q[None], height, width)[0] > 0]
    return out, FrameLabel(instances=instances, ignore=ignore)


def _warp_matrix(
    rng: np.random.Generator, cfg: AugConfig, centre: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, float, float, float]:
    """Random rotation + scale about ``centre`` (source pixels) landing on the middle of a (height, width)
    view, plus an optional corner-jitter perspective. Returns (matrix, angle, scale, perspective flag)."""
    ch, cw = size
    angle = rng.uniform(-180, 180) if rng.random() < cfg.p_any_angle else rng.uniform(-cfg.small_angle, cfg.small_angle)
    scale = float(np.exp(rng.uniform(np.log(cfg.scale[0]), np.log(cfg.scale[1]))))
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) * np.array([scale, scale, 1])[:, None]
    rot[2, 2] = 1.0
    to_origin = np.array([[1, 0, -centre[0]], [0, 1, -centre[1]], [0, 0, 1]], np.float64)
    to_view = np.array([[1, 0, cw / 2], [0, 1, ch / 2], [0, 0, 1]], np.float64)
    m = to_view @ rot @ to_origin
    persp = 0.0
    if rng.random() < cfg.p_perspective:
        src = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
        dst = src + (rng.uniform(-cfg.perspective, cfg.perspective, (4, 2)) * np.array([cw, ch])).astype(np.float32)
        pm = cv2.getPerspectiveTransform(src, dst).astype(np.float64)
        m = pm @ m
        persp = 1.0
    return m, float(angle), scale, persp


def full_view(
    image: np.ndarray, label: FrameLabel, rng: np.random.Generator, cfg: AugConfig
) -> tuple[np.ndarray, FrameLabel, dict[str, float]]:
    """The whole frame as the view. Without a warp (the default, ``p_warp`` 0) the pixels and the quadrilaterals
    are the generator's own; the label only goes through ``apply_view``'s border rule (visibility scaled by the
    fraction inside the frame). With probability ``p_warp``: a mild rotation / scale / perspective whose output
    has the size of the frame. No random draw is made when ``p_warp`` is 0."""
    ih, iw = image.shape[:2]
    info = {"warp": 0.0, "angle": 0.0, "scale": 1.0, "perspective": 0.0}
    if cfg.p_warp <= 0 or rng.random() >= cfg.p_warp:
        view, lab = apply_view(image, label, np.eye(3), (ih, iw))
        return view, lab, info
    m, angle, scale, persp = _warp_matrix(rng, cfg, np.array([iw / 2, ih / 2]), (ih, iw))
    info.update(warp=1.0, angle=angle, scale=scale, perspective=persp)
    view, lab = apply_view(image, label, m, (ih, iw), rng)
    return view, lab, info


def random_view(
    image: np.ndarray, label: FrameLabel, rng: np.random.Generator, cfg: AugConfig
) -> tuple[np.ndarray, FrameLabel, dict[str, float]]:
    """Sample a training view. Returns the view, its label and the parameters (for logging / debugging)."""
    if cfg.full:
        return full_view(image, label, rng, cfg)
    ch, cw = cfg.crop
    ih, iw = image.shape[:2]
    info = {"warp": 0.0, "angle": 0.0, "scale": 1.0, "perspective": 0.0}
    # where to look: near a text line most of the time, anywhere otherwise
    if label.instances and rng.random() < cfg.focus_text:
        inst = label.instances[int(rng.integers(len(label.instances)))]
        centre = np.asarray(inst.quad, np.float64).mean(0)
        centre = centre + rng.uniform(-0.35, 0.35, 2) * np.array([cw, ch])
    else:
        centre = rng.uniform(0, 1, 2) * np.array([iw, ih])
    shrink = cfg.p_shrink > 0 and rng.random() < cfg.p_shrink  # (no draw when off: the sample stream is unchanged)
    if not shrink and rng.random() >= cfg.p_warp:
        # plain crop: keep the view inside the frame when the frame is large enough
        x0 = round(centre[0] - cw / 2)
        y0 = round(centre[1] - ch / 2)
        x0 = min(max(x0, 0), max(iw - cw, 0))
        y0 = min(max(y0, 0), max(ih - ch, 0))
        m = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        view, lab = apply_view(image, label, m, (ch, cw))
        return view, lab, info
    if shrink:
        scale = float(np.exp(rng.uniform(np.log(cfg.shrink[0]), np.log(cfg.shrink[1]))))
        small = cv2.resize(image, (max(round(iw * scale), 1), max(round(ih * scale), 1)), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        sx, sy = sw / iw, sh / ih
        x0 = min(max(round(centre[0] * sx - cw / 2), 0), max(sw - cw, 0))
        y0 = min(max(round(centre[1] * sy - ch / 2), 0), max(sh - ch, 0))
        shift = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
        _, lab = apply_view(image[:1, :1], label, shift @ np.diag([sx, sy, 1.0]), (ch, cw), rng)  # the label only
        view, _ = apply_view(small, FrameLabel(instances=[], ignore=[]), shift, (ch, cw))  # lossless paste
        info.update(warp=1.0, scale=scale, shrink=1.0)
        return view, lab, info
    m, angle, scale, persp = _warp_matrix(rng, cfg, centre, (ch, cw))
    info.update(warp=1.0, angle=angle, scale=scale, perspective=persp)
    view, lab = apply_view(image, label, m, (ch, cw), rng)
    return view, lab, info
