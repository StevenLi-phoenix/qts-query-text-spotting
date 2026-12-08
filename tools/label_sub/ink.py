"""Ink snapping: turn a rough seed quad of one text line into a tight quad around the white glyph fill.

The subtitles of the source video are white fill with a thin black outline (``alpha`` scales the whole sprite when it
fades).  The line is rectified (perspective warp of the seed quad plus a margin), the fill is found as "bright pixels
that touch the dark outline", and the tight bounding box of that mask in the rectified frame is mapped back.  The
convention of the data set is therefore: **quad = white glyph fill, the black outline (about 0.07-0.1 x height per
side) is not inside**.

``measure`` also returns the estimated sprite opacity (fill minus outline brightness over 255, independent of the
background), the line height in px and how many ink pixels were used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("label_sub.ink")


@dataclass
class Ink:
    quad: np.ndarray  # (4,2) tight quad in frame px, reading order
    alpha: float  # estimated opacity of the sprite 0..1
    height: float  # px, mean of left and right edge
    width: float
    n_ink: int  # number of ink pixels (in rectified, upscaled space / scale^2)
    ok: bool  # enough ink was found


def _edge_len(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(b) - np.asarray(a)))


def rectify(img: np.ndarray, quad: np.ndarray, pad_x: float, pad_y: float, scale: float):
    """Warp ``quad`` (+ margins in units of the line height) to an upright patch; returns (patch, M_inv, dims)."""
    q = np.asarray(quad, np.float64).reshape(4, 2)
    w = (_edge_len(q[0], q[1]) + _edge_len(q[3], q[2])) / 2
    h = (_edge_len(q[0], q[3]) + _edge_len(q[1], q[2])) / 2
    h = max(h, 2.0)
    px, py = pad_x * h, pad_y * h
    Wp, Hp = int(round((w + 2 * px) * scale)), int(round((h + 2 * py) * scale))
    # destination: quad corners at (px*scale, py*scale) ... ; margins give the room around
    dst = np.array(
        [[px * scale, py * scale], [(px + w) * scale, py * scale], [(px + w) * scale, (py + h) * scale], [px * scale, (py + h) * scale]],
        np.float32,
    )
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    patch = cv2.warpPerspective(img, M, (Wp, Hp), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (Wp, Hp), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # erode by 1 px so the replicated border pixels are not counted as ink
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8)) > 0
    return patch, np.linalg.inv(M), (Wp, Hp, px * scale, py * scale, w * scale, h * scale), inside


def ink_mask(patch: np.ndarray, scale: float, h_px: float, style: str = "outline") -> tuple[np.ndarray, float]:
    """Boolean mask of white-fill pixels in an upright patch, and the opacity estimate.

    ``style="outline"``: white fill with a black outline (fill = bright pixel with outline on both sides);
    ``style="plain"``: light glyphs without outline (fill = pixels well above the local background level).
    """
    f = patch.astype(np.float32)
    m = f.min(axis=2)
    mx = f.max(axis=2)
    if style == "plain":
        hi = float(np.percentile(m, 99.0))
        lo = float(np.percentile(m, 25.0))
        if hi - lo < 25:
            return np.zeros(m.shape, bool), 0.0
        mask = m > lo + 0.5 * (hi - lo)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
        min_area = max(4.0, (0.06 * h_px * scale) ** 2)
        keep = np.zeros(n, bool)
        for i in range(1, n):
            keep[i] = stats[i, cv2.CC_STAT_AREA] >= min_area
        return keep[lab], 1.0  # opacity is not estimated for the plain style (these sprites do not fade)
    hi = float(np.percentile(m, 96))
    lo = float(np.percentile(mx, 4))
    alpha = float(np.clip((hi - lo) / 255.0, 0, 1))
    if hi - lo < 14:
        return np.zeros(m.shape, bool), alpha
    thr = lo + 0.62 * (hi - lo)
    if hi >= 242:  # opaque sprite: the fill is (near) pure white, brighter than any scene highlight
        thr = max(thr, 236.0)
    bright = m > thr
    dark = (mx < lo + 0.28 * (hi - lo)).astype(np.uint8)
    r = max(1, int(round(scale * max(0.13 * h_px, 1.2))))
    # fill = bright pixel with outline on BOTH sides within r, horizontally or vertically (a stroke between two outline edges)
    ker_l = np.zeros((1, 2 * r + 1), np.float32)
    ker_l[0, :r] = 1
    ker_r = np.zeros((1, 2 * r + 1), np.float32)
    ker_r[0, r + 1 :] = 1
    ker_u = ker_l.T.copy()
    ker_d = ker_r.T.copy()
    dl = cv2.filter2D(dark.astype(np.float32), -1, ker_l, borderType=cv2.BORDER_REPLICATE) > 0
    dr = cv2.filter2D(dark.astype(np.float32), -1, ker_r, borderType=cv2.BORDER_REPLICATE) > 0
    du = cv2.filter2D(dark.astype(np.float32), -1, ker_u, borderType=cv2.BORDER_REPLICATE) > 0
    dd = cv2.filter2D(dark.astype(np.float32), -1, ker_d, borderType=cv2.BORDER_REPLICATE) > 0
    mask = bright & ((dl & dr) | (du & dd))
    # drop speckle
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    min_area = max(4.0, (0.05 * h_px * scale) ** 2)
    for i in range(1, n):
        keep[i] = stats[i, cv2.CC_STAT_AREA] >= min_area
    return keep[lab], alpha


def measure(img: np.ndarray, seed: np.ndarray, pad_x: float = 0.12, pad_y: float = 0.2, style: str = "outline") -> Ink:
    q = np.asarray(seed, np.float64).reshape(4, 2)
    h0 = (_edge_len(q[0], q[3]) + _edge_len(q[1], q[2])) / 2
    scale = float(np.clip(56.0 / max(h0, 1.0), 1.0, 5.0))
    patch, Minv, (Wp, Hp, ox, oy, wq, hq), inside = rectify(img, q, pad_x, pad_y, scale)
    mask, alpha = ink_mask(patch, scale, h0, style)
    mask &= inside
    # robust extents: ignore stray rows / columns that carry < 3 % of the strongest row / column
    if mask.any():
        rows, cols = mask.sum(axis=1), mask.sum(axis=0)
        rk = rows >= max(2.0, 0.008 * rows.max())
        ck = cols >= max(2.0, 0.008 * cols.max())
        mask = mask & rk[:, None] & ck[None, :]
    ys, xs = np.nonzero(mask)
    if xs.size < 20:
        return Ink(q, alpha, h0, _edge_len(q[0], q[1]), 0, False)
    x0, x1 = float(xs.min()), float(xs.max() + 1)
    y0, y1 = float(ys.min()), float(ys.max() + 1)
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32).reshape(-1, 1, 2)
    back = cv2.perspectiveTransform(corners, Minv.astype(np.float32)).reshape(4, 2).astype(np.float64)
    h = (_edge_len(back[0], back[3]) + _edge_len(back[1], back[2])) / 2
    w = (_edge_len(back[0], back[1]) + _edge_len(back[3], back[2])) / 2
    return Ink(back, alpha, h, w, int(xs.size / scale**2), True)


def _canon(img: np.ndarray, quad: np.ndarray, cw: int, ch: int) -> np.ndarray:
    q = np.asarray(quad, np.float32).reshape(4, 2)
    dst = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(img, M, (cw, ch), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE)


class AlphaTemplate:
    """Sprite-opacity estimator for white-fill / black-outline sprites.

    Built from one opaque reference frame: the fill pixels and the outline ring of the line are found in the
    canonical (rectified, fixed-size) patch.  The opacity of another frame is the contrast (mean fill - mean outline)
    of its canonical patch over the reference contrast; independent of the background level and unbiased by background
    texture (the percentile estimator of ``ink_mask`` is floored at ~0.35 on textured backgrounds).
    """

    def __init__(self, ref_img: np.ndarray, ref_quad: np.ndarray, ch: int = 64) -> None:
        q = np.asarray(ref_quad, np.float64).reshape(4, 2)
        w = (_edge_len(q[0], q[1]) + _edge_len(q[3], q[2])) / 2
        h = (_edge_len(q[0], q[3]) + _edge_len(q[1], q[2])) / 2
        self.cw, self.ch = max(8, int(round(ch * w / max(h, 1e-6)))), ch
        patch = _canon(ref_img, ref_quad, self.cw, self.ch)
        pad = cv2.copyMakeBorder(patch, 12, 12, 12, 12, cv2.BORDER_REPLICATE)
        mask, _ = ink_mask(pad, 1.0, float(self.ch))
        mask = mask[12:-12, 12:-12]
        dark = patch.astype(np.float32).max(axis=2) < 90
        k = lambda r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        ring = (cv2.dilate(mask.astype(np.uint8), k(5)) > 0) & ~(cv2.dilate(mask.astype(np.uint8), k(1)) > 0) & dark
        self.fill, self.ring = mask, ring
        self.ok = mask.sum() > 50 and ring.sum() > 50
        self.ref_patch = patch
        self.ref = self._contrast(patch) if self.ok else 1.0
        if not (self.ref >= 60):
            self.ok = False

    def _contrast(self, patch: np.ndarray, v0: float = 0.0, v1: float = 1.0) -> float:
        f = patch.astype(np.float32)
        cols = np.zeros(self.fill.shape, bool)
        cols[:, int(round(v0 * self.cw)) : max(int(round(v1 * self.cw)), int(round(v0 * self.cw)) + 1)] = True
        fl, rg = self.fill & cols, self.ring & cols
        if fl.sum() < 30 or rg.sum() < 30:
            return float("nan")
        return float(f.min(axis=2)[fl].mean() - f.max(axis=2)[rg].mean())

    def alpha(self, img: np.ndarray, quad: np.ndarray, v0: float = 0.0, v1: float = 1.0) -> float:
        """Opacity at ``quad`` (the quad of the WHOLE line); ``[v0, v1]`` = visible part (fractions of the line width)."""
        if not self.ok:
            return float("nan")
        c = self._contrast(_canon(img, quad, self.cw, self.ch), v0, v1)
        if c != c:
            return float("nan")
        ref = self._contrast(self.ref_patch, v0, v1)
        return float(np.clip(c / ref, 0.0, 1.2)) if ref == ref and ref > 40 else float("nan")
