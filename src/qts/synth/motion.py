"""Continuous element motion: a 3×3 homography and an opacity as functions of time (in frames).

``H(t) = T(pos(t)) · R(theta(t)) · S(scale(t)) · Flip(phi(t))`` maps element-local coordinates
(relative to the element pivot) to image pixels. Every glyph, panel and icon of an element goes
through the same transform, so per-character quads stay consistent with the pixels (perspective
flips give general quadrilaterals).

Motion families:
* UI: static, slow drift with wobble (3D nameplates following a target), constant scroll
  (danmaku), eased step scroll (killfeed / chat rows pushed up), slow zoom.
* Subtitle / flower-text animation: fling (fast eased translation, may leave the frame), continuous
  spin at any angle (including upside down), scale pop / bounce, perspective flip about the x or y
  axis, fades. Fast motion is rendered with a motion blur whose length matches the displacement
  during the shutter interval.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

Ease = Callable[[float], float]


def ease_linear(u: float) -> float:
    return u


def ease_in_out_cubic(u: float) -> float:
    return 4 * u**3 if u < 0.5 else 1 - (-2 * u + 2) ** 3 / 2


def ease_out_cubic(u: float) -> float:
    return 1 - (1 - u) ** 3


def ease_in_cubic(u: float) -> float:
    return u**3


def ease_out_back(u: float) -> float:
    c1 = 1.70158
    c3 = c1 + 1
    return 1 + c3 * (u - 1) ** 3 + c1 * (u - 1) ** 2


def ease_out_elastic(u: float) -> float:
    if u <= 0:
        return 0.0
    if u >= 1:
        return 1.0
    return 2 ** (-10 * u) * math.sin((u * 10 - 0.75) * (2 * math.pi / 3)) + 1


EASES: dict[str, Ease] = {
    "linear": ease_linear,
    "in_out_cubic": ease_in_out_cubic,
    "out_cubic": ease_out_cubic,
    "in_cubic": ease_in_cubic,
    "out_back": ease_out_back,
    "out_elastic": ease_out_elastic,
}


@dataclass
class Tween:
    """Value going from ``a`` to ``b`` between frames ``t0`` and ``t1`` with an easing curve."""

    a: float
    b: float
    t0: float
    t1: float
    ease: str = "in_out_cubic"

    def __call__(self, t: float) -> float:
        if self.t1 <= self.t0:
            return self.b if t >= self.t0 else self.a
        u = min(1.0, max(0.0, (t - self.t0) / (self.t1 - self.t0)))
        return self.a + (self.b - self.a) * EASES[self.ease](u)


@dataclass
class Motion:
    pos0: tuple[float, float]
    vel: tuple[float, float] = (0.0, 0.0)  # px / frame
    acc: tuple[float, float] = (0.0, 0.0)  # px / frame^2
    wobble: tuple[float, float, float] = (0.0, 0.0, 0.0)  # amplitude px, rad/frame, phase
    fling_x: Tween | None = None  # offsets added to the position
    fling_y: Tween | None = None
    scale0: float = 1.0
    scale_rate: float = 0.0  # d log(scale) / frame
    scale_tween: Tween | None = None  # multiplies the scale
    bounce: tuple[float, float, float, float] | None = None  # amp, decay/frame, rad/frame, t0
    theta0: float = 0.0  # radians, positive = clockwise in image coordinates (y down)
    omega: float = 0.0  # rad / frame
    theta_tween: Tween | None = None  # added to theta
    flip_axis: str | None = None  # "x" | "y"
    phi: Tween | None = None  # flip angle (radians)
    phi0: float = 0.0
    focal: float = 1500.0  # px, perspective strength of flips
    # Translation inside the element plane, applied before the flip (Star-Wars-style crawl:
    # a tilted paragraph scrolling away along its own plane).
    plane_pos0: tuple[float, float] = (0.0, 0.0)
    plane_vel: tuple[float, float] = (0.0, 0.0)
    fade: tuple[float, float, float, float] | None = None  # in_start, in_end, out_start, out_end
    shutter: float = 0.5  # exposure fraction of a frame interval (motion blur length)
    kind: str = "static"
    integer_pos: bool = False  # static UI snapped to the pixel grid
    meta: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ components
    def position(self, t: float) -> tuple[float, float]:
        x = self.pos0[0] + self.vel[0] * t + 0.5 * self.acc[0] * t * t
        y = self.pos0[1] + self.vel[1] * t + 0.5 * self.acc[1] * t * t
        if self.wobble[0]:
            amp, w, ph = self.wobble
            x += amp * math.sin(w * t + ph)
            y += 0.6 * amp * math.sin(1.37 * w * t + 2.1 * ph)
        if self.fling_x is not None:
            x += self.fling_x(t)
        if self.fling_y is not None:
            y += self.fling_y(t)
        return x, y

    def scale(self, t: float) -> float:
        s = self.scale0 * math.exp(self.scale_rate * t)
        if self.scale_tween is not None:
            s *= self.scale_tween(t)
        if self.bounce is not None:
            amp, dec, w, t0 = self.bounce
            if t >= t0:
                s *= 1.0 + amp * math.exp(-dec * (t - t0)) * math.sin(w * (t - t0))
        return max(1e-3, s)

    def theta(self, t: float) -> float:
        th = self.theta0 + self.omega * t
        if self.theta_tween is not None:
            th += self.theta_tween(t)
        return th

    def flip(self, t: float) -> float:
        return self.phi(t) if self.phi is not None else self.phi0

    def alpha(self, t: float) -> float:
        if self.fade is None:
            return 1.0
        a0, a1, b0, b1 = self.fade
        v = 1.0
        if t < a1:
            v = 0.0 if t <= a0 else (t - a0) / max(1e-6, a1 - a0)
        if t > b0:
            v = min(v, 0.0 if t >= b1 else (b1 - t) / max(1e-6, b1 - b0))
        return float(min(1.0, max(0.0, v)))

    # ------------------------------------------------------------------ matrices
    def H(self, t: float) -> np.ndarray:
        x, y = self.position(t)
        if self.integer_pos:
            x, y = round(x), round(y)
        s = self.scale(t)
        th = self.theta(t)
        c, sn = math.cos(th), math.sin(th)
        M = np.array([[s * c, -s * sn, x], [s * sn, s * c, y], [0.0, 0.0, 1.0]], np.float64)
        phi = self.flip(t)
        if self.flip_axis and abs(phi) > 1e-4:
            cp, sp = math.cos(phi), math.sin(phi)
            f = self.focal
            if self.flip_axis == "y":
                F = np.array([[cp, 0.0, 0.0], [0.0, 1.0, 0.0], [-sp / f, 0.0, 1.0]])
            else:
                F = np.array([[1.0, 0.0, 0.0], [0.0, cp, 0.0], [0.0, -sp / f, 1.0]])
            M = M @ F
        if self.plane_vel != (0.0, 0.0) or self.plane_pos0 != (0.0, 0.0):
            M = M @ translate(self.plane_pos0[0] + self.plane_vel[0] * t, self.plane_pos0[1] + self.plane_vel[1] * t)
        return M

    @property
    def is_static(self) -> bool:
        return self.kind == "static"


def local_scale(H: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Image-space length of a unit step along local x and local y at local point (x, y)."""
    p = apply_h(H, np.array([[x - 0.5, y], [x + 0.5, y], [x, y - 0.5], [x, y + 0.5]], np.float64))
    return float(np.linalg.norm(p[1] - p[0])), float(np.linalg.norm(p[3] - p[2]))


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Map (N, 2) points through a 3×3 homography."""
    p = np.asarray(pts, np.float64)
    q = p @ H[:, :2].T + H[:, 2]
    w = q[:, 2:3]
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    return (q[:, :2] / w).astype(np.float32)


def translate(dx: float, dy: float) -> np.ndarray:
    return np.array([[1.0, 0.0, dx], [0.0, 1.0, dy], [0.0, 0.0, 1.0]])


def blur_samples(m: Motion, t: float, corners: np.ndarray, A: np.ndarray, max_n: int = 6) -> list[float]:
    """Exposure sample times around ``t`` so that consecutive samples move < ~1.5 px."""
    if m.is_static or m.shutter <= 0:
        return [t]
    h = m.shutter / 2.0
    p0 = apply_h(m.H(t - h) @ A, corners)
    p1 = apply_h(m.H(t + h) @ A, corners)
    pm = apply_h(m.H(t) @ A, corners)
    d = float(max(np.abs(p1 - pm).max(), np.abs(pm - p0).max())) * 2.0
    n = int(min(max_n, max(1, math.ceil(d / 2.0))))
    if n <= 1:
        return [t]
    return [t - h + (2 * h) * (i + 0.5) / n for i in range(n)]
