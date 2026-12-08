"""Video-author captions: big titles, very long subtitle lines and rotated lines.

These are the texts a video author lays over the picture (subtitles, titles, 3D-tracked labels,
intro captions), as opposed to the small game UI of ``layouts``. One element = one text line
(optionally on a black bar) that is rendered upright at its final pixel size, then placed and
rotated by the element motion, so the label contract of ``render`` (ink box + stroke, no
shadow / glow) carries over to every size and angle.

Categories (``SynthConfig.caption_probs``; each is drawn independently per clip):

* ``xl``    upright, ink height 90-160 px, short text (``EVE``, ``a lot of power``)
* ``l``     upright, ink height 64-90 px
* ``long``  33-64 characters (zh / en / ja / ru, spaces and punctuation), 600-1250 px wide
* ``wide``  <= 32 characters, 650-1200 px wide
* ``rot90`` the whole line rotated clockwise / counter-clockwise by ~90 deg, height 20-120 px
* ``rot``   every other angle beyond 15 deg (tilted, upside down), height 20-120 px

Heights are the label's line height (union of the glyph ink boxes incl. stroke), measured on a
small probe render and then enforced with a full-size render, so the size distribution holds
whatever the font.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from qts.synth.layouts import Ctx, _hsv, _maybe_fade, text_layer
from qts.synth.motion import Motion
from qts.synth.render import RGB, LinePatch, TextStyle, panel_patch
from qts.synth.scene import Element, Layer, LineInfo

log = logging.getLogger(__name__)

CATEGORIES = ("xl", "l", "long", "wide", "rot90", "rot")
_PROBE_PX = 40.0
_MODES = ("heavy_outline", "solid", "translucent", "gray_black", "shadow", "thin_outline", "gradient", "glow")
_MODE_P = (0.26, 0.17, 0.12, 0.12, 0.12, 0.09, 0.06, 0.06)


# --------------------------------------------------------------------------------------------
# Style: random fractions drawn once, built at any pixel size (probe and final render agree)
# --------------------------------------------------------------------------------------------
@dataclass
class _StyleSpec:
    mode: str
    fill: RGB
    stroke_k: float = 0.0  # stroke radius / px
    stroke_rgb: RGB = (0, 0, 0)
    shadow: tuple[float, float, RGB, float] | None = None  # offset k, blur k, rgb, alpha
    glow: tuple[float, RGB, float] | None = None  # radius k, rgb, alpha
    alpha: float = 1.0
    gradient: tuple[RGB, RGB] | None = None
    blur: float = 0.0
    shear: float = 0.0
    tracking_k: float = 0.0
    bar: tuple[float, float, float, float, int] | None = None  # pad x k, pad y k, alpha, radius k, dark

    def build(self, px: float) -> TextStyle:
        st = TextStyle(px=px, fill=[self.fill], alpha=self.alpha, tracking=self.tracking_k * px)
        st.stroke = self.stroke_k * px
        st.stroke_rgb = self.stroke_rgb
        if self.shadow is not None:
            d, b, rgb, a = self.shadow
            st.shadow = (d * px, d * px, b * px, rgb, a)
        if self.glow is not None:
            r, rgb, a = self.glow
            st.glow = (max(1.0, r * px), rgb, a)
        st.gradient = self.gradient
        st.blur = self.blur
        st.shear = self.shear
        st.supersample = 1.0 if px >= 40 else 1.5
        return st


def _fill_color(ctx: Ctx) -> RGB:
    r = ctx.rng.random()
    if r < 0.42:
        v = int(ctx.u(240, 255))
        return (v, v, v)
    if r < 0.62:
        return _hsv(ctx.u(0.11, 0.17), ctx.u(0.6, 0.95), 1.0)  # subtitle yellow
    if r < 0.78:
        return _hsv(ctx.u(0, 1), ctx.u(0.5, 1.0), ctx.u(0.85, 1.0))
    if r < 0.9:
        v = int(ctx.u(185, 232))
        return (v, v, v)
    return (int(ctx.u(0, 30)),) * 3  # black text (needs a light stroke)


def _lum(rgb: RGB) -> float:
    return (0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]) / 255.0


def _make_spec(ctx: Ctx, px_hint: float) -> _StyleSpec:
    mode = str(ctx.rng.choice(_MODES, p=_MODE_P))
    fill = _fill_color(ctx)
    bg_lum = float(ctx.bg_small.mean())
    if mode in ("solid", "translucent", "shadow", "glow") and abs(_lum(fill) - bg_lum) < 0.3 and not ctx.chance(ctx.cfg.p_low_contrast):
        fill = (245, 245, 245) if bg_lum < 0.5 else (25, 25, 25)  # keep captions readable on this background
    dark_fill = sum(fill) < 150
    sp = _StyleSpec(mode=mode, fill=fill)
    if mode == "heavy_outline":
        sp.stroke_k = ctx.u(0.06, 0.15)
        sp.stroke_rgb = (255, 255, 255) if dark_fill else ((0, 0, 0) if ctx.chance(0.85) else _hsv(ctx.u(0, 1), 0.7, 0.25))
        if ctx.chance(0.3):
            sp.shadow = (ctx.u(0.03, 0.07), ctx.u(0.0, 0.04), (0, 0, 0), ctx.u(0.5, 0.9))
    elif mode == "solid":
        if dark_fill:
            sp.fill = (255, 255, 255)
    elif mode == "translucent":
        sp.alpha = ctx.u(0.45, 0.85)
        if ctx.chance(0.4):
            sp.stroke_k = ctx.u(0.02, 0.06)
            sp.stroke_rgb = (0, 0, 0)
    elif mode == "gray_black":
        g = int(ctx.u(130, 205))
        sp.fill = (g, g, g)
        sp.bar = (ctx.u(0.3, 0.9), ctx.u(0.15, 0.4), ctx.u(0.88, 1.0), ctx.u(0.0, 0.2) if ctx.chance(0.4) else 0.0, 0)
    elif mode == "shadow":
        if dark_fill:
            sp.fill = (255, 255, 255)
        sp.shadow = (ctx.u(0.03, 0.08), ctx.u(0.0, 0.05), (0, 0, 0), ctx.u(0.6, 0.95))
    elif mode == "thin_outline":
        sp.stroke_k = ctx.u(0.02, 0.05)
        sp.stroke_rgb = (255, 255, 255) if dark_fill else (0, 0, 0)
    elif mode == "gradient":
        sp.gradient = (_hsv(ctx.u(0, 1), ctx.u(0.0, 0.6), 1.0), _hsv(ctx.u(0, 1), ctx.u(0.4, 1.0), ctx.u(0.6, 1.0)))
        sp.stroke_k = ctx.u(0.04, 0.1)
        sp.stroke_rgb = (0, 0, 0)
    elif mode == "glow":
        sp.glow = (ctx.u(0.08, 0.2), _hsv(ctx.u(0, 1), 0.8, 1.0), ctx.u(0.4, 0.9))
        sp.stroke_k = ctx.u(0.0, 0.05)
    if ctx.chance(ctx.cfg.p_text_blur) and not ctx.cfg.clean:
        sp.blur = ctx.u(0.3, 1.0) if px_hint >= 40 else ctx.u(0.25, 0.6)
    if ctx.chance(0.07):
        sp.shear = ctx.u(-0.2, 0.25)
    if ctx.chance(0.08):
        sp.tracking_k = ctx.u(0.03, 0.2)
    return sp


# --------------------------------------------------------------------------------------------
# Text and font
# --------------------------------------------------------------------------------------------
def _pick_text(ctx: Ctx, cat: str) -> tuple[str, str]:
    """(text, lang) for a category. Long lines come from sentence-length corpus lines."""
    rng = ctx.rng
    if cat in ("long", "wide"):
        lang = str(rng.choice(["en", "zh", "ja", "ru"], p=[0.45, 0.4, 0.07, 0.08]))
        if cat == "long":
            return ctx.src.long_sentence(rng, lang, 33, 64), lang
        for _ in range(6):
            t = ctx.src.sentence(rng, lang, 32)
            if len(t) >= (14 if lang in ("en", "ru") else 10):
                return t, lang
        return t, lang
    lang = str(rng.choice(["zh", "en", "ja", "ru"], p=[0.45, 0.38, 0.09, 0.08]))
    if cat in ("xl", "l"):
        n = int(rng.integers(2, 15)) if lang in ("en", "ru") else int(rng.integers(2, 8))
    else:
        n = int(rng.integers(3, 30)) if lang in ("en", "ru") else int(rng.integers(2, 16))
    if ctx.chance(0.55):
        return ctx.src.title(rng, max(n, 3)) if lang != "ru" else ctx.src.sentence(rng, lang, n), lang
    return ctx.src.sentence(rng, lang, n), lang


def _pick_font(ctx: Ctx, lang: str, cat: str):
    th = ctx.theme
    assert th is not None
    cjk = lang in ("zh", "ja")
    if cat in ("xl", "l") and ctx.chance(0.35):
        f = ctx.pick(th.fancy_fonts)
    elif cat in ("xl", "l") and ctx.chance(0.5):
        f = ctx.bank.pick(ctx.rng, need_cjk=cjk, cats=("sans", "rounded", "display_heavy", "condensed_sans"), exclude_pixel=True, zh=True)
    else:
        f = ctx.bank.pick(ctx.rng, need_cjk=cjk, cats=("sans", "rounded", "condensed_sans"), exclude_pixel=True, zh=True)
    return f


# --------------------------------------------------------------------------------------------
# Rendering with a pixel-size target
# --------------------------------------------------------------------------------------------
def _ink_wh(patch: LinePatch) -> tuple[float, float] | None:
    ib = patch.ink_box()
    return None if ib is None else (ib[2] - ib[0], ib[3] - ib[1])


def _render(ctx: Ctx, text: str, font, spec: _StyleSpec, px: float) -> tuple[LinePatch, LineInfo] | None:
    th = ctx.theme
    assert th is not None
    return ctx.line([(text, "sentence", spec.fill)], font, spec.build(px), "caption")


def _bbox_scale(w: float, h: float, theta: float, W: int, H: int, margin: float = 24.0) -> float:
    """Largest factor (<= 1) that makes the rotated w×h box fit in the frame."""
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    bw, bh = w * c + h * s, w * s + h * c
    return float(min(1.0, (W - margin) / max(bw, 1.0), (H - margin) / max(bh, 1.0)))


def _fit(
    ctx: Ctx,
    text: str,
    font,
    spec: _StyleSpec,
    *,
    h_target: float | None,
    w_target: float | None,
    theta: float,
    px_range: tuple[float, float],
) -> tuple[LinePatch, LineInfo, float, float] | None:
    """Render ``text`` so its line height (or width) matches the target; returns patch, info and the ink w, h."""
    probe = _render(ctx, text, font, spec, _PROBE_PX)
    if probe is None:
        return None
    wh = _ink_wh(probe[0])
    if wh is None or wh[1] < 1:
        return None
    rw, rh = wh[0] / _PROBE_PX, wh[1] / _PROBE_PX
    px = (h_target / rh) if h_target is not None else (w_target / max(rw, 1e-3)) if w_target is not None else 40.0
    px = float(np.clip(px, *px_range))
    f = _bbox_scale(rw * px, rh * px, theta, ctx.W, ctx.H)
    px = max(px_range[0] * 0.5, px * f)
    res = None
    for it in range(3):
        res = _render(ctx, text, font, spec, px)
        if res is None:
            return None
        wh2 = _ink_wh(res[0])
        if wh2 is None:
            return None
        w, h = wh2
        want = 1.0
        if h_target is not None and f >= 1.0:
            want = h_target / h
        elif w_target is not None and h_target is None:
            want = w_target / max(w, 1.0)
        fit = _bbox_scale(w, h, theta, ctx.W, ctx.H)
        want = min(want, fit)
        if abs(want - 1.0) < 0.06:
            break
        px = float(np.clip(px * want, px_range[0] * 0.5, px_range[1] * 1.2))
    assert res is not None
    wh3 = _ink_wh(res[0])
    assert wh3 is not None
    return res[0], res[1], wh3[0], wh3[1]


# --------------------------------------------------------------------------------------------
# The builder
# --------------------------------------------------------------------------------------------
def _theta_for(ctx: Ctx, cat: str) -> float:
    rng = ctx.rng
    if cat == "rot90":
        a = float(np.clip(rng.normal(0, 3.5), -12, 12))
        return math.radians((90.0 if ctx.chance(0.55) else -90.0) + a)
    if cat == "rot":
        r = rng.random()
        if r < 0.6:
            a = ctx.u(18, 55) * (1 if ctx.chance(0.5) else -1)
        elif r < 0.75:
            a = ctx.u(16, 26) * (1 if ctx.chance(0.5) else -1)
        elif r < 0.88:
            a = ctx.u(125, 175) * (1 if ctx.chance(0.5) else -1)
        else:
            a = 180.0 + ctx.u(-20, 20)
        return math.radians(a)
    if cat in ("long", "xl", "l", "wide") and ctx.chance(0.12):
        return math.radians(ctx.u(-9, 9))  # slightly tilted tracked caption
    return 0.0


def _place(ctx: Ctx, bw: float, bh: float, upright: bool) -> tuple[float, float]:
    """Centre for a bw×bh bounding box: mostly inside the frame, rarely partly outside, low overlap."""
    W, H = ctx.W, ctx.H
    hx, hy = bw / 2, bh / 2
    best: tuple[float, float] | None = None
    for _ in range(16):
        if ctx.chance(0.08):  # partly out of the frame
            f = ctx.u(0.4, 0.85)
            side = 1 if ctx.chance(0.5) else -1
            if ctx.chance(0.5):
                cx = W / 2 + side * (W / 2 - hx * (2 * f - 1))
                cy = ctx.u(min(hy + 4, H / 2), max(H - hy - 4, H / 2))
            else:
                cy = H / 2 + side * (H / 2 - hy * (2 * f - 1))
                cx = ctx.u(min(hx + 4, W / 2), max(W - hx - 4, W / 2))
        else:
            cx = ctx.u(min(hx + 6, W / 2), max(W - hx - 6, W / 2))
            if upright and ctx.chance(0.45):
                cy = H - ctx.u(30, 130) - hy
            else:
                cy = ctx.u(min(hy + 6, H / 2), max(H - hy - 6, H / 2))
            cy = float(np.clip(cy, min(hy + 4, H / 2), max(H - hy - 4, H / 2)))
        r = (cx - hx, cy - hy, cx + hx, cy + hy)
        ok = True
        for o in ctx.occupied:
            iw = min(r[2], o[2]) - max(r[0], o[0])
            ih = min(r[3], o[3]) - max(r[1], o[1])
            if iw > 0 and ih > 0 and iw * ih / max(min((r[2] - r[0]) * (r[3] - r[1]), (o[2] - o[0]) * (o[3] - o[1])), 1.0) > 0.25:
                ok = False
                break
        best = (cx, cy)
        if ok:
            break
        ctx.count("caption_overlap_try")
    assert best is not None
    ctx.occupied.append((best[0] - hx, best[1] - hy, best[0] + hx, best[1] + hy))
    return best


def caption(ctx: Ctx, cat: str | None = None) -> list[Element]:
    """One caption element of category ``cat`` (a random category when None)."""
    th = ctx.theme
    assert th is not None
    if cat is None:
        cat = ctx.pick(list(CATEGORIES))
    for _attempt in range(3):
        el = _caption_once(ctx, cat)
        if el:
            return el
    ctx.count("caption_fail")
    return []


def _caption_once(ctx: Ctx, cat: str) -> list[Element]:
    text, lang = _pick_text(ctx, cat)
    if not text.strip():
        return []
    font = _pick_font(ctx, lang, cat)
    font = ctx._covering(font, text)
    theta = _theta_for(ctx, cat)
    h_t: float | None
    w_t: float | None = None
    px_range = (12.0, 260.0)
    if cat == "xl":
        h_t = ctx.logu(92, 158)
    elif cat == "l":
        h_t = ctx.u(66, 88)
    elif cat in ("rot90", "rot"):
        h_t = ctx.logu(20, 120)
    elif cat == "long":
        h_t, w_t = None, ctx.u(560, 1240) if ctx.chance(0.85) else ctx.u(380, 560)
        px_range = (11.0, 70.0)
    else:  # wide
        h_t, w_t = None, ctx.u(660, 1200)
        px_range = (24.0, 78.0)
    spec = _make_spec(ctx, 60.0 if (h_t or 0) >= 40 or cat == "wide" else 30.0)
    if cat == "long" and spec.mode == "heavy_outline":
        spec.stroke_k = min(spec.stroke_k, 0.09)  # long lines are small: keep the stroke readable
    if cat == "xl" and len(text) > 14:
        text = text[:14].strip()
    res = _fit(ctx, text, font, spec, h_target=h_t, w_target=w_t, theta=theta, px_range=px_range)
    if res is None:
        return []
    patch, info, w, h = res
    info.style["cap"] = cat
    info.style["mode"] = spec.mode
    ib = patch.ink_box()
    assert ib is not None
    base_y = patch.baseline - (ib[1] + ib[3]) / 2  # ink box centred on the element pivot
    layers: list[Layer] = []
    if spec.bar is not None:
        pxk, pyk, a, rk, _ = spec.bar
        em = info.px
        pw, ph = w + 2 * pxk * em, h + 2 * pyk * em
        layers.append(Layer(rgba=panel_patch(pw, ph, (0, 0, 0), a, radius=int(rk * em)), x=-pw / 2, y=-ph / 2))
    layers.append(text_layer(patch, info, 0.0, base_y, "center"))
    bw, bh = w, h
    if spec.bar is not None:
        bw, bh = w + 2 * spec.bar[0] * info.px, h + 2 * spec.bar[1] * info.px
    c, s = abs(math.cos(theta)), abs(math.sin(theta))
    cx, cy = _place(ctx, bw * c + bh * s, bw * s + bh * c, upright=abs(theta) < 0.2)
    m = Motion(pos0=(float(round(cx)), float(round(cy))), theta0=theta, kind="static", integer_pos=True)
    r = ctx.rng.random()
    if cat in ("rot90", "rot", "long") and r < 0.12:  # 3D-tracked look: a perspective tilt on top of the rotation
        m.flip_axis = ctx.pick(["x", "y"])
        m.phi0 = ctx.u(0.15, 0.5) * (1 if ctx.chance(0.5) else -1)
        m.focal = ctx.u(900, 1800)
        m.kind = "anim"
        m.integer_pos = False
    elif r < 0.22:  # slow drift / zoom of a tracked label
        m.vel = (float(ctx.rng.normal(0, 1.2)), float(ctx.rng.normal(0, 0.6)))
        m.scale_rate = float(ctx.rng.normal(0, 0.006))
        m.shutter = ctx.u(0.3, 0.7)
        m.kind = "tracked"
        m.integer_pos = False
    _maybe_fade(ctx, m, 0.12)
    ctx.count(f"caption:{cat}")
    return [Element("caption", layers, m, z=16.5 + ctx.u(0, 1.5))]


def build_captions(ctx: Ctx) -> list[Element]:
    """Draw every category independently with its configured probability."""
    out: list[Element] = []
    for cat, p in ctx.cfg.caption_probs.items():
        if p > 0 and ctx.chance(p):
            out += caption(ctx, cat)
    return out
