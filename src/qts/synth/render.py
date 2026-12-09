"""Text-line rasteriser with exact per-character ink boxes, plus panel / icon / occluder patches.

A line is laid out glyph by glyph (so every character's position is known exactly), composed at
``supersample`` × resolution with its effects (stroke, shadow, glow, gradient, italic shear,
fake bold) and downscaled with area averaging (the 1080p→720p look). The result is a
*premultiplied* float32 RGBA patch plus a separate ink mask (glyph body + stroke, used for
visibility labels) and the ink box of every character in patch pixel coordinates.

Character box definition (the label contract of this generator): the tight axis-aligned box of
the glyph's fill ink in the line's own frame, grown by the stroke radius when the line has an
outline (the outline is part of the visible text). Shadows and glows are not included.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from qts.data.glyphs import default_renderer
from qts.synth.fonts import FontBank, FontEntry, font_for

log = logging.getLogger(__name__)

RGB = tuple[int, int, int]

# Characters dropped because the query-side glyph stack cannot draw them (last-resort net in
# ``resolve_fonts``; the text sources already resample such strings, so this should stay empty).
UNRENDERABLE_DROPPED: Counter[str] = Counter()


# --------------------------------------------------------------------------------------------
# Glyph cache
# --------------------------------------------------------------------------------------------
@dataclass
class Glyph:
    mask: np.ndarray  # uint8 (h, w) tight ink crop, empty (0, 0) for blank glyphs
    ox: int  # ink left relative to the pen position
    oy: int  # ink top relative to the baseline (negative = above)
    adv: float  # advance width


class GlyphCache:
    def __init__(self, max_items: int = 100_000) -> None:
        self._d: dict[tuple[str, int, str, int], Glyph] = {}
        self.max_items = max_items
        self.hits = 0
        self.misses = 0

    def get(self, font: FontEntry, size: int, ch: str, shear_q: int = 0) -> Glyph:
        key = (font.key, size, ch, shear_q)
        g = self._d.get(key)
        if g is not None:
            self.hits += 1
            return g
        self.misses += 1
        if len(self._d) >= self.max_items:
            self._d.clear()
        g = self._render(font, size, ch, shear_q)
        self._d[key] = g
        return g

    @staticmethod
    def _render(font: FontEntry, size: int, ch: str, shear_q: int) -> Glyph:
        f = font_for(font, size)
        adv = float(f.getlength(ch))
        if ch.isspace():
            return Glyph(np.zeros((0, 0), np.uint8), 0, 0, adv)
        core, (ox, oy) = f.getmask2(ch, mode="L", anchor="ls")
        w, h = core.size
        if w == 0 or h == 0:
            return Glyph(np.zeros((0, 0), np.uint8), 0, 0, adv)
        m = np.frombuffer(bytes(core), np.uint8).reshape(h, w)
        if shear_q:
            shear = shear_q / 100.0
            # Layout coords X' = X - shear * Y (Y relative to the baseline, negative above it, so a
            # positive shear leans the glyph to the right). Mask pixel (x, y) sits at (ox+x, oy+y).
            pad = int(np.ceil(abs(shear) * h)) + 1
            M = np.array([[1.0, -shear, float(pad)], [0.0, 1.0, 0.0]], np.float32)
            m = cv2.warpAffine(m, M, (w + 2 * pad, h), flags=cv2.INTER_LINEAR)
            ox = int(round(ox - shear * oy - pad))
        ink = m > 6
        rows = np.flatnonzero(ink.any(axis=1))
        if rows.size == 0:
            return Glyph(np.zeros((0, 0), np.uint8), 0, 0, adv)
        cols = np.flatnonzero(ink.any(axis=0))
        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
        return Glyph(np.ascontiguousarray(m[y0:y1, x0:x1]), int(ox + x0), int(oy + y0), adv)


_GLYPHS = GlyphCache()


def glyph_cache() -> GlyphCache:
    return _GLYPHS


# --------------------------------------------------------------------------------------------
# Styles
# --------------------------------------------------------------------------------------------
@dataclass
class TextStyle:
    px: float  # font size (em) in output pixels
    fill: list[RGB]  # per character fill colors (len == len(text)) or a single color
    alpha: float = 1.0
    gradient: tuple[RGB, RGB] | None = None  # vertical top->bottom fill gradient (overrides fill)
    stroke: float = 0.0  # outline radius in output px
    stroke_rgb: RGB = (0, 0, 0)
    stroke_alpha: float = 1.0
    shadow: tuple[float, float, float, RGB, float] | None = None  # dx, dy, blur, rgb, alpha
    glow: tuple[float, RGB, float] | None = None  # radius, rgb, alpha
    shear: float = 0.0  # italic
    tracking: float = 0.0  # extra px between characters (output px)
    bold: float = 0.0  # fake bold dilation radius in output px
    supersample: float = 1.0
    blur: float = 0.0  # gaussian sigma applied to the finished patch (output px)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"px": round(self.px, 2), "alpha": round(self.alpha, 3)}
        d["fill"] = list(self.fill[0]) if self.fill else None
        if self.gradient:
            d["gradient"] = [list(self.gradient[0]), list(self.gradient[1])]
        if self.stroke:
            d["stroke"] = round(self.stroke, 2)
            d["stroke_rgb"] = list(self.stroke_rgb)
        if self.shadow:
            d["shadow"] = [round(float(v), 2) for v in self.shadow[:3]]
        if self.glow:
            d["glow"] = round(self.glow[0], 2)
        if self.shear:
            d["shear"] = round(self.shear, 3)
        if self.bold:
            d["bold"] = round(self.bold, 2)
        d["ss"] = self.supersample
        return d


@dataclass
class LinePatch:
    """A rendered line. Coordinates are patch pixels at output scale."""

    rgba: np.ndarray  # float32 (h, w, 4), premultiplied, alpha in [0, 1]
    ink: np.ndarray  # float32 (h, w): text body (fill + stroke) coverage, independent of alpha
    boxes: list[tuple[float, float, float, float] | None]  # per char (x0, y0, x1, y1), None = no ink
    baseline: float  # y of the baseline in patch coords
    pen0: float  # x of the pen origin
    advance: float  # total advance width in output px
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgba.shape[1], self.rgba.shape[0]

    def ink_box(self) -> tuple[float, float, float, float] | None:
        bs = [b for b in self.boxes if b is not None]
        if not bs:
            return None
        return min(b[0] for b in bs), min(b[1] for b in bs), max(b[2] for b in bs), max(b[3] for b in bs)


def _disk(r: int) -> np.ndarray:
    r = max(1, int(r))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def measure(text: str, fonts: list[FontEntry | None], px: float, tracking: float = 0.0) -> float:
    """Advance width of ``text`` in output px (no supersampling, used for layout/wrapping)."""
    size = max(1, int(round(px)))
    w = 0.0
    for ch, fe in zip(text, fonts):
        if fe is None:
            continue
        w += _GLYPHS.get(fe, size, ch).adv + tracking
    return max(0.0, w - tracking)


def render_line(text: str, fonts: list[FontEntry | None], style: TextStyle) -> LinePatch:
    """Rasterise one line. ``fonts[i]`` is the font for ``text[i]`` (None only for spaces)."""
    s = float(style.supersample)
    size = max(1, int(round(style.px * s)))
    shear_q = int(round(style.shear * 100))
    stroke_r = style.stroke * s
    bold_r = style.bold * s
    track = style.tracking * s

    # ---- layout
    pen = 0.0
    placed: list[tuple[Glyph, int, int] | None] = []
    for ch, fe in zip(text, fonts):
        if fe is None or ch.isspace():
            sp_font = fe or next((f for f in fonts if f is not None), None)
            adv = _GLYPHS.get(sp_font, size, " ").adv if sp_font is not None else size * 0.3
            placed.append(None)
            pen += adv + track
            continue
        g = _GLYPHS.get(fe, size, ch, shear_q)
        if g.mask.size == 0:
            placed.append(None)
        else:
            placed.append((g, int(round(pen + g.ox)), g.oy))
        pen += g.adv + track
    advance = max(0.0, pen - track)

    inks = [p for p in placed if p is not None]
    grow = stroke_r + bold_r
    if inks:
        ix0 = min(x for _, x, _ in inks)
        iy0 = min(y for _, _, y in inks)
        ix1 = max(x + g.mask.shape[1] for g, x, _ in inks)
        iy1 = max(y + g.mask.shape[0] for g, _, y in inks)
    else:
        ix0, iy0, ix1, iy1 = 0, -size, max(1, int(advance)), 0
    pad = int(np.ceil(grow)) + 2
    if style.shadow:
        dx, dy, sb, _, _ = style.shadow
        pad = max(pad, int(np.ceil(grow + max(abs(dx), abs(dy)) * s + 3 * sb * s)) + 2)
    if style.glow:
        pad = max(pad, int(np.ceil(grow + style.glow[0] * s * 2)) + 2)
    # make the padded canvas a multiple of the supersample factor for a clean downscale
    W = ix1 - ix0 + 2 * pad
    H = iy1 - iy0 + 2 * pad
    if s != 1.0:
        k = int(round(s * 2))
        W += (-W) % k
        H += (-H) % k
    offx, offy = pad - ix0, pad - iy0  # canvas = layout + off

    fill = np.zeros((H, W), np.float32)
    colmap = np.zeros((H, W, 3), np.float32)
    boxes_ss: list[tuple[float, float, float, float] | None] = []
    single = len(style.fill) == 1
    for i, p in enumerate(placed):
        if p is None:
            boxes_ss.append(None)
            continue
        g, x, y = p
        h, w = g.mask.shape
        cx, cy = x + offx, y + offy
        m = g.mask.astype(np.float32) * (1.0 / 255.0)
        np.maximum(fill[cy : cy + h, cx : cx + w], m, out=fill[cy : cy + h, cx : cx + w])
        if not single:
            c = np.asarray(style.fill[i], np.float32) / 255.0
            sl = colmap[cy : cy + h, cx : cx + w]
            sel = m > 0.02
            sl[sel] = c
        boxes_ss.append((cx - grow, cy - grow, cx + w + grow, cy + h + grow))
    if single:
        colmap[:] = np.asarray(style.fill[0], np.float32) / 255.0
    elif inks:
        # spread colors into the anti-aliased fringe / bold dilation
        colmap = cv2.dilate(colmap, _disk(max(1, int(np.ceil(bold_r + 1)))))
    if style.gradient is not None:
        top = np.asarray(style.gradient[0], np.float32) / 255.0
        bot = np.asarray(style.gradient[1], np.float32) / 255.0
        y0, y1 = offy + iy0, offy + iy1
        t = np.clip((np.arange(H, dtype=np.float32) - y0) / max(1.0, y1 - y0), 0, 1)[:, None, None]
        colmap = (top * (1 - t) + bot * t) * np.ones((1, W, 1), np.float32)

    if bold_r >= 0.5:
        fill = cv2.dilate(fill, _disk(int(round(bold_r))))
    body = fill
    if stroke_r >= 0.35:
        r_int = int(np.ceil(stroke_r))
        stroke = cv2.dilate(fill, _disk(r_int))
        if r_int > stroke_r + 0.25:  # fractional radius: soften
            stroke = cv2.GaussianBlur(stroke, (0, 0), 0.5)
            stroke = np.maximum(stroke, fill)
        body = np.maximum(fill, stroke)
    else:
        stroke = None

    rgb = np.zeros((H, W, 3), np.float32)
    a = np.zeros((H, W), np.float32)

    def over(layer_rgb: np.ndarray, layer_a: np.ndarray) -> None:
        nonlocal rgb, a
        inv = 1.0 - layer_a
        rgb = layer_rgb * layer_a[..., None] + rgb * inv[..., None]
        a = layer_a + a * inv

    if style.glow:
        gr, gc, ga = style.glow
        gm = cv2.dilate(body, _disk(max(1, int(round(gr * s * 0.6)))))
        gm = cv2.GaussianBlur(gm, (0, 0), max(0.5, gr * s * 0.6))
        over(np.broadcast_to(np.asarray(gc, np.float32) / 255.0, (H, W, 3)), np.clip(gm * ga * 1.4, 0, 1))
    if style.shadow:
        dx, dy, sb, sc, sa = style.shadow
        M = np.float32([[1, 0, dx * s], [0, 1, dy * s]])
        sm = cv2.warpAffine(body, M, (W, H), flags=cv2.INTER_LINEAR)
        if sb > 0.05:
            sm = cv2.GaussianBlur(sm, (0, 0), sb * s)
        over(np.broadcast_to(np.asarray(sc, np.float32) / 255.0, (H, W, 3)), np.clip(sm * sa, 0, 1))
    if stroke is not None:
        over(
            np.broadcast_to(np.asarray(style.stroke_rgb, np.float32) / 255.0, (H, W, 3)),
            stroke * style.stroke_alpha,
        )
    over(colmap, fill)

    rgba = np.empty((H, W, 4), np.float32)
    rgba[..., :3] = rgb  # already premultiplied by the "over" accumulation
    rgba[..., 3] = a
    rgba *= style.alpha
    ink = body

    if s != 1.0:
        Wo, Ho = int(round(W / s)), int(round(H / s))
        rgba = cv2.resize(rgba, (Wo, Ho), interpolation=cv2.INTER_AREA)
        ink = cv2.resize(ink, (Wo, Ho), interpolation=cv2.INTER_AREA)
        sx, sy = Wo / W, Ho / H
    else:
        sx = sy = 1.0
    if style.blur > 0.05:
        rgba = cv2.GaussianBlur(rgba, (0, 0), style.blur)
    boxes = [None if b is None else (b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy) for b in boxes_ss]
    return LinePatch(
        rgba=np.ascontiguousarray(rgba, dtype=np.float32),
        ink=np.ascontiguousarray(ink, dtype=np.float32),
        boxes=boxes,
        baseline=offy * sy,
        pen0=offx * sx,
        advance=advance / s,
        text=text,
    )


# --------------------------------------------------------------------------------------------
# Font resolution for a string
# --------------------------------------------------------------------------------------------
def resolve_fonts(
    bank: FontBank,
    rng: np.random.Generator,
    text: str,
    primary: FontEntry,
    prefer: list[FontEntry],
) -> tuple[str, list[FontEntry | None]]:
    """Pick a font for every character; drop characters no available font can draw.

    Characters the query-side ``GlyphRenderer`` has no real glyph for are dropped as well (they would
    be drawn as real glyphs here but queried as bit patterns); every distinct such character is
    warned about once per process and counted in ``UNRENDERABLE_DROPPED``.

    Returns the (possibly shortened) text and the per-character font list (None for spaces).
    """
    out_chars: list[str] = []
    fonts: list[FontEntry | None] = []
    chain = [primary] + [f for f in prefer if f is not primary]
    renderer = default_renderer()
    for ch in text:
        if ch.isspace():
            out_chars.append(" ")
            fonts.append(None)
            continue
        if not renderer.covers(ch):
            if ch not in UNRENDERABLE_DROPPED:
                log.warning("synth text contained U+%04X %r, which the query glyph stack cannot render: dropped", ord(ch), ch)
            UNRENDERABLE_DROPPED[ch] += 1
            continue
        fe = None
        for f in chain:
            if bank.has(f, ch):
                fe = f
                break
        if fe is None:
            fe = bank.find_cover(rng, ch, [])
            if fe is not None:
                chain.append(fe)
        if fe is None:
            log.debug("dropping uncovered char U+%04X", ord(ch))
            continue
        out_chars.append(ch)
        fonts.append(fe)
    # collapse double spaces created by drops (leading/trailing spaces are kept: segments of a
    # line are resolved separately and the caller strips the whole line)
    txt = "".join(out_chars)
    keep = [i for i in range(len(txt)) if not (txt[i] == " " and i > 0 and txt[i - 1] == " ")]
    txt2 = "".join(txt[i] for i in keep)
    f2 = [fonts[i] for i in keep]
    return txt2, f2


# --------------------------------------------------------------------------------------------
# Non-text patches (panels, icons, occluders). All premultiplied float32 RGBA.
# --------------------------------------------------------------------------------------------
def panel_patch(
    w: int,
    h: int,
    rgb: RGB,
    alpha: float,
    *,
    radius: int = 0,
    border: RGB | None = None,
    border_w: int = 0,
    gradient: tuple[RGB, RGB] | None = None,
    horizontal_fade: bool = False,
) -> np.ndarray:
    w, h = max(2, int(w)), max(2, int(h))
    a = np.ones((h, w), np.float32)
    if radius > 0:
        a = np.zeros((h, w), np.float32)
        r = min(radius, h // 2, w // 2)
        cv2.rectangle(a, (r, 0), (w - 1 - r, h - 1), 1.0, -1)
        cv2.rectangle(a, (0, r), (w - 1, h - 1 - r), 1.0, -1)
        for cx, cy in ((r, r), (w - 1 - r, r), (r, h - 1 - r), (w - 1 - r, h - 1 - r)):
            cv2.circle(a, (cx, cy), r, 1.0, -1, lineType=cv2.LINE_AA)
    if horizontal_fade:
        x = np.linspace(0, 1, w, dtype=np.float32)
        a *= np.clip(np.minimum(x, 1 - x) * 6, 0, 1)[None, :]
    col = np.empty((h, w, 3), np.float32)
    if gradient is not None:
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        col[:] = (np.asarray(gradient[0], np.float32) * (1 - t) + np.asarray(gradient[1], np.float32) * t) / 255.0
    else:
        col[:] = np.asarray(rgb, np.float32) / 255.0
    if border is not None and border_w > 0:
        bm = np.zeros((h, w), np.float32)
        cv2.rectangle(bm, (0, 0), (w - 1, h - 1), 1.0, border_w)
        col = col * (1 - bm[..., None]) + (np.asarray(border, np.float32) / 255.0) * bm[..., None]
    a = a * alpha
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = col * a[..., None]
    out[..., 3] = a
    return out


def icon_patch(rng: np.random.Generator, size: int, rgb: RGB, kind: str | None = None) -> np.ndarray:
    """Small UI glyph-like symbol (not text): circle, diamond, gamepad-ish, arrow, star, bar, skull."""
    size = max(4, int(size))
    s4 = size * 4
    m = np.zeros((s4, s4), np.uint8)
    kinds = ["circle", "diamond", "pad", "arrow", "star", "bar", "ring", "square", "plane", "chevron"]
    k = kind or kinds[int(rng.integers(len(kinds)))]
    c = s4 // 2
    r = int(s4 * 0.42)
    if k == "circle":
        cv2.circle(m, (c, c), r, 255, -1)
    elif k == "ring":
        cv2.circle(m, (c, c), r, 255, max(2, s4 // 8))
    elif k == "diamond":
        cv2.fillConvexPoly(m, np.array([[c, c - r], [c + r, c], [c, c + r], [c - r, c]], np.int32), 255)
    elif k == "square":
        cv2.rectangle(m, (c - r, c - r), (c + r, c + r), 255, -1)
    elif k == "pad":
        cv2.rectangle(m, (c - r, c - r // 2), (c + r, c + r // 2), 255, max(2, s4 // 10))
        cv2.circle(m, (c - r // 2, c), max(2, s4 // 12), 255, -1)
        cv2.circle(m, (c + r // 2, c), max(2, s4 // 12), 255, -1)
    elif k == "arrow":
        cv2.fillConvexPoly(m, np.array([[c - r, c - r // 4], [c + r // 3, c - r // 4], [c + r // 3, c - r // 2],
                                        [c + r, c], [c + r // 3, c + r // 2], [c + r // 3, c + r // 4],
                                        [c - r, c + r // 4]], np.int32), 255)
    elif k == "star":
        pts = []
        for i in range(10):
            ang = -np.pi / 2 + i * np.pi / 5
            rr = r if i % 2 == 0 else r * 0.45
            pts.append([c + rr * np.cos(ang), c + rr * np.sin(ang)])
        cv2.fillPoly(m, [np.array(pts, np.int32)], 255)
    elif k == "bar":
        cv2.rectangle(m, (c - r, c - r // 3), (c + r, c + r // 3), 255, -1)
    elif k == "plane":
        cv2.rectangle(m, (c - r, c - r // 8), (c + r, c + r // 8), 255, -1)
        cv2.rectangle(m, (c - r // 6, c - r), (c + r // 6, c + r // 2), 255, -1)
        cv2.rectangle(m, (c - r // 2, c + r // 3), (c + r // 2, c + r // 2), 255, -1)
    else:  # chevron
        cv2.polylines(m, [np.array([[c - r, c - r // 2], [c, c + r // 2], [c + r, c - r // 2]], np.int32)],
                      False, 255, max(2, s4 // 8))
    a = cv2.resize(m, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    out = np.empty((size, size, 4), np.float32)
    out[..., :3] = (np.asarray(rgb, np.float32) / 255.0) * a[..., None]
    out[..., 3] = a
    return out


def blob_patch(rng: np.random.Generator, w: int, h: int, rgb: RGB, alpha: float, soft: float = 0.3) -> np.ndarray:
    """Irregular soft occluder (smoke / explosion / silhouette)."""
    w, h = max(4, int(w)), max(4, int(h))
    small = rng.random((max(2, h // 16), max(2, w // 16))).astype(np.float32)
    noise = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    a = np.clip((1.0 - d) * 1.5 + (noise - 0.5) * 1.2, 0, 1)
    if soft > 0:
        a = cv2.GaussianBlur(a, (0, 0), max(0.5, soft * min(w, h) * 0.1))
    a = a * alpha
    shade = 0.75 + 0.5 * noise
    out = np.empty((h, w, 4), np.float32)
    out[..., :3] = np.clip((np.asarray(rgb, np.float32) / 255.0)[None, None, :] * shade[..., None], 0, 1) * a[..., None]
    out[..., 3] = a
    return out
