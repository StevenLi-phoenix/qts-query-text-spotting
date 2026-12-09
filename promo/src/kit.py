"""Drawing kit: palette, fonts, text, shapes, glow, easing, images (skia).

Everything draws on a skia canvas of the 1920x1080 frame. Colours are (r, g, b) tuples; alpha is a separate float.
"""
from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import skia

W, H, FPS = 1920, 1080, 60
ROOT = Path(__file__).resolve().parent.parent
FONT_DIR = Path(os.environ.get("PROMO_FONTS", ROOT / "work" / "fonts"))

# palette: QTS = cyan, query / highlight = amber, baseline / failure = coral red
BG = (6, 8, 12)
INK = (238, 242, 247)
MUTED = (139, 149, 165)
DIM = (74, 82, 97)
LINE = (36, 42, 54)
PANEL = (13, 17, 24)
CYAN = (54, 232, 214)
AMBER = (255, 184, 76)
RED = (255, 88, 102)
BLUE = (96, 156, 255)
VIOLET = (170, 128, 255)

SAMPLING = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
SAMPLING_HQ = skia.SamplingOptions(skia.CubicResampler.Mitchell())


# ------------------------------------------------------------------ easing
def clamp(x: float, a: float = 0.0, b: float = 1.0) -> float:
    return a if x < a else b if x > b else x


def lerp(a, b, t):
    return a + (b - a) * t


def ease_out(x: float) -> float:
    x = clamp(x); return 1 - (1 - x) ** 3


def ease_in(x: float) -> float:
    x = clamp(x); return x ** 3


def ease_io(x: float) -> float:
    x = clamp(x); return 4 * x ** 3 if x < 0.5 else 1 - (-2 * x + 2) ** 3 / 2


def ease_expo(x: float) -> float:
    x = clamp(x); return 1.0 if x >= 1 else 1 - 2 ** (-10 * x)


def back_out(x: float, s: float = 1.4) -> float:
    x = clamp(x) - 1; return 1 + (s + 1) * x ** 3 + s * x ** 2


def ramp(t: float, a: float, b: float, f=ease_out) -> float:
    """eased 0..1 progress of t over [a, b]"""
    if b <= a: return 1.0 if t >= b else 0.0
    return f((t - a) / (b - a))


def life(t: float, dur: float, fin: float = 0.35, fout: float = 0.35) -> float:
    """alpha of an element that lives on [0, dur]"""
    if t < 0 or t > dur: return 0.0
    a = 1.0
    if fin > 0: a = min(a, ease_out(t / fin))
    if fout > 0: a = min(a, ease_out((dur - t) / fout))
    return a


# ------------------------------------------------------------------ colour / paint
def col(c, a: float = 1.0) -> int:
    return skia.Color(int(c[0]), int(c[1]), int(c[2]), int(255 * clamp(a)))


def mix(c1, c2, t):
    return tuple(int(lerp(a, b, clamp(t))) for a, b in zip(c1, c2))


def paint(c=INK, a: float = 1.0, stroke: float = 0.0, glow: float = 0.0, cap_round: bool = True) -> skia.Paint:
    p = skia.Paint(AntiAlias=True, Color=col(c, a))
    if stroke > 0:
        p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke)
        if cap_round:
            p.setStrokeCap(skia.Paint.kRound_Cap); p.setStrokeJoin(skia.Paint.kRound_Join)
    if glow > 0:
        p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, glow))
    return p


# ------------------------------------------------------------------ fonts
FONT_FILES = {
    "en": {"display": "Inter-800D.ttf", "title": "Inter-700D.ttf", "semi": "Inter-600.ttf", "body": "Inter-500.ttf",
           "reg": "Inter-400.ttf", "light": "Inter-400D.ttf"},
    "zh": {"display": "NotoSansCJKsc-Black.otf", "title": "NotoSansCJKsc-Bold.otf", "semi": "NotoSansCJKsc-Bold.otf",
           "body": "NotoSansCJKsc-Medium.otf", "reg": "NotoSansCJKsc-Regular.otf", "light": "NotoSansCJKsc-Regular.otf"},
    "mono": {"mono": "JetBrainsMono-500.ttf", "monob": "JetBrainsMono-700.ttf", "monor": "JetBrainsMono-400.ttf"},
    "num": {"num": "Inter-800D.ttf", "numb": "Inter-700D.ttf", "numm": "Inter-600.ttf"},
}


@lru_cache(maxsize=64)
def _typeface(name: str) -> skia.Typeface:
    tf = skia.Typeface.MakeFromFile(str(FONT_DIR / name))
    if tf is None: raise FileNotFoundError(FONT_DIR / name)
    return tf


def has_cjk(s: str) -> bool:
    return any("⺀" <= ch <= "鿿" or "＀" <= ch <= "￯" or "　" <= ch <= "〿" for ch in s)


@lru_cache(maxsize=512)
def font(role: str, size: float, lang: str = "en") -> skia.Font:
    if role in FONT_FILES["mono"]: name = FONT_FILES["mono"][role]
    elif role in FONT_FILES["num"]: name = FONT_FILES["num"][role]
    else: name = FONT_FILES[lang][role]
    f = skia.Font(_typeface(name), size)
    f.setSubpixel(True); f.setEdging(skia.Font.Edging.kSubpixelAntiAlias)
    f.setHinting(skia.FontHinting.kSlight)
    return f


def F(role: str, size: float, lang: str = "en", s: str = "") -> skia.Font:
    """font for a string: CJK text in an English role falls back to Noto Sans CJK of the same weight"""
    if s and has_cjk(s):
        if role in FONT_FILES["mono"]: return font("reg", size, "zh")
        if lang == "en" and role in FONT_FILES["en"]: return font(role, size, "zh")
    return font(role, size, lang)


def mark(c: skia.Canvas, x: float, y: float, ok: bool, color, a: float = 1.0, s: float = 22):
    """check / cross drawn as strokes (no font dependency); (x, y) = left baseline"""
    if a <= 0: return
    if ok:
        polyline(c, [(x, y - s * 0.45), (x + s * 0.35, y - s * 0.1), (x + s, y - s * 0.85)], color, s * 0.13, a)
    else:
        polyline(c, [(x, y - s * 0.85), (x + s * 0.75, y - s * 0.1)], color, s * 0.13, a)
        polyline(c, [(x + s * 0.75, y - s * 0.85), (x, y - s * 0.1)], color, s * 0.13, a)


def text_w(s: str, f: skia.Font, tracking: float = 0.0) -> float:
    if not s: return 0.0
    return f.measureText(s) + tracking * f.getSize() * (len(s) - 1)


def text(c: skia.Canvas, s: str, x: float, y: float, f: skia.Font, color=INK, a: float = 1.0, align: str = "l",
         tracking: float = 0.0, glow: float = 0.0, glow_a: float = 0.6, glow_color=None, shadow: float = 0.0) -> float:
    """draw at baseline y; tracking in ems; returns the width"""
    if not s or a <= 0.003: return 0.0
    w = text_w(s, f, tracking)
    x0 = x - w if align == "r" else x - w / 2 if align == "c" else x

    def put(p):
        if tracking == 0:
            c.drawString(s, x0, y, f, p)
        else:
            xx = x0
            for ch in s:
                c.drawString(ch, xx, y, f, p); xx += f.measureText(ch) + tracking * f.getSize()
    if shadow > 0:
        put(paint((0, 0, 0), a * 0.75, glow=shadow))
    if glow > 0:
        put(paint(glow_color or color, a * glow_a, glow=glow))
    put(paint(color, a))
    return w


def cap_h(f: skia.Font) -> float:
    m = f.getMetrics()
    return -m.fAscent * 0.72


def wrap(s: str, f: skia.Font, maxw: float, lang: str) -> list[str]:
    """greedy wrap: words for English, characters for Chinese (no line may start with closing punctuation)"""
    if text_w(s, f) <= maxw: return [s]
    lines: list[str] = []
    if lang == "en":
        cur = ""
        for wd in s.split(" "):
            t = (cur + " " + wd).strip()
            if text_w(t, f) <= maxw or not cur: cur = t
            else: lines.append(cur); cur = wd
        if cur: lines.append(cur)
        return lines
    cur = ""
    for ch in s:
        if text_w(cur + ch, f) <= maxw or not cur: cur += ch
        else:
            if ch in "，。、：；！？）》」』”’%": cur += ch; continue  # kinsoku: keep closing punctuation on the line
            lines.append(cur); cur = ch
    if cur: lines.append(cur)
    return lines


# ------------------------------------------------------------------ shapes
def rrect(c: skia.Canvas, x, y, w, h, r, fill=PANEL, a: float = 1.0, stroke=None, sw: float = 1.5, sa: float = 1.0):
    rr = skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x, y, w, h), r, r)
    if fill is not None and a > 0: c.drawRRect(rr, paint(fill, a))
    if stroke is not None and sa > 0: c.drawRRect(rr, paint(stroke, sa, stroke=sw))


def polyline(c: skia.Canvas, pts, color=CYAN, w: float = 2.0, a: float = 1.0, closed: bool = False, glow: float = 0.0,
             dash: tuple | None = None, glow_a: float = 0.55):
    if len(pts) < 2 or a <= 0: return
    path = skia.Path(); path.moveTo(*pts[0])
    for p in pts[1:]: path.lineTo(*p)
    if closed: path.close()
    if glow > 0:
        c.drawPath(path, paint(color, a * glow_a, stroke=w * 2.2, glow=glow))
    p = paint(color, a, stroke=w)
    if dash: p.setPathEffect(skia.DashPathEffect.Make(list(dash), 0))
    c.drawPath(path, p)


def fill_poly(c: skia.Canvas, pts, color=CYAN, a: float = 0.2):
    if len(pts) < 3 or a <= 0: return
    path = skia.Path(); path.moveTo(*pts[0])
    for p in pts[1:]: path.lineTo(*p)
    path.close(); c.drawPath(path, paint(color, a))


def dot(c: skia.Canvas, x, y, r, color=CYAN, a: float = 1.0, glow: float = 0.0):
    if glow > 0: c.drawCircle(x, y, r * 2.2, paint(color, a * 0.5, glow=glow))
    c.drawCircle(x, y, r, paint(color, a))


def corner_brackets(c: skia.Canvas, quad, color=CYAN, w: float = 2.5, a: float = 1.0, frac: float = 0.22, glow: float = 6.0):
    """four L-shaped corner marks along the quad's edges"""
    q = [np.asarray(p, float) for p in quad]
    for i in range(4):
        p, nx, pv = q[i], q[(i + 1) % 4], q[(i - 1) % 4]
        e1 = (nx - p); e2 = (pv - p)
        l = min(np.linalg.norm(e1), np.linalg.norm(e2))
        s = max(6.0, min(l * frac * 1.6, 40.0))
        a1 = p + e1 / max(np.linalg.norm(e1), 1e-6) * s
        a2 = p + e2 / max(np.linalg.norm(e2), 1e-6) * s
        polyline(c, [tuple(a1), tuple(p), tuple(a2)], color, w, a, glow=glow)


def grid(c: skia.Canvas, a: float = 0.06, step: int = 60, color=INK):
    p = paint(color, a, stroke=1.0)
    for x in range(0, W + 1, step): c.drawLine(x, 0, x, H, p)
    for y in range(0, H + 1, step): c.drawLine(0, y, W, y, p)


# ------------------------------------------------------------------ images
def to_image(rgb: np.ndarray) -> skia.Image:
    if rgb.shape[2] == 3:
        rgba = np.empty((rgb.shape[0], rgb.shape[1], 4), np.uint8); rgba[..., :3] = rgb; rgba[..., 3] = 255
    else:
        rgba = np.ascontiguousarray(rgb)
    return skia.Image.fromarray(rgba, colorType=skia.kRGBA_8888_ColorType)


def draw_image(c: skia.Canvas, img: skia.Image, dst: skia.Rect, a: float = 1.0, blur: float = 0.0, src: skia.Rect | None = None,
               hq: bool = False, bright: float = 1.0, sat: float = 1.0):
    p = skia.Paint(AntiAlias=True); p.setAlphaf(clamp(a))
    if blur > 0: p.setImageFilter(skia.ImageFilters.Blur(blur, blur, skia.TileMode.kClamp))
    if bright != 1.0 or sat != 1.0:
        lum = [0.2126, 0.7152, 0.0722]
        m = []
        for i in range(3):
            row = [(lum[j] * (1 - sat) + (sat if i == j else 0)) * bright for j in range(3)]
            m += row + [0, 0]
        m += [0, 0, 0, 1, 0]
        p.setColorFilter(skia.ColorFilters.Matrix(m))
    if src is None: src = skia.Rect.MakeWH(img.width(), img.height())
    c.drawImageRect(img, src, dst, SAMPLING_HQ if hq else SAMPLING, p)


@lru_cache(maxsize=4)
def vignette_img(strength: float = 0.6) -> skia.Image:
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    d = np.sqrt(((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2) / math.sqrt(2)
    al = (np.clip((d - 0.35) / 0.65, 0, 1) ** 1.6 * 255 * strength).astype(np.uint8)
    arr = np.zeros((H, W, 4), np.uint8); arr[..., 3] = al
    return skia.Image.fromarray(arr, colorType=skia.kRGBA_8888_ColorType)


@lru_cache(maxsize=1)
def grain_imgs() -> list[skia.Image]:
    rng = np.random.default_rng(7); out = []
    for _ in range(8):
        n = rng.normal(0, 1, (H // 2, W // 2)).astype(np.float32)
        arr = np.zeros((H // 2, W // 2, 4), np.uint8)
        v = np.clip(128 + n * 60, 0, 255).astype(np.uint8)
        arr[..., 0] = arr[..., 1] = arr[..., 2] = v; arr[..., 3] = 255
        out.append(skia.Image.fromarray(arr, colorType=skia.kRGBA_8888_ColorType))
    return out


def grain(c: skia.Canvas, frame_no: int, a: float = 0.035):
    p = skia.Paint(); p.setAlphaf(a); p.setBlendMode(skia.BlendMode.kOverlay)
    c.drawImageRect(grain_imgs()[frame_no % 8], skia.Rect.MakeWH(W, H), SAMPLING, p)


def vgrad(c: skia.Canvas, y0: float, y1: float, c0, a0: float, c1, a1: float, x0: float = 0, x1: float = W):
    sh = skia.GradientShader.MakeLinear([skia.Point(0, y0), skia.Point(0, y1)], [col(c0, a0), col(c1, a1)])
    p = skia.Paint(Shader=sh); c.drawRect(skia.Rect(x0, min(y0, y1), x1, max(y0, y1)), p)


def radial(c: skia.Canvas, x, y, r, color, a: float):
    sh = skia.GradientShader.MakeRadial(skia.Point(x, y), r, [col(color, a), col(color, 0)])
    c.drawCircle(x, y, r, skia.Paint(Shader=sh))
