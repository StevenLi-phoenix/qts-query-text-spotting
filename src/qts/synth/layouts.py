"""Element builders: game-UI layouts and subtitle/flower-text animations.

Every builder returns :class:`~qts.synth.scene.Element` objects made of text lines, panels and
icons in element coordinates plus a :class:`~qts.synth.motion.Motion`.

Game UI (the bulk, mostly 9–24 px): 3D nameplates (War Thunder style dark-red two-line plates
with icon prefix, distance line, overlapping clusters), killfeed rows ("name (vehicle) icon name
(vehicle)", split at icons, long rows wrapped), chat (name: message, wrapped), kill cards with
panels, scoreboards (truncated names with ellipsis), HUD key/value columns with changing numbers,
toasts, menus, tiny labels, watermarks, danmaku.

Subtitle class (~20 % of lines): static/fading subtitles with outline/shadow/bar, flower text
(fling, spin at any angle, scale bounce, perspective flip, fades, motion blur), 3D-tracked
captions (continuous zoom 40↔8 px, partial exits, a smaller companion label) and a
Star-Wars-style justified paragraph under strong perspective scrolling into depth.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from qts.synth.config import SynthConfig
from qts.synth.fonts import DISPLAY_CATS, FontBank, FontEntry
from qts.synth.motion import Motion, Tween
from qts.synth.negatives import EDIT_KINDS, make_near_negatives
from qts.synth.render import (
    RGB,
    LinePatch,
    TextStyle,
    blob_patch,
    icon_patch,
    measure,
    panel_patch,
    render_line,
    resolve_fonts,
)
from qts.synth.scene import Element, Layer, LineInfo
from qts.synth.text import TextSource

log = logging.getLogger(__name__)

def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x3040 <= o <= 0x30FF or 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xFF00 <= o <= 0xFFEF


_NO_LINE_START = set("，。！？、；：）」』】”’,.!?;:)]}…%")


# --------------------------------------------------------------------------------------------
# Theme / context
# --------------------------------------------------------------------------------------------
@dataclass
class Theme:
    wt: bool
    ui_font: FontEntry
    title_font: FontEntry
    fancy_fonts: list[FontEntry]
    prefer: list[FontEntry]
    colors: dict[str, RGB]
    panel_rgb: RGB
    panel_alpha: float
    ui_effect: str
    supersample: float
    pixel: bool


def _hsv(h: float, s: float, v: float) -> RGB:
    i = int(h * 6) % 6
    f = h * 6 - int(h * 6)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    r, g, b = [(v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q)][i]
    return int(r * 255), int(g * 255), int(b * 255)


@dataclass
class Ctx:
    cfg: SynthConfig
    rng: np.random.Generator
    bank: FontBank
    src: TextSource
    W: int
    H: int
    bg_small: np.ndarray  # (h, w, 3) float32 thumbnail of the first background frame
    theme: Theme | None = None
    _track: int = 0
    _block: int = 0
    names: list[str] = field(default_factory=list)
    stats: dict[str, int] = field(default_factory=dict)
    occupied: list[tuple[float, float, float, float]] = field(default_factory=list)

    # ---------------------------------------------------------------- placement
    def spot(
        self,
        layers: list[Layer],
        sampler: Any,
        tries: int = 12,
        max_overlap: float = 0.08,
    ) -> tuple[float, float] | None:
        """Pick an anchor from ``sampler()`` so the element's box barely overlaps other panels."""
        if not layers:
            return None
        bx0 = min(L.x for L in layers)
        by0 = min(L.y for L in layers)
        bx1 = max(L.x + L.rgba.shape[1] for L in layers)
        by1 = max(L.y + L.rgba.shape[0] for L in layers)
        for _ in range(tries):
            x, y = sampler()
            r = (x + bx0, y + by0, x + bx1, y + by1)
            ok = True
            for o in self.occupied:
                iw = min(r[2], o[2]) - max(r[0], o[0])
                ih = min(r[3], o[3]) - max(r[1], o[1])
                if iw > 0 and ih > 0:
                    a = min((r[2] - r[0]) * (r[3] - r[1]), (o[2] - o[0]) * (o[3] - o[1]))
                    if iw * ih / max(a, 1.0) > max_overlap:
                        ok = False
                        break
            if ok:
                self.occupied.append(r)
                return x, y
        self.count("placement_fail")
        return None

    # ---------------------------------------------------------------- counters
    def new_track(self) -> int:
        self._track += 1
        return self._track

    def new_block(self) -> int:
        self._block += 1
        return self._block

    def count(self, key: str, n: int = 1) -> None:
        self.stats[key] = self.stats.get(key, 0) + n

    # ---------------------------------------------------------------- sampling helpers
    def u(self, a: float, b: float) -> float:
        return float(self.rng.uniform(a, b))

    def logu(self, a: float, b: float) -> float:
        return float(math.exp(self.rng.uniform(math.log(a), math.log(b))))

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def pick(self, seq: list[Any]) -> Any:
        return seq[int(self.rng.integers(len(seq)))]

    def bg_color(self, x: float, y: float) -> np.ndarray:
        h, w = self.bg_small.shape[:2]
        xi = int(np.clip(x / self.W * w, 0, w - 1))
        yi = int(np.clip(y / self.H * h, 0, h - 1))
        return self.bg_small[yi, xi]

    # ---------------------------------------------------------------- names
    def name(self) -> str:
        """A player name from the clip's pool (names are reused across layouts)."""
        if self.names and self.chance(0.75):
            return self.pick(self.names)
        n = self.src.player_name(self.rng)
        self.names.append(n)
        return n

    def variant(self, text: str) -> str | None:
        """A same-looking edit of ``text`` (in-frame hard negative)."""
        negs = make_near_negatives(text, self.rng, 1, kinds=list(EDIT_KINDS), cfg=self.cfg)
        return negs[0][0] if negs else None

    # ---------------------------------------------------------------- styles
    def text_style(
        self,
        px: float,
        fill: RGB | list[RGB],
        *,
        effect: str | None = None,
        alpha: float = 1.0,
        ss: float | None = None,
        tracking: float = 0.0,
        **kw: Any,
    ) -> TextStyle:
        th = self.theme
        assert th is not None
        eff = effect if effect is not None else th.ui_effect
        st = TextStyle(px=px, fill=fill if isinstance(fill, list) else [fill], alpha=alpha, tracking=tracking)
        if eff in ("outline", "shadow+outline"):
            st.stroke = self.u(0.6, 1.6) if px < 30 else self.u(1.2, max(1.5, px * 0.09))
            st.stroke_rgb = (0, 0, 0) if self.chance(0.85) else _hsv(self.u(0, 1), 0.7, 0.25)
        if eff in ("shadow", "shadow+outline"):
            d = self.u(0.7, 1.6) if px < 30 else self.u(1.5, max(2.0, px * 0.08))
            st.shadow = (d, d, self.u(0.0, 1.2) if px < 30 else self.u(0.5, 3.0), (0, 0, 0), self.u(0.5, 0.95))
        if eff == "glow":
            st.glow = (self.u(1.0, max(1.5, px * 0.15)), _hsv(self.u(0, 1), 0.8, 1.0), self.u(0.4, 0.9))
        st.supersample = ss if ss is not None else (th.supersample if px < 30 and not th.pixel else 1.0)
        if self.chance(self.cfg.p_text_blur) and not self.cfg.clean:
            st.blur = self.u(0.25, 0.7)
        for k, v in kw.items():
            setattr(st, k, v)
        return st

    def _covering(self, font: FontEntry, text: str) -> FontEntry:
        """Usually switch to a font that draws the whole string (fallback mixing stays occasional)."""
        miss = [c for c in text if not c.isspace() and not self.bank.has(font, c)]
        if not miss or not self.chance(0.85):
            return font
        has_cjk = any(_is_cjk(c) for c in text)
        pool = (self.bank.zh_good or self.bank.cjk) if has_cjk else self.bank.latin
        same = [e for e in pool if e.category == font.category and e.is_pixel == font.is_pixel and abs(e.weight - font.weight) <= 150]
        cands = same if same and self.chance(0.7) else pool
        best, best_miss = font, len(miss)
        for _ in range(10):
            e = cands[int(self.rng.integers(len(cands)))]
            m = sum(1 for c in text if not c.isspace() and not self.bank.has(e, c))
            if m < best_miss:
                best, best_miss = e, m
                if m == 0:
                    break
        return best

    def snap_px(self, font: FontEntry, px: float) -> float:
        if font.native_px:
            return float(font.native_px * max(1, round(px / font.native_px)))
        return px

    # ---------------------------------------------------------------- lines
    def line(
        self,
        segs: list[tuple[str, str, RGB]],
        font: FontEntry,
        style: TextStyle,
        kind: str,
        *,
        max_w: float | None = None,
        truncate: bool = False,
        track_id: int | None = None,
    ) -> tuple[LinePatch, LineInfo] | None:
        """Render a single line made of (text, role, color) segments."""
        th = self.theme
        assert th is not None
        font = self._covering(font, "".join(x[0] for x in segs))
        text, fonts, colors, fields = "", [], [], []
        for s, role, col in segs:
            t, fs = resolve_fonts(self.bank, self.rng, s, font, th.prefer)
            if not t:
                continue
            if text and text.endswith(" ") and t.startswith(" "):
                t, fs = t[1:], fs[1:]
            fields.append((len(text), len(text) + len(t), role))
            text += t
            fonts += fs
            colors += [col] * len(t)
        text_s = text.strip()
        if not text_s:
            return None
        lead = len(text) - len(text.lstrip())
        if lead or len(text_s) != len(text):
            fonts = fonts[lead : lead + len(text_s)]
            colors = colors[lead : lead + len(text_s)]
            fields = [(max(0, a - lead), min(len(text_s), b - lead), r) for a, b, r in fields]
            fields = [f for f in fields if f[1] > f[0]]
            text = text_s
        truncated, full = False, None
        if max_w is not None:
            w = measure(text, fonts, style.px, style.tracking)
            if w > max_w:
                if truncate and len(text) >= 4:
                    ell = "…" if (self.chance(0.6) and self.bank.has(font, "…")) else "..."
                    ell_t, ell_f = resolve_fonts(self.bank, self.rng, ell, font, th.prefer)
                    if ell_t == ell:
                        ew = measure(ell, ell_f, style.px, style.tracking)
                        n = len(text)
                        while n > 1 and measure(text[:n], fonts[:n], style.px, style.tracking) + ew > max_w:
                            n -= 1
                        while n > 1 and text[n - 1] == " ":
                            n -= 1
                        if n >= 1 and n < len(text):
                            full = text
                            text = text[:n] + ell
                            fonts = fonts[:n] + ell_f
                            colors = colors[:n] + [colors[n - 1]] * len(ell)
                            fields = [(a, min(b, n), r) for a, b, r in fields if a < n]
                            truncated = True
                else:
                    style.px = max(7.0, style.px * max_w / w)
        style.fill = colors if len(set(colors)) > 1 else [colors[0]]
        patch = render_line(text, fonts, style)
        empty = [i for i, (ch, b) in enumerate(zip(text, patch.boxes)) if b is None and not ch.isspace()]
        if empty:  # glyph in the cmap but without ink at this size: drop it (never label invisible chars)
            keep = [i for i in range(len(text)) if i not in set(empty)]
            remap = {old_i: new_i for new_i, old_i in enumerate(keep)}
            text = "".join(text[i] for i in keep)
            fonts = [fonts[i] for i in keep]
            colors = [colors[i] for i in keep]
            fields = [(remap.get(a, a), remap.get(b - 1, b - 1) + 1, r) for a, b, r in fields if any(a <= i < b for i in keep)]
            if full is not None:
                full = "".join(c for j, c in enumerate(full) if j not in set(empty))
            if not text.strip():
                return None
            style.fill = colors if len(set(colors)) > 1 else [colors[0]]
            patch = render_line(text, fonts, style)
            self.count("empty_glyph_drop")
        fam = sorted({f.family for f in fonts if f is not None})
        sd = style.to_dict()
        sd["font"] = fam[:3]
        info = LineInfo(
            text=text,
            boxes=patch.boxes,
            kind=kind,
            track_id=track_id if track_id is not None else self.new_track(),
            px=style.px,
            style=sd,
            truncated=truncated,
            full_text=full,
            fields=fields,
        )
        for _, _, role in fields:
            self.count(f"role:{role}")
        self.count(f"kind:{kind}")
        self.count("lines")
        self.count(f"px:{_px_bin(style.px)}")
        return patch, info

    def block(
        self,
        segs: list[tuple[str, str, RGB]],
        font: FontEntry,
        style: TextStyle,
        kind: str,
        *,
        max_w: float,
        max_lines: int = 3,
        first_w: float | None = None,
        justify: bool = False,
    ) -> list[tuple[LinePatch, LineInfo]]:
        """Wrap a paragraph over up to ``max_lines`` lines sharing one block id."""
        th = self.theme
        assert th is not None
        font = self._covering(font, "".join(x[0] for x in segs))
        text, fonts, colors, roles = "", [], [], []
        for s, role, col in segs:
            t, fs = resolve_fonts(self.bank, self.rng, s, font, th.prefer)
            if not t:
                continue
            if text.endswith(" ") and t.startswith(" "):
                t, fs = t[1:], fs[1:]
            text += t
            fonts += fs
            colors += [col] * len(t)
            roles += [role] * len(t)
        text = text.rstrip()
        n0 = len(text) - len(text.lstrip())
        text, fonts, colors, roles = text[n0:], fonts[n0:], colors[n0:], roles[n0:]
        if not text:
            return []
        breaks = _wrap(text, fonts, style.px, style.tracking, max_w, first_w)
        breaks = breaks[:max_lines]
        if len(breaks) == 1:
            res = self.line([(text[a:b], roles[a] if b > a else "misc", colors[a]) for a, b in _runs(roles, colors, 0, len(text))],
                            font, style, kind, max_w=None)
            return [res] if res else []
        bid = self.new_block()
        out: list[tuple[LinePatch, LineInfo]] = []
        widths = [measure(text[a:b], fonts[a:b], style.px, style.tracking) for a, b, _ in breaks]
        target = max(widths)
        for li, (a, b, sep) in enumerate(breaks):
            st = TextStyle(**style.__dict__)
            if justify and li < len(breaks) - 1 and b - a > 1:
                st.tracking = style.tracking + (target - widths[li]) / (b - a - 1)
            segs_l = [(text[x:y], roles[x], colors[x]) for x, y in _runs(roles, colors, a, b)]
            res = self.line(segs_l, font, st, kind)
            if res is None:
                continue
            patch, info = res
            info.block_id = bid
            info.line_index = len(out)
            info.style["wrap_sep"] = breaks[li - 1][2] if li > 0 else ""
            out.append((patch, info))
        if len(out) < 2:
            for _, info in out:
                info.block_id = -1
                info.line_index = 0
        self.count("blocks")
        return out


def _px_bin(px: float) -> str:
    if px < 9:
        return "<9"
    if px <= 24:
        return "9-24"
    if px <= 40:
        return "25-40"
    return ">40"


def _runs(roles: list[str], colors: list[RGB], a: int, b: int) -> list[tuple[int, int]]:
    out, st = [], a
    for i in range(a + 1, b + 1):
        if i == b or roles[i] != roles[st] or colors[i] != colors[st]:
            out.append((st, i))
            st = i
    return out


def _wrap(
    text: str, fonts: list[FontEntry | None], px: float, tracking: float, max_w: float, first_w: float | None
) -> list[tuple[int, int, str]]:
    """Greedy line breaking. Returns (start, end, sep) per line; ``sep`` is what the break removed
    *after* this line (" " for a consumed space, "" for a CJK / hard break)."""
    from qts.synth.render import glyph_cache

    gc = glyph_cache()
    size = max(1, int(round(px)))
    adv = []
    for ch, fe in zip(text, fonts):
        f = fe or next((x for x in fonts if x is not None), None)
        adv.append((gc.get(f, size, ch).adv if f is not None else px * 0.3) + tracking)
    lines: list[tuple[int, int, str]] = []
    st = 0
    n = len(text)
    while st < n:
        lim = first_w if (not lines and first_w is not None) else max_w
        w = 0.0
        i = st
        while i < n and (w + adv[i] <= lim or i == st):
            w += adv[i]
            i += 1
        if i >= n:
            lines.append((st, n, ""))
            break
        # find a break at or before i
        brk = -1
        for j in range(i, st, -1):
            if text[j] == " ":
                brk = j
                break
            if j < n and (_is_cjk(text[j]) or _is_cjk(text[j - 1])) and text[j] not in _NO_LINE_START:
                brk = j
                break
        if brk <= st:
            brk = i  # hard break inside a long word
        if text[brk] == " ":
            end = brk
            while end > st and text[end - 1] == " ":
                end -= 1
            lines.append((st, end, " "))
            st = brk + 1
            while st < n and text[st] == " ":
                st += 1
        else:
            lines.append((st, brk, ""))
            st = brk
    return [ln for ln in lines if ln[1] > ln[0]]


# --------------------------------------------------------------------------------------------
# Theme
# --------------------------------------------------------------------------------------------
def make_theme(ctx: Ctx) -> Theme:
    rng, bank = ctx.rng, ctx.bank
    wt = ctx.chance(ctx.cfg.p_war_thunder_theme)
    pixel = ctx.chance(0.06)
    if pixel:
        pix = [e for e in bank.cjk if e.is_pixel]
        ui = ctx.pick(pix) if pix else bank.pick(rng, need_cjk=True, cats=("sans",))
    elif wt:
        ui = bank.pick(rng, need_cjk=True, cats=("sans", "condensed_sans"), exclude_pixel=True, zh=True, weights=(500, 700))
    else:
        ui = bank.pick(rng, need_cjk=ctx.chance(0.75), cats=("sans", "condensed_sans", "rounded", "mono"), exclude_pixel=True,
                       zh=True, weights=(400, 700) if ctx.chance(0.9) else None)
    title = bank.pick(rng, need_cjk=ctx.chance(0.55), cats=DISPLAY_CATS + ("sans", "rounded"), exclude_pixel=True)
    fancy = [bank.pick(rng, need_cjk=ctx.chance(0.6), cats=DISPLAY_CATS + ("rounded", "sans"), exclude_pixel=True) for _ in range(3)]
    cjk_ui = [e for e in bank.zh_good if e.category in ("sans", "rounded", "condensed_sans")] or bank.cjk_ui or bank.cjk or bank.entries
    prefer = [ctx.pick(cjk_ui)]
    lat = [e for e in bank.latin if e.category in ("sans", "condensed_sans")] or bank.latin
    if lat:
        prefer.append(ctx.pick(lat))
    kana = [e for e in bank.entries if e.kana and e.cjk_han >= 3000]
    if kana:
        prefer.append(ctx.pick(kana))
    cyr = [e for e in bank.entries if e.cyrillic]
    if cyr:
        prefer.append(ctx.pick(cyr))
    if wt:
        colors = {
            # measured on the case video: killfeed red p90 ≈ (205, 94, 100) (lighter, thicker strokes),
            # 3D plate red p90 ≈ (145, 30, 50) after blending thin strokes with a navy background
            "enemy": (int(ctx.u(228, 255)), int(ctx.u(70, 105)), int(ctx.u(70, 105))),
            "enemy_plate": (int(ctx.u(190, 245)), int(ctx.u(10, 45)), int(ctx.u(20, 55))),
            "ally": (int(ctx.u(70, 120)), int(ctx.u(120, 170)), int(ctx.u(230, 255))),
            "squad": (int(ctx.u(90, 140)), int(ctx.u(200, 240)), int(ctx.u(90, 130))),
            "self": (int(ctx.u(225, 250)), int(ctx.u(170, 205)), int(ctx.u(60, 110))),
            "neutral": (int(ctx.u(215, 245)),) * 3,
            "muted": (int(ctx.u(140, 180)),) * 3,
            "accent": (int(ctx.u(220, 255)), int(ctx.u(140, 180)), int(ctx.u(60, 100))),
        }
        effect = "none" if ctx.chance(0.7) else "shadow"
    else:
        h1 = ctx.u(0, 1)
        colors = {
            "enemy": _hsv(ctx.u(-0.03, 0.06) % 1, ctx.u(0.6, 0.95), ctx.u(0.7, 1.0)),
            "enemy_plate": _hsv(ctx.u(-0.03, 0.06) % 1, ctx.u(0.6, 0.95), ctx.u(0.55, 0.95)),
            "ally": _hsv(ctx.u(0.53, 0.68), ctx.u(0.4, 0.9), ctx.u(0.8, 1.0)),
            "squad": _hsv(ctx.u(0.25, 0.42), ctx.u(0.4, 0.85), ctx.u(0.75, 1.0)),
            "self": _hsv(ctx.u(0.1, 0.17), ctx.u(0.5, 0.9), ctx.u(0.85, 1.0)),
            "neutral": (int(ctx.u(200, 255)),) * 3,
            "muted": (int(ctx.u(120, 190)),) * 3,
            "accent": _hsv(h1, ctx.u(0.5, 1.0), ctx.u(0.8, 1.0)),
        }
        effect = str(rng.choice(["none", "shadow", "outline", "shadow+outline"], p=[0.3, 0.3, 0.28, 0.12]))
    panel = _hsv(ctx.u(0, 1), ctx.u(0, 0.4), ctx.u(0.03, 0.22))
    ss = float(ctx.pick(list(ctx.cfg.supersample_choices)))
    th = Theme(
        wt=wt, ui_font=ui, title_font=title, fancy_fonts=fancy, prefer=prefer, colors=colors,
        panel_rgb=panel, panel_alpha=ctx.u(0.45, 0.92), ui_effect=effect, supersample=ss, pixel=pixel,
    )
    log.debug("theme wt=%s ui=%s title=%s effect=%s ss=%.1f pixel=%s", wt, ui.family, title.family, effect, ss, pixel)
    return th


# --------------------------------------------------------------------------------------------
# Placement helpers
# --------------------------------------------------------------------------------------------
def text_layer(patch: LinePatch, info: LineInfo, pen_x: float, base_y: float, align: str = "left") -> Layer:
    ib = patch.ink_box()
    if ib is None:
        x = pen_x - patch.pen0
    else:
        w = ib[2] - ib[0]
        if align == "center":
            x = pen_x - (ib[0] + w / 2)
        elif align == "right":
            x = pen_x - ib[2]
        else:
            x = pen_x - patch.pen0
    # integer offsets: static UI text stays on the pixel grid (no resampling blur)
    return Layer(rgba=patch.rgba, ink=patch.ink, x=float(round(x)), y=float(round(base_y - patch.baseline)), line=info)


def ink_width(patch: LinePatch) -> float:
    ib = patch.ink_box()
    return 0.0 if ib is None else ib[2] - ib[0]


def _static(ctx: Ctx, x: float, y: float) -> Motion:
    return Motion(pos0=(float(round(x)), float(round(y))), kind="static", integer_pos=True)


def _maybe_fade(ctx: Ctx, m: Motion, p: float = 0.15) -> None:
    if ctx.chance(p):
        if ctx.chance(0.5):
            a0 = ctx.u(-6, 4)
            m.fade = (a0, a0 + ctx.u(2, 8), 1e9, 1e9)
        else:
            b0 = ctx.u(-2, 8)
            m.fade = (-1e9, -1e9, b0, b0 + ctx.u(2, 10))
        m.kind = "anim" if m.kind == "static" else m.kind


# --------------------------------------------------------------------------------------------
# Game UI builders
# --------------------------------------------------------------------------------------------
def nameplates(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    n = int(ctx.rng.integers(2, 7)) if th.wt else int(ctx.rng.integers(1, 5))
    out: list[Element] = []
    cluster = (ctx.u(0.2 * W, 0.8 * W), ctx.u(0.2 * H, 0.7 * H)) if ctx.chance(0.45) else None
    base_px = ctx.u(10.5, 13.5) if th.wt else ctx.logu(9, 18)
    for _ in range(n):
        team = ctx.pick(["enemy", "enemy", "ally", "squad"]) if th.wt else ctx.pick(["enemy", "ally", "squad", "neutral"])
        col = th.colors["enemy_plate"] if team == "enemy" else th.colors[team]
        px = th.ui_font.native_px or base_px * ctx.u(0.92, 1.08)
        px = ctx.snap_px(th.ui_font, px)
        eff = th.ui_effect if not th.wt else ("none" if ctx.chance(0.75) else "shadow")
        layers: list[Layer] = []
        y = 0.0
        name = ctx.name()
        res = ctx.line([(name, "name", col)], th.ui_font, ctx.text_style(px, col, effect=eff), "nameplate")
        if res is None:
            continue
        p, info = res
        L = text_layer(p, info, 0.0, y, "center")
        layers.append(L)
        if ctx.chance(0.6):  # icon prefix (squad / platform icon), drawn as graphics
            ic = icon_patch(ctx.rng, int(px * 0.9), col)
            layers.append(Layer(rgba=ic, x=L.x + (p.boxes[0][0] if p.boxes and p.boxes[0] else 0) - ic.shape[1] - px * 0.25,
                                y=y - px * 0.8))
        lh = px * ctx.u(1.2, 1.45)
        y += lh
        if ctx.chance(0.85):
            second = ctx.src.vehicle(ctx.rng) if ctx.chance(0.75) else ctx.src.number(ctx.rng)
            res = ctx.line([(second, "vehicle", col)], th.ui_font, ctx.text_style(px, col, effect=eff), "nameplate")
            if res:
                layers.append(text_layer(*res, 0.0, y, "center"))
                y += lh
        if ctx.chance(0.5):
            layers.append(Layer(rgba=icon_patch(ctx.rng, max(4, int(px * 0.5)), col, "diamond"), x=-px * 0.25, y=y - px * 0.6))
            y += lh * 0.8
            if ctx.chance(0.7):
                d = f"{ctx.u(0.3, 9.9):.2f} km" if ctx.chance(0.8) else f"{int(ctx.u(50, 3000))} m"
                res = ctx.line([(d, "number", col)], th.ui_font, ctx.text_style(px, col, effect=eff), "nameplate")
                if res:
                    layers.append(text_layer(*res, 0.0, y + lh * 0.6, "center"))
        if cluster is not None and ctx.chance(0.8):
            x0 = cluster[0] + ctx.rng.normal(0, 45)
            y0 = cluster[1] + ctx.rng.normal(0, 30)
        else:
            x0 = ctx.u(-0.03 * W, 1.03 * W)
            y0 = ctx.u(0.08 * H, 0.85 * H)
        fast = ctx.chance(0.15)
        m = Motion(
            pos0=(x0, y0),
            vel=(float(ctx.rng.normal(0, 6 if fast else 1.2)), float(ctx.rng.normal(0, 3 if fast else 0.7))),
            acc=(float(ctx.rng.normal(0, 0.05)), float(ctx.rng.normal(0, 0.03))),
            wobble=(ctx.u(0, 1.5), ctx.u(0.2, 1.0), ctx.u(0, 6.28)),
            scale_rate=float(ctx.rng.normal(0, 0.006)),
            shutter=ctx.u(0.2, 0.8),
            kind="drift",
        )
        _maybe_fade(ctx, m, 0.08)
        out.append(Element("nameplate", layers, m, z=ctx.u(0, 1)))
    return out


def killfeed(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.snap_px(th.ui_font, ctx.u(10.0, 12.5) if th.wt else ctx.logu(9, 16))
    corner = ctx.pick(["br", "br", "tr", "tl", "bl"])
    max_w = ctx.u(260, 420) * px / 11
    rows = int(ctx.rng.integers(2, 6))
    row_h = px * ctx.u(1.3, 1.7)
    right = corner in ("br", "tr")
    layers: list[Layer] = []
    y = 0.0
    fmt = "wt" if th.wt else ctx.pick(["wt", "verb", "icon"])
    eff = th.ui_effect
    for r in range(rows):
        t1 = ctx.pick(["enemy", "ally", "squad", "self"])
        t2 = ctx.pick(["enemy", "ally", "squad"])
        c1, c2 = th.colors[t1], th.colors[t2]
        k1, k2 = ctx.name(), ctx.name()
        v1, v2 = ctx.src.vehicle(ctx.rng), ctx.src.vehicle(ctx.rng)
        icon_sz = int(px * 1.0)
        if fmt == "verb":
            verb = ctx.pick(["击毁了", "击杀了", "淘汰了", "摧毁了", "killed", "destroyed", "knocked out"])
            segs = [(k1, "name", c1), (f" {verb} ", "ui", th.colors["neutral"]), (k2, "name", c2)]
            res = ctx.line(segs, th.ui_font, ctx.text_style(px, c1, effect=eff), "killfeed")
            if res is None:
                continue
            p, info = res
            layers.append(text_layer(p, info, 0.0, y, "right" if right else "left"))
            y += row_h
            continue
        parts = [[(k1, "name", c1), (f" ({v1})", "vehicle", c1)], [(k2, "name", c2), (f" ({v2})", "vehicle", c2)]]
        # measure the two halves, wrap the second when too long (like the case video)
        ps = parts
        gap = px * 0.5 + icon_sz
        res1 = ctx.line(ps[0], th.ui_font, ctx.text_style(px, c1, effect=eff), "killfeed")
        if res1 is None:
            continue
        w1 = ink_width(res1[0])
        rem = max_w - w1 - gap
        style2 = ctx.text_style(px, c2, effect=eff)
        rem = max(rem, px * 4)
        blk = ctx.block(ps[1], th.ui_font, style2, "killfeed", max_w=max_w, max_lines=2, first_w=rem)
        if not blk:
            continue
        w2 = ink_width(blk[0][0])
        total = w1 + gap + w2
        x_start = -total if right else 0.0
        layers.append(text_layer(*res1, x_start, y, "left"))
        if ctx.chance(0.6):
            ic = icon_patch(ctx.rng, int(px * 0.85), c1, "pad")
            layers.append(Layer(rgba=ic, x=x_start - ic.shape[1] - px * 0.3, y=y - px * 0.8))
        wic = icon_patch(ctx.rng, icon_sz, th.colors["accent"], ctx.pick(["arrow", "bar", "plane", "star"]))
        layers.append(Layer(rgba=wic, x=x_start + w1 + px * 0.25, y=y - px * 0.8))
        layers.append(text_layer(*blk[0], x_start + w1 + gap, y, "left"))
        for extra in blk[1:]:
            y += row_h
            layers.append(text_layer(*extra, 0.0, y, "right" if right else "left"))
        y += row_h
    if not layers:
        return []
    def where() -> tuple[float, float]:
        c = corner if ctx.chance(0.7) else ctx.pick(["br", "tr", "tl", "bl"])
        if c == "br":
            return W - ctx.u(8, 30), H - ctx.u(15, 60) - y
        if c == "tr":
            return W - ctx.u(8, 30), ctx.u(40, 260)
        if c == "tl":
            return ctx.u(8, 30) + (max_w if right else 0), ctx.u(40, 260)
        return ctx.u(8, 30) + (max_w if right else 0), H - ctx.u(60, 200) - y

    pos = ctx.spot(layers, where)
    if pos is None:
        return []
    ax, ay = pos
    if ctx.chance(0.35):  # row backgrounds
        for L in [L for L in layers if L.line is not None]:
            pw, ph = L.rgba.shape[1], L.rgba.shape[0]
            layers.insert(0, Layer(rgba=panel_patch(pw + 8, int(row_h), th.panel_rgb, th.panel_alpha * 0.6), x=L.x - 4,
                                   y=L.y + ph / 2 - row_h / 2))
    m = _static(ctx, ax, ay)
    if ctx.chance(0.25):  # rows pushed up by a new entry
        t0 = ctx.u(-4, 6)
        m.fling_y = Tween(0.0, -row_h, t0, t0 + ctx.u(3, 8), "out_cubic")
        m.kind, m.integer_pos, m.shutter = "scroll", False, 0.5
    _maybe_fade(ctx, m, 0.1)
    return [Element("killfeed", layers, m, z=5.0)]


def chat(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    H = ctx.H
    px = ctx.snap_px(th.ui_font, ctx.logu(10, 17))
    max_w = ctx.u(240, 480) * px / 13
    n = int(ctx.rng.integers(2, 7))
    lh = px * ctx.u(1.25, 1.5)
    layers: list[Layer] = []
    y = 0.0
    chans = ["[全部]", "[队伍]", "[小队]", "[系统]", "[All]", "[Team]", "[世界]", ""]
    for _ in range(n):
        team = ctx.pick(["ally", "enemy", "squad", "self", "neutral"])
        segs: list[tuple[str, str, RGB]] = []
        ch = ctx.pick(chans)
        if ch and ctx.chance(0.5):
            segs.append((ch + " ", "ui", th.colors["muted"]))
        segs.append((ctx.name(), "name", th.colors[team]))
        segs.append((ctx.pick([": ", "：", " > ", ": "]), "sep", th.colors["neutral"]))
        lang = str(ctx.rng.choice(["zh", "en", "ja", "ru"], p=[0.65, 0.2, 0.08, 0.07]))
        msg = ctx.src.sentence(ctx.rng, lang, int(ctx.u(6, 60))) if ctx.chance(0.6) else ctx.src.zh_phrase(ctx.rng, 20)
        segs.append((msg, "sentence", th.colors["neutral"]))
        blk = ctx.block(segs, th.ui_font, ctx.text_style(px, th.colors["neutral"]), "chat", max_w=max_w, max_lines=3)
        for p, info in blk:
            layers.append(text_layer(p, info, 0.0, y, "left"))
            y += lh
        y += px * ctx.u(0, 0.4)
    if not layers:
        return []
    if ctx.chance(0.5):
        wmax = max(L.x + L.rgba.shape[1] for L in layers)
        layers.insert(0, Layer(rgba=panel_patch(wmax + 16, y + 10, th.panel_rgb, th.panel_alpha * ctx.u(0.5, 1.0),
                                                radius=int(ctx.u(0, 8))), x=-8, y=-px - 4))
    pos = ctx.spot(layers, lambda: (ctx.u(10, 60), ctx.u(0.3 * H, max(0.31 * H, H - y - 30))))
    if pos is None:
        return []
    m = _static(ctx, *pos)
    if ctx.chance(0.2):
        t0 = ctx.u(-4, 6)
        m.fling_y = Tween(0.0, -lh, t0, t0 + ctx.u(2, 6), "out_cubic")
        m.kind, m.integer_pos = "scroll", False
    _maybe_fade(ctx, m, 0.15)
    return [Element("chat", layers, m, z=4.0)]


def card(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    cw = ctx.u(260, 460)
    layers: list[Layer] = []
    px_t = ctx.logu(10, 14)
    title = ctx.src.ui_string(ctx.rng, 16) if ctx.chance(0.6) else ctx.src.zh_phrase(ctx.rng, 12)
    res_t = ctx.line([(title, "ui", th.colors["neutral"])], th.ui_font, ctx.text_style(px_t, th.colors["neutral"], effect="none"), "card")
    px_n = ctx.logu(14, 28)
    nm = ctx.name() if ctx.chance(0.7) else ctx.src.title(ctx.rng, 14)
    res_n = ctx.line([(nm, "name" if ctx.chance(0.7) else "title", (240, 240, 240))], th.ui_font,
                     ctx.text_style(px_n, (240, 240, 240), effect=ctx.pick(["none", "shadow"])), "card",
                     max_w=cw * 0.75, truncate=ctx.chance(0.4))
    det: list[tuple[LinePatch, LineInfo]] = []
    px_d = ctx.logu(10, 14)
    for _ in range(int(ctx.rng.integers(1, 5))):
        r = ctx.rng.random()
        if r < 0.35:
            segs = [(ctx.src.vehicle(ctx.rng), "vehicle", th.colors["neutral"])]
        elif r < 0.7:
            segs = [(ctx.src.zh_phrase(ctx.rng, 6), "ui", th.colors["muted"]), (ctx.pick([": ", "："]), "sep", th.colors["muted"]),
                    (ctx.src.number(ctx.rng), "number", th.colors["neutral"])]
        else:
            segs = [(ctx.src.ui_string(ctx.rng, 14), "ui", th.colors["accent"])]
        rr = ctx.line(segs, th.ui_font, ctx.text_style(px_d, th.colors["neutral"], effect="none"), "card")
        if rr:
            det.append(rr)
    head_h = px_t * 1.8
    name_h = px_n * 2.4
    body_h = len(det) * px_d * 1.6 + px_d
    ch = head_h + name_h + body_h
    layers.append(Layer(rgba=panel_patch(cw, ch, th.panel_rgb, ctx.u(0.75, 0.97), border=(110, 120, 130),
                                         border_w=int(ctx.chance(0.6))), x=0, y=0))
    layers.append(Layer(rgba=panel_patch(cw - 2, name_h, _hsv(ctx.u(0, 1), 0.4, 0.25), 0.9,
                                         gradient=(_hsv(ctx.u(0, 1), 0.3, 0.3), _hsv(ctx.u(0, 1), 0.3, 0.12))), x=1, y=head_h))
    av = blob_patch(ctx.rng, int(name_h * 0.8), int(name_h * 0.8), _hsv(ctx.u(0, 1), 0.4, 0.7), 1.0, soft=0.0)
    layers.append(Layer(rgba=av, x=8, y=head_h + name_h * 0.1))
    if res_t:
        layers.append(Layer(rgba=icon_patch(ctx.rng, int(px_t * 1.2), (220, 220, 220), "ring"), x=8, y=head_h / 2 - px_t * 0.6))
        layers.append(text_layer(*res_t, 8 + px_t * 1.6, head_h / 2 + px_t * 0.4, "left"))
    if res_n:
        layers.append(text_layer(*res_n, name_h * 0.8 + 20, head_h + name_h / 2 + px_n * 0.38, "left"))
    y = head_h + name_h + px_d * 1.5
    for rr in det:
        layers.append(text_layer(*rr, cw * ctx.u(0.35, 0.55), y, "left"))
        y += px_d * 1.6
    pos = ctx.spot(layers, lambda: (ctx.u(0.05 * W, max(0.06 * W, 0.95 * W - cw)), ctx.u(10, max(20, H * 0.6 - ch))))
    if pos is None:
        return []
    m = _static(ctx, *pos)
    if ctx.chance(0.3):
        t0 = ctx.u(-6, 3)
        m.fling_y = Tween(-ctx.u(20, 80), 0.0, t0, t0 + ctx.u(3, 8), "out_cubic")
        m.fade = (t0, t0 + ctx.u(2, 5), 1e9, 1e9)
        m.kind, m.integer_pos = "anim", False
    return [Element("card", layers, m, z=6.0)]


def scoreboard(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.snap_px(th.ui_font, ctx.logu(10, 15))
    n = int(ctx.rng.integers(4, 11))
    ncol = int(ctx.rng.integers(1, 4))
    name_w = ctx.u(110, 200) * px / 12
    col_w = px * ctx.u(3.5, 5.5)
    tw = px * 2.5 + name_w + ncol * col_w + 20
    rh = px * ctx.u(1.5, 2.0)
    layers: list[Layer] = []
    layers.append(Layer(rgba=panel_patch(tw, rh * (n + 1.5), th.panel_rgb, th.panel_alpha), x=0, y=0))
    heads = [ctx.src.ui_string(ctx.rng, 6) for _ in range(ncol)]
    y = rh
    hdr = [("#", 8.0)] + [(ctx.pick(["玩家", "名称", "Player", "Name"]), px * 2.5)] + [
        (h, px * 2.5 + name_w + i * col_w) for i, h in enumerate(heads)]
    for txt, x in hdr:
        rr = ctx.line([(txt, "ui", th.colors["muted"])], th.ui_font, ctx.text_style(px * 0.95, th.colors["muted"], effect="none"), "scoreboard",
                      max_w=col_w * 0.95 if x > px * 3 + name_w - 1 else None)
        if rr:
            layers.append(text_layer(*rr, x, y, "left"))
    stripe = _hsv(ctx.u(0, 1), 0.2, 0.3)
    hl = int(ctx.rng.integers(n))
    names_here: list[str] = []
    for r in range(n):
        y += rh
        if r % 2 == 0 or r == hl:
            layers.append(Layer(rgba=panel_patch(tw - 4, rh, th.colors["self"] if r == hl else stripe, 0.25 if r == hl else 0.18),
                                x=2, y=y - rh * 0.72))
        team = "self" if r == hl else ctx.pick(["ally", "enemy", "neutral"])
        col = th.colors[team]
        nm = ctx.name()
        if names_here and ctx.chance(ctx.cfg.p_near_duplicate * 0.3):
            v = ctx.variant(ctx.pick(names_here))
            if v:
                nm = v
        names_here.append(nm)
        cells = [(str(r + 1), "number", 8.0)]
        rr = ctx.line([(nm, "name", col)], th.ui_font, ctx.text_style(px, col), "scoreboard", max_w=name_w, truncate=True)
        if rr:
            layers.append(text_layer(*rr, px * 2.5, y, "left"))
        for i in range(ncol):
            cells.append((str(int(ctx.logu(1, 20000))) if ctx.chance(0.8) else ctx.src.number(ctx.rng), "number", px * 2.5 + name_w + i * col_w))
        for txt, role, x in cells:
            rr = ctx.line([(txt, role, th.colors["neutral"])], th.ui_font, ctx.text_style(px, th.colors["neutral"]), "scoreboard",
                          max_w=col_w * 0.95)
            if rr:
                layers.append(text_layer(*rr, x, y, "left"))
    pos = ctx.spot(layers, lambda: ((W - tw) / 2 + ctx.u(-0.2 * W, 0.2 * W), ctx.u(10, max(20, H - rh * (n + 2) - 10))))
    if pos is None:
        return []
    m = _static(ctx, *pos)
    _maybe_fade(ctx, m, 0.1)
    return [Element("scoreboard", layers, m, z=7.0)]


def hud(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.snap_px(th.ui_font, ctx.logu(10, 16))
    n = int(ctx.rng.integers(2, 6))
    lh = px * ctx.u(1.25, 1.6)
    col2 = px * ctx.u(5, 9)
    layers: list[Layer] = []
    y = 0.0
    changing = ctx.chance(0.5)
    keys = []
    for _ in range(n):
        key = ctx.src.zh_phrase(ctx.rng, 6) if ctx.chance(0.65) else ctx.src.ui_string(ctx.rng, 12)
        kc = th.colors["neutral"] if ctx.chance(0.7) else th.colors["muted"]
        keys.append(ctx.line([(key, "ui", kc)], th.ui_font, ctx.text_style(px, kc), "hud"))
    col2 = max([col2] + [ink_width(k[0]) + px * ctx.u(1.0, 3.0) for k in keys if k])
    for rr in keys:
        if rr:
            layers.append(text_layer(*rr, 0.0, y, "left"))
        vc = th.colors["neutral"] if ctx.chance(0.7) else th.colors["enemy"]
        if changing and ctx.chance(0.6):
            # value changes over time: same track, one layer per value
            tid = ctx.new_track()
            v = ctx.u(10, 900)
            dv = ctx.rng.normal(0, 4)
            unit = ctx.pick(["km/h", "米", "m", "%", ""])
            edges = sorted(ctx.u(-2, 12) for _ in range(int(ctx.rng.integers(1, 4))))
            bounds = [-1e9] + edges + [1e9]
            for a, b in zip(bounds, bounds[1:]):
                val = f"{int(v)} {unit}".strip()
                v += dv * max(1.0, min(5.0, b - a if b < 1e8 else 3))
                rr = ctx.line([(val, "number", vc)], th.ui_font, ctx.text_style(px, vc), "hud", track_id=tid)
                if rr:
                    L = text_layer(*rr, col2, y, "left")
                    L.t_range = (a, b)
                    layers.append(L)
        else:
            rr = ctx.line([(ctx.src.number(ctx.rng), "number", vc)], th.ui_font, ctx.text_style(px, vc), "hud")
            if rr:
                layers.append(text_layer(*rr, col2, y, "left"))
        y += lh
    def where() -> tuple[float, float]:
        corner = ctx.pick(["tl", "tl", "bl", "tr", "ml"])
        x0 = ctx.u(10, 60) if corner != "tr" else W - col2 - px * 8
        y0 = {"tl": ctx.u(20, 60), "bl": H - y - ctx.u(30, 90), "tr": ctx.u(150, 300), "ml": ctx.u(0.3 * H, 0.55 * H)}[corner]
        return x0, y0

    pos = ctx.spot(layers, where)
    if pos is None:
        return []
    return [Element("hud", layers, _static(ctx, *pos), z=3.0)]


def toast(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.logu(12, 22)
    lang = str(ctx.rng.choice(["zh", "en", "ja"], p=[0.75, 0.18, 0.07]))
    msg = ctx.src.sentence(ctx.rng, lang, int(ctx.u(6, 40))) if ctx.chance(0.5) else ctx.src.ui_string(ctx.rng, 24)
    col = th.colors["neutral"] if ctx.chance(0.7) else th.colors["accent"]
    blk = ctx.block([(msg, "sentence", col)], th.ui_font, ctx.text_style(px, col, effect=ctx.pick(["shadow", "none", "outline"])),
                    "toast", max_w=ctx.u(300, 800), max_lines=2)
    if not blk:
        return []
    layers: list[Layer] = []
    lh = px * 1.4
    wmax = max(ink_width(p) for p, _ in blk)
    if ctx.chance(0.6):
        layers.append(Layer(rgba=panel_patch(wmax + px * 3, lh * len(blk) + px, th.panel_rgb, th.panel_alpha,
                                             horizontal_fade=ctx.chance(0.5)), x=-(wmax + px * 3) / 2, y=-px * 1.3))
    for i, (p, info) in enumerate(blk):
        layers.append(text_layer(p, info, 0.0, i * lh, "center"))
    pos = ctx.spot(layers, lambda: (W / 2 + ctx.u(-80, 80), ctx.pick([ctx.u(90, 200), ctx.u(0.55 * H, 0.85 * H)])))
    if pos is None:
        return []
    m = _static(ctx, *pos)
    _maybe_fade(ctx, m, 0.35)
    return [Element("toast", layers, m, z=6.5)]


def menu(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.logu(12, 24)
    n = int(ctx.rng.integers(3, 8))
    lh = px * ctx.u(1.6, 2.4)
    layers: list[Layer] = []
    hl = int(ctx.rng.integers(n))
    align = ctx.pick(["left", "center"])
    items: list[str] = []
    for i in range(n):
        it = ctx.src.ui_string(ctx.rng, 14) if ctx.chance(0.6) else ctx.src.zh_phrase(ctx.rng, 8)
        if items and ctx.chance(ctx.cfg.p_near_duplicate * 0.25):
            v = ctx.variant(ctx.pick(items))
            it = v or it
        items.append(it)
        col = th.colors["accent"] if i == hl else th.colors["neutral"]
        rr = ctx.line([(it, "ui", col)], th.title_font if ctx.chance(0.3) else th.ui_font, ctx.text_style(px, col), "menu",
                      max_w=px * 14, truncate=ctx.chance(0.3))
        if not rr:
            continue
        if i == hl:
            wpan = ink_width(rr[0]) + px * 2
            layers.append(Layer(rgba=panel_patch(wpan, lh * 0.9, th.colors["accent"], 0.25, radius=int(px * 0.3)),
                                x=(-wpan / 2 if align == "center" else -px), y=i * lh - px * 1.15))
        layers.append(text_layer(*rr, 0.0, i * lh, align))
    pos = ctx.spot(layers, lambda: (ctx.u(60, 0.3 * W) if align == "left" else ctx.u(0.3 * W, 0.7 * W), ctx.u(60, max(70, H - n * lh - 40))))
    if pos is None:
        return []
    return [Element("menu", layers, _static(ctx, *pos), z=5.5)]


def tiny(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    out: list[Element] = []
    for _ in range(int(ctx.rng.integers(1, 6))):
        px = ctx.u(7.0, 9.5)
        r = ctx.rng.random()
        if r < 0.4:
            txt = f"{ctx.pick(['FPS', 'Ping', 'PL', 'MS', 'CPU', 'GPU'])}: {int(ctx.u(0, 400))}"
        elif r < 0.6:
            txt = f"v{int(ctx.u(0, 3))}.{int(ctx.u(0, 99))}.{int(ctx.u(0, 9999))}"
        elif r < 0.75:
            txt = f"X: {int(ctx.u(-9999, 9999))} Y: {int(ctx.u(-9999, 9999))}"
        else:
            txt = "".join(s.text for s in ctx.src.any_text(ctx.rng, 14))
        col = th.colors["muted"] if ctx.chance(0.6) else th.colors["neutral"]
        rr = ctx.line([(txt, "number" if r < 0.75 else "misc", col)], th.ui_font, ctx.text_style(px, col, effect="none", ss=1.0), "tiny")
        if rr:
            out.append(Element("tiny", [text_layer(*rr, 0, 0)], _static(ctx, ctx.u(2, W - 80), ctx.u(10, H - 2)), z=2.0))
    return out


def watermark(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.logu(14, 30)
    txt = ctx.src.player_name(ctx.rng) if ctx.chance(0.5) else ctx.src.title(ctx.rng, 10)
    font = th.title_font if ctx.chance(0.5) else th.ui_font
    rr = ctx.line([(txt, "name" if ctx.chance(0.5) else "title", (245, 245, 245))], font,
                  ctx.text_style(px, (245, 245, 245), effect=ctx.pick(["shadow", "outline", "none"]), alpha=ctx.u(0.45, 0.9)),
                  "watermark")
    if not rr:
        return []
    layers = [text_layer(*rr, 0, 0, "right")]
    if ctx.chance(0.5):
        layers.append(Layer(rgba=icon_patch(ctx.rng, int(px * 1.4), (240, 240, 240), "square") * ctx.u(0.5, 0.9), x=px * 0.4, y=-px * 1.1))
    corner = ctx.pick(["tr", "tl", "br", "bl"])
    x0 = W - ctx.u(20, 130) if corner in ("tr", "br") else ctx.u(30, 120) + ink_width(rr[0])
    y0 = ctx.u(30, 80) if corner in ("tr", "tl") else H - ctx.u(20, 60)
    return [Element("watermark", layers, _static(ctx, x0, y0), z=20.0)]


def danmaku(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    out: list[Element] = []
    n = int(ctx.rng.integers(3, 10))
    px0 = ctx.u(18, 30)
    font = ctx.bank.pick(ctx.rng, need_cjk=True, cats=("sans", "rounded"), exclude_pixel=True)
    lines_here: list[str] = []
    for _ in range(n):
        txt = ctx.src.zh_phrase(ctx.rng, 22) if ctx.chance(0.75) else ctx.src.sentence(ctx.rng, "zh", 22)
        if lines_here and ctx.chance(ctx.cfg.p_near_duplicate * 0.4):
            txt = ctx.variant(ctx.pick(lines_here)) or txt
        if lines_here and ctx.chance(0.15):
            txt = ctx.pick(lines_here)  # same comment twice
        lines_here.append(txt)
        col = (255, 255, 255) if ctx.chance(0.7) else _hsv(ctx.u(0, 1), ctx.u(0.5, 1), 1.0)
        st = ctx.text_style(px0 * ctx.u(0.9, 1.1), col, effect="outline", alpha=ctx.u(0.7, 1.0), ss=1.0)
        st.stroke = ctx.u(0.6, 1.3)
        rr = ctx.line([(txt, "sentence", col)], font, st, "danmaku")
        if not rr:
            continue
        lane = int(ctx.rng.integers(0, max(1, int(H * 0.6 / (px0 * 1.4)))))
        x0 = ctx.u(-0.2 * W, 1.1 * W)
        m = Motion(pos0=(x0, 30 + lane * px0 * 1.4 + px0), vel=(-ctx.u(2, 9), 0.0), shutter=ctx.u(0.3, 0.9), kind="scroll")
        out.append(Element("danmaku", [text_layer(*rr, 0, 0)], m, z=15.0 + ctx.u(0, 1)))
    return out


def scatter(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    out: list[Element] = []
    for _ in range(int(ctx.rng.integers(1, 5))):
        r = ctx.rng.random()
        px = ctx.logu(9, 24) if r < 0.7 else (ctx.logu(7.5, 9) if r < 0.82 else ctx.logu(24, 72))
        font = ctx.bank.pick(ctx.rng, exclude_pixel=ctx.chance(0.9), weights=(350, 900) if px < 16 else None)
        segs = ctx.src.any_text(ctx.rng, int(ctx.u(4, 24)))
        col = _hsv(ctx.u(0, 1), ctx.u(0, 1), ctx.u(0.5, 1.0)) if ctx.chance(0.6) else ((250,) * 3 if ctx.chance(0.7) else (20, 20, 20))
        x0, y0 = ctx.u(0, W), ctx.u(0, H)
        if ctx.chance(ctx.cfg.p_low_contrast):
            bgc = ctx.bg_color(x0, y0) * 255
            d = ctx.u(25, 60) * (1 if bgc.mean() < 128 else -1)
            col = tuple(int(np.clip(v + d, 0, 255)) for v in bgc)  # type: ignore[assignment]
        eff = str(ctx.rng.choice(["none", "shadow", "outline", "shadow+outline", "glow"], p=[0.35, 0.2, 0.25, 0.1, 0.1]))
        tracking = 0.0 if ctx.chance(0.8) else px * ctx.u(-0.05, 0.8)
        st = ctx.text_style(px, col, effect=eff, alpha=ctx.u(0.6, 1.0) if ctx.chance(0.2) else 1.0, tracking=tracking)
        if ctx.chance(0.12):
            st.shear = ctx.u(-0.3, 0.3)
        if ctx.chance(0.1):
            st.bold = ctx.u(0.3, 1.0)
        if ctx.chance(0.15):
            st.gradient = (_hsv(ctx.u(0, 1), 0.6, 1.0), _hsv(ctx.u(0, 1), 0.8, 0.7))
        rr = ctx.line([(s.text, s.role, col) for s in segs], font, st, "generic")
        if not rr:
            continue
        layers = [text_layer(*rr, 0, 0, "center")]
        if ctx.chance(0.15):
            wp = ink_width(rr[0]) + px
            layers.insert(0, Layer(rgba=panel_patch(wp, px * 1.6, _hsv(ctx.u(0, 1), ctx.u(0, 1), ctx.u(0, 1)), ctx.u(0.4, 1.0),
                                                    radius=int(px * 0.3)), x=-wp / 2, y=-px * 1.15))
        m = Motion(pos0=(x0, y0), kind="static")
        rr2 = ctx.rng.random()
        if rr2 < 0.3:
            m.theta0 = float(ctx.rng.normal(0, 0.35))
        elif rr2 < 0.38:
            m.theta0 = ctx.u(-math.pi, math.pi)
        if ctx.chance(0.15):
            m.flip_axis = ctx.pick(["x", "y"])
            m.phi0 = ctx.u(-0.7, 0.7)
            m.focal = ctx.u(400, 1500)
        if ctx.chance(0.35):
            m.vel = (float(ctx.rng.normal(0, 2)), float(ctx.rng.normal(0, 1)))
            m.kind = "drift"
        if m.kind == "static" and m.theta0 == 0 and m.flip_axis is None:
            m.integer_pos = True
        _maybe_fade(ctx, m, 0.1)
        out.append(Element("generic", layers, m, z=ctx.u(1, 10)))
    return out


def banner(ctx: Ctx) -> list[Element]:
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.logu(36, 80)
    txt = ctx.src.ui_string(ctx.rng, 10) if ctx.chance(0.6) else ctx.src.title(ctx.rng, 8)
    font = ctx.pick(th.fancy_fonts + [th.title_font])
    col = _hsv(ctx.u(0, 1), ctx.u(0, 0.8), 1.0)
    st = ctx.text_style(px, col, effect=ctx.pick(["outline", "shadow+outline", "glow", "shadow"]), ss=1.0)
    if ctx.chance(0.5):
        st.gradient = (_hsv(ctx.u(0, 1), 0.3, 1.0), _hsv(ctx.u(0, 1), 0.9, 0.8))
    rr = ctx.line([(txt, "title", col)], font, st, "banner", max_w=W * 0.9)
    if not rr:
        return []
    layers = [text_layer(*rr, 0, px * 0.35, "center")]
    m = Motion(pos0=(W / 2 + ctx.u(-100, 100), ctx.u(0.25 * H, 0.6 * H)), kind="anim", shutter=0.5)
    t0 = ctx.u(-8, 2)
    m.scale_tween = Tween(ctx.u(0.2, 2.5), 1.0, t0, t0 + ctx.u(3, 10), ctx.pick(["out_back", "out_elastic", "out_cubic"]))
    m.fade = (t0, t0 + ctx.u(1, 4), 1e9, 1e9) if ctx.chance(0.6) else None
    return [Element("banner", layers, m, z=18.0)]


# --------------------------------------------------------------------------------------------
# Subtitle / animation builders
# --------------------------------------------------------------------------------------------
def _sub_text(ctx: Ctx, max_len: int) -> tuple[str, str]:
    lang = str(ctx.rng.choice(["zh", "en", "ja", "ru"], p=[0.55, 0.3, 0.1, 0.05]))
    if ctx.chance(0.75):
        return ctx.src.sentence(ctx.rng, lang, max_len), lang
    return (ctx.src.zh_phrase(ctx.rng, min(max_len, 14)) if lang == "zh" else ctx.src.title(ctx.rng, min(max_len, 24))), lang


def subtitle(ctx: Ctx) -> list[Element]:
    """Video/game subtitles: bottom center, outline/shadow/bar, 1–3 lines, static or fading."""
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    big = ctx.chance(0.6)
    px = ctx.logu(28, 64) if big else ctx.logu(16, 28)
    txt, lang = _sub_text(ctx, int(ctx.u(12, 64)))
    font = ctx.pick(th.fancy_fonts) if ctx.chance(0.35) else ctx.bank.pick(ctx.rng, need_cjk=lang in ("zh", "ja"), cats=("sans", "rounded"),
                                                                            exclude_pixel=True)
    col = (255, 255, 255) if ctx.chance(0.7) else _hsv(ctx.u(0.1, 0.18), ctx.u(0.3, 0.9), 1.0)
    eff = ctx.pick(["outline", "shadow", "shadow+outline", "bar"])
    st = ctx.text_style(px, col, effect="none" if eff == "bar" else eff, ss=1.0)
    blk = ctx.block([(txt, "sentence", col)], font, st, "subtitle", max_w=W * ctx.u(0.35, 0.85), max_lines=3)
    if not blk:
        return []
    lh = px * ctx.u(1.2, 1.45)
    layers: list[Layer] = []
    if ctx.chance(0.4):  # bilingual subtitle: a second, smaller paragraph in another language below
        lang2 = "en" if lang != "en" else str(ctx.rng.choice(["zh", "ja"]))
        txt2 = ctx.src.sentence(ctx.rng, lang2, int(ctx.u(10, 64)))
        f2 = ctx.bank.pick(ctx.rng, need_cjk=lang2 in ("zh", "ja"), cats=("sans", "rounded"), exclude_pixel=True)
        st2 = ctx.text_style(px * ctx.u(0.55, 0.8), col if ctx.chance(0.6) else (230, 230, 230), effect="none" if eff == "bar" else eff, ss=1.0)
        blk2 = ctx.block([(txt2, "sentence", st2.fill[0])], f2, st2, "subtitle", max_w=W * ctx.u(0.4, 0.85), max_lines=2)
        lh2 = st2.px * 1.3
        for j, (p2, info2) in enumerate(blk2):
            layers.append(text_layer(p2, info2, 0.0, (j + 1) * lh2 + px * 0.15, "center"))
    n = len(blk)
    if eff == "bar":
        wmax = max(ink_width(p) for p, _ in blk)
        layers.append(Layer(rgba=panel_patch(wmax + px, lh * n + px * 0.4, (0, 0, 0), ctx.u(0.4, 0.8)), x=-(wmax + px) / 2, y=-lh * (n - 1) - px * 1.1))
    for i, (p, info) in enumerate(blk):
        layers.append(text_layer(p, info, 0.0, -(n - 1 - i) * lh, "center"))
    pos = ctx.spot(layers, lambda: (W / 2 + ctx.u(-30, 30), H - ctx.u(30, 110) if ctx.chance(0.8) else ctx.u(80, H - 30)), max_overlap=0.2)
    if pos is None:
        return []
    m = _static(ctx, *pos)
    _maybe_fade(ctx, m, 0.4)
    return [Element("subtitle", layers, m, z=16.0)]


def fancy(ctx: Ctx) -> list[Element]:
    """Flower text: big stylised words with fling / spin / bounce / flip / fade and motion blur."""
    th = ctx.theme
    assert th is not None
    W, H = ctx.W, ctx.H
    px = ctx.logu(28, 80)
    txt, _lang = _sub_text(ctx, int(ctx.u(4, 36)))
    font = ctx.pick(th.fancy_fonts)
    col = _hsv(ctx.u(0, 1), ctx.u(0, 1), ctx.u(0.8, 1.0))
    st = ctx.text_style(px, col, effect=ctx.pick(["outline", "shadow+outline", "glow", "shadow"]), ss=1.0)
    st.stroke = st.stroke if st.stroke else (ctx.u(1.5, px * 0.12) if ctx.chance(0.6) else 0.0)
    st.stroke_rgb = (0, 0, 0) if ctx.chance(0.6) else _hsv(ctx.u(0, 1), 0.8, ctx.u(0.2, 1.0))
    if ctx.chance(0.5):
        st.gradient = (_hsv(ctx.u(0, 1), ctx.u(0.2, 0.8), 1.0), _hsv(ctx.u(0, 1), ctx.u(0.5, 1), ctx.u(0.6, 1)))
    if ctx.chance(0.2):
        st.shear = ctx.u(-0.25, 0.25)
    if ctx.chance(0.15):
        st.tracking = px * ctx.u(0.05, 0.6)
    blk = ctx.block([(txt, "sentence", col)], font, st, "fancy", max_w=W * ctx.u(0.22, 0.6), max_lines=3)
    if not blk:
        return []
    lh = px * ctx.u(1.1, 1.35)
    n = len(blk)
    align = ctx.pick(["center", "center", "left"])
    layers = []
    for i, (p, info) in enumerate(blk):
        layers.append(text_layer(p, info, 0.0 if align == "center" else -ink_width(blk[0][0]) / 2, (i - (n - 1) / 2) * lh + px * 0.35, align))
    m = Motion(pos0=(ctx.u(0.15 * W, 0.85 * W), ctx.u(0.15 * H, 0.85 * H)), kind="anim", shutter=ctx.u(0.3, 1.0))
    anims = set()
    for _ in range(int(ctx.rng.integers(1, 4))):
        anims.add(str(ctx.rng.choice(["fling", "spin", "bounce", "flip", "fade", "rotate_static"], p=[0.25, 0.2, 0.18, 0.15, 0.12, 0.1])))
    t0 = ctx.u(-6, 4)
    dur = ctx.u(3, 14)
    if "fling" in anims:
        ang = ctx.u(0, 2 * math.pi)
        dist = ctx.u(150, 900)
        incoming = ctx.chance(0.5)
        a, b = (dist, 0.0) if incoming else (0.0, dist)
        m.fling_x = Tween(a * math.cos(ang), b * math.cos(ang), t0, t0 + dur, ctx.pick(["in_out_cubic", "out_cubic", "in_cubic", "out_back"]))
        m.fling_y = Tween(a * math.sin(ang), b * math.sin(ang), t0, t0 + dur, m.fling_x.ease)
    if "spin" in anims:
        m.theta0 = ctx.u(-math.pi, math.pi)
        m.omega = float(ctx.rng.normal(0, 0.12))
    elif "rotate_static" in anims:
        m.theta0 = ctx.u(-math.pi, math.pi) if ctx.chance(0.3) else float(ctx.rng.normal(0, 0.3))
    elif ctx.chance(0.3):
        m.theta_tween = Tween(ctx.u(-math.pi, math.pi), 0.0, t0, t0 + dur, "out_back")
    if "bounce" in anims:
        if ctx.chance(0.5):
            m.scale_tween = Tween(ctx.u(0.1, 0.5), 1.0, t0, t0 + ctx.u(2, 8), ctx.pick(["out_back", "out_elastic"]))
        else:
            m.bounce = (ctx.u(0.1, 0.4), ctx.u(0.05, 0.3), ctx.u(0.4, 1.2), t0)
    if "flip" in anims:
        m.flip_axis = ctx.pick(["x", "y"])
        lim = 1.35
        m.phi = Tween(ctx.u(-lim, lim), ctx.u(-0.4, 0.4), t0, t0 + dur, ctx.pick(["out_cubic", "in_out_cubic"]))
        m.focal = ctx.u(500, 1800)
    if "fade" in anims or ctx.chance(0.3):
        if ctx.chance(0.5):
            m.fade = (t0, t0 + ctx.u(2, 8), 1e9, 1e9)
        else:
            m.fade = (-1e9, -1e9, t0, t0 + ctx.u(2, 10))
    m.meta["anims"] = float(len(anims))
    return [Element("fancy", layers, m, z=17.0 + ctx.u(0, 1))]


def tracked(ctx: Ctx) -> list[Element]:
    """3D-tracked caption next to a scene object: drifts with the camera, zooms continuously
    (≈40↔8 px within a few dozen frames), fades, enters/leaves the frame, with a smaller label."""
    W, H = ctx.W, ctx.H
    px = ctx.logu(14, 48)
    txt, lang = _sub_text(ctx, int(ctx.u(4, 28)))
    font = ctx.bank.pick(ctx.rng, need_cjk=lang in ("zh", "ja"), cats=("sans", "rounded", "condensed_sans"), exclude_pixel=True)
    col = (255, 255, 255) if ctx.chance(0.8) else _hsv(ctx.u(0, 1), 0.3, 1.0)
    eff = ctx.pick(["outline", "shadow", "shadow+outline"])
    st = ctx.text_style(px, col, effect=eff, ss=1.0)
    st.stroke = min(st.stroke, max(0.6, px * 0.05)) if st.stroke else 0.0
    rr = ctx.line([(txt, "sentence", col)], font, st, "tracked")
    if not rr:
        return []
    layers = [text_layer(*rr, 0.0, 0.0, "center")]
    if ctx.chance(0.8):
        small = ctx.name() if ctx.chance(0.35) else ctx.src.title(ctx.rng, 10)
        st2 = ctx.text_style(px * ctx.u(0.4, 0.7), col, effect=eff, ss=1.0)
        rr2 = ctx.line([(small, "name", col)], font, st2, "tracked")
        if rr2:
            layers.append(text_layer(*rr2, ink_width(rr[0]) * ctx.u(0.2, 0.6), px * ctx.u(0.8, 1.3), "left"))
    rate = ctx.u(0.02, 0.09) * (1 if ctx.chance(0.5) else -1)
    m = Motion(
        pos0=(ctx.u(-0.1 * W, 1.1 * W), ctx.u(0.15 * H, 0.9 * H)),
        vel=(float(ctx.rng.normal(0, 5)), float(ctx.rng.normal(0, 2))),
        acc=(float(ctx.rng.normal(0, 0.1)), float(ctx.rng.normal(0, 0.05))),
        scale_rate=rate,
        theta0=float(ctx.rng.normal(0, 0.05)),
        shutter=ctx.u(0.3, 0.9),
        kind="tracked",
    )
    if ctx.chance(0.5):
        a0 = ctx.u(-10, 6)
        if ctx.chance(0.5):
            m.fade = (a0, a0 + ctx.u(3, 10), 1e9, 1e9)
        else:
            m.fade = (-1e9, -1e9, a0, a0 + ctx.u(3, 12))
    return [Element("tracked", layers, m, z=17.5)]


def crawl(ctx: Ctx) -> list[Element]:
    """Justified paragraph under strong perspective scrolling away (opening-crawl style)."""
    W, H = ctx.W, ctx.H
    px = ctx.u(22, 46)
    lang = str(ctx.rng.choice(["en", "zh", "ja", "ru"], p=[0.5, 0.35, 0.08, 0.07]))
    paras = []
    for _ in range(int(ctx.rng.integers(1, 3))):
        s = " ".join(ctx.src.sentence(ctx.rng, lang, 60) for _ in range(int(ctx.rng.integers(2, 4))))
        if lang in ("zh", "ja"):
            s = s.replace(" ", "")
        paras.append(s)
    font = ctx.bank.pick(ctx.rng, need_cjk=lang in ("zh", "ja"), cats=("sans", "display_heavy", "condensed_sans"), exclude_pixel=True)
    col = _hsv(ctx.u(0.11, 0.16), ctx.u(0.6, 1.0), ctx.u(0.8, 1.0)) if ctx.chance(0.7) else _hsv(ctx.u(0.55, 0.65), 0.7, 1.0)
    st = ctx.text_style(px, col, effect="none" if ctx.chance(0.7) else "glow", ss=1.0)
    if ctx.chance(0.4):
        st.shear = ctx.u(0.1, 0.25)
    width = px * ctx.u(14, 22)
    layers: list[Layer] = []
    y = 0.0
    lh = px * ctx.u(1.15, 1.35)
    for para in paras:
        blk = ctx.block([(para, "sentence", col)], font, TextStyle(**st.__dict__), "crawl", max_w=width, max_lines=8, justify=True)
        for p, info in blk:
            layers.append(text_layer(p, info, -width / 2, y, "left"))
            y += lh
        y += lh * 0.8
    if not layers:
        return []
    phi = ctx.u(0.9, 1.25)
    m = Motion(
        pos0=(W / 2 + ctx.u(-0.15 * W, 0.15 * W), H * ctx.u(0.75, 1.0)),
        flip_axis="x",
        phi0=phi,
        focal=ctx.u(0.5, 1.1) * H,
        plane_pos0=(0.0, -ctx.u(0, y)),
        plane_vel=(0.0, -ctx.u(0.5, 3.0)),
        shutter=0.5,
        kind="crawl",
    )
    return [Element("crawl", layers, m, z=12.0)]


# --------------------------------------------------------------------------------------------
# Non-text: occluders and clutter
# --------------------------------------------------------------------------------------------
def occluders(ctx: Ctx) -> list[Element]:
    W, H = ctx.W, ctx.H
    out = []
    for _ in range(int(ctx.rng.integers(1, 4))):
        w, h = ctx.u(40, 300), ctx.u(30, 200)
        r = ctx.rng.random()
        if r < 0.5:
            patch = blob_patch(ctx.rng, int(w), int(h), _hsv(ctx.u(0, 1), ctx.u(0, 0.5), ctx.u(0.1, 0.9)), ctx.u(0.6, 1.0))
        elif r < 0.8:
            patch = panel_patch(w, h, _hsv(ctx.u(0, 1), ctx.u(0, 0.5), ctx.u(0.05, 0.5)), ctx.u(0.7, 1.0), radius=int(ctx.u(0, 12)))
        else:
            patch = icon_patch(ctx.rng, int(ctx.u(30, 120)), _hsv(ctx.u(0, 1), 0.3, 0.9), ctx.pick(["ring", "circle", "plane"]))
        m = Motion(pos0=(ctx.u(0, W), ctx.u(0, H)), vel=(float(ctx.rng.normal(0, 6)), float(ctx.rng.normal(0, 3))), kind="drift",
                   shutter=ctx.u(0.2, 0.8))
        out.append(Element("occluder", [Layer(rgba=patch, x=-patch.shape[1] / 2, y=-patch.shape[0] / 2)], m, z=ctx.u(2, 25)))
    return out


def clutter(ctx: Ctx) -> list[Element]:
    """Text-free UI graphics (markers, bars, crosshairs) that a detector must not fire on."""
    W, H = ctx.W, ctx.H
    layers = []
    for _ in range(int(ctx.rng.integers(3, 15))):
        sz = int(ctx.logu(5, 40))
        col = _hsv(ctx.u(0, 1), ctx.u(0, 1), ctx.u(0.5, 1))
        layers.append(Layer(rgba=icon_patch(ctx.rng, sz, col), x=ctx.u(0, W), y=ctx.u(0, H)))
    if ctx.chance(0.5):  # bars
        for _ in range(int(ctx.rng.integers(1, 4))):
            layers.append(Layer(rgba=panel_patch(ctx.u(40, 400), ctx.u(3, 10), _hsv(ctx.u(0, 1), 0.7, 0.9), ctx.u(0.6, 1.0)),
                                x=ctx.u(0, W - 400), y=ctx.u(0, H)))
    return [Element("clutter", layers, Motion(pos0=(0.0, 0.0), kind="static", integer_pos=True), z=1.0)]


UI_BUILDERS = {
    "nameplate": nameplates,
    "killfeed": killfeed,
    "chat": chat,
    "card": card,
    "scoreboard": scoreboard,
    "hud": hud,
    "toast": toast,
    "menu": menu,
    "tiny": tiny,
    "watermark": watermark,
    "danmaku": danmaku,
    "scatter": scatter,
    "banner": banner,
    "subtitle": subtitle,
}
ANIM_BUILDERS = {"fancy": fancy, "tracked": tracked, "crawl": crawl, "subtitle": subtitle}


def build_scene(ctx: Ctx) -> list[Element]:
    cfg, rng = ctx.cfg, ctx.rng
    th = make_theme(ctx)
    ctx.theme = th
    n_names = int(rng.integers(3, 12))
    ctx.names = [ctx.src.player_name(rng) for _ in range(n_names)]
    if ctx.chance(cfg.p_near_duplicate):  # near-duplicate names in the pool (same style use)
        for _ in range(int(rng.integers(1, 4))):
            v = ctx.variant(ctx.pick(ctx.names))
            if v:
                ctx.names.append(v)
    els: list[Element] = []
    kinds: list[str] = []
    if cfg.only_kinds:
        for k in cfg.only_kinds:
            if k == "caption" or k.startswith("caption:"):  # "caption" = every category by its probability
                from qts.synth.captions import build_captions, caption

                els += caption(ctx, k.split(":", 1)[1]) if ":" in k else build_captions(ctx)
                continue
            b = UI_BUILDERS.get(k) or ANIM_BUILDERS[k]
            els += b(ctx)
        return els
    if th.wt:
        kinds += ["nameplate"] + (["killfeed"] if ctx.chance(0.85) else []) + (["hud"] if ctx.chance(0.6) else [])
        kinds += [k for k, p in (("card", 0.25), ("chat", 0.3), ("tiny", 0.6), ("toast", 0.25), ("watermark", 0.4),
                                 ("scoreboard", 0.08), ("scatter", 0.4)) if ctx.chance(p)]
    else:
        lw = dict(cfg.layout_weights)
        names = [k for k in lw if k in UI_BUILDERS and k != "subtitle"]
        w = np.asarray([lw[k] for k in names], np.float64)
        n = int(rng.integers(cfg.elements_per_clip[0], cfg.elements_per_clip[1] + 1))
        for _ in range(n):
            kinds.append(names[int(rng.choice(len(names), p=w / w.sum()))])
    # subtitle / animation class
    n_anim = int(rng.choice([0, 1, 2, 3, 4, 5], p=[0.04, 0.1, 0.18, 0.26, 0.22, 0.2]))
    for _ in range(n_anim):
        kinds.append(str(rng.choice(["fancy", "tracked", "crawl", "subtitle"], p=[0.34, 0.26, 0.17, 0.23])))
    caps = {"nameplate": 2, "card": 1, "scoreboard": 1, "menu": 1, "chat": 1, "killfeed": 1, "hud": 2, "toast": 1, "watermark": 1,
            "banner": 1, "crawl": 1, "subtitle": 3, "danmaku": 1, "tracked": 3, "fancy": 3}
    used: dict[str, int] = {}
    for k in kinds:
        if used.get(k, 0) >= caps.get(k, 99):
            continue
        used[k] = used.get(k, 0) + 1
        b = UI_BUILDERS.get(k) or ANIM_BUILDERS[k]
        els += b(ctx)
    from qts.synth.captions import build_captions  # video-author captions (big / long / rotated lines)

    els += build_captions(ctx)
    if ctx.chance(cfg.p_occluders):
        els += occluders(ctx)
    if ctx.chance(0.5):
        els += clutter(ctx)
    log.debug("scene kinds=%s elements=%d", kinds, len(els))
    return els
