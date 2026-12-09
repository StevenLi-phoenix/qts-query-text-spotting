"""The scenes of the promo, in order. Each one draws a full frame for its local time.

Footage is always placed through a Cam (source px -> screen px), and every box drawn over footage is the
product's own output (traces.jsonl / dets.jsonl / maps) for the very frame on screen, looked up by PTS.
"""
from __future__ import annotations

import bisect
import colorsys
import json
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import skia

import kit
from kit import AMBER, BG, BLUE, CYAN, DIM, INK, LINE, MUTED, PANEL, RED, VIOLET, H, W
from film import Ctx, Scene
import media
from media import Demo, Video, WORK

QUERY = "Bill's Mun Rocket"
ZH_REPL = "比尔的 Mun 火箭"


# ------------------------------------------------------------------ shared pieces
class Cam:
    """source px -> screen px: a source of size (sw, sh) shown in screen rect `r`, centred on (cx, cy), zoom z (1 = fit)"""

    def __init__(self, sw, sh, r: skia.Rect, cx=None, cy=None, z=1.0):
        self.sw, self.sh, self.r = sw, sh, r
        self.s = max(r.width() / sw, r.height() / sh) * z
        vw, vh = r.width() / self.s, r.height() / self.s
        cx = sw / 2 if cx is None else cx; cy = sh / 2 if cy is None else cy
        self.cx = min(max(cx, vw / 2), sw - vw / 2); self.cy = min(max(cy, vh / 2), sh - vh / 2)
        self.src = skia.Rect(self.cx - vw / 2, self.cy - vh / 2, self.cx + vw / 2, self.cy + vh / 2)

    def pt(self, p):
        return (self.r.left() + (p[0] - self.src.left()) * self.s, self.r.top() + (p[1] - self.src.top()) * self.s)

    def q(self, quad):
        return [self.pt(p) for p in quad]

    def draw(self, c, img, a=1.0, blur=0.0, bright=1.0, sat=1.0, hq=True):
        kit.draw_image(c, img, self.r, a=a, blur=blur, src=self.src, hq=hq, bright=bright, sat=sat)


def chapter(x: Ctx, num: int, en: str, zh: str, a: float = 1.0):
    a *= kit.ramp(x.t, 0.6, 1.1) * kit.clamp((x.dur - x.t - 0.05) / 0.5)
    if a <= 0: return
    c = x.c
    kit.text(c, f"{num:02d}", 80, 92, kit.font("monob", 22), CYAN, a)
    c.drawRect(skia.Rect(122, 83, 122 + 34 * kit.ramp(x.t, 0.2, 0.9), 85), kit.paint(CYAN, a * 0.8))
    lab = x.L(en.upper(), zh)
    kit.text(c, lab, 168, 92, kit.F("semi", 22 if x.lang == "en" else 23, x.lang, lab), INK, a * 0.92,
             tracking=0.16 if x.lang == "en" else 0.08)


def redacted_bar(c, x0, y0, w, h, a=1.0, color=RED):
    """the stand-in for the banned name: a hatched bar, never the text"""
    if a <= 0: return
    kit.rrect(c, x0, y0, w, h, h * 0.28, (30, 14, 18), a * 0.92, stroke=color, sw=1.4, sa=a * 0.9)
    c.save(); c.clipRRect(skia.RRect.MakeRectXY(skia.Rect.MakeXYWH(x0, y0, w, h), h * 0.28, h * 0.28), True)
    p = kit.paint(color, a * 0.45, stroke=2.0)
    for k in range(-int(h), int(w) + int(h), 9):
        c.drawLine(x0 + k, y0 + h, x0 + k + h, y0, p)
    c.restore()


def query_chip(c, x0, y0, lang, a=1.0, label=None, scale=1.0):
    """'QUERY  [////]  a banned player name' pill; returns its width"""
    if a <= 0: return 0
    fm = kit.font("monob", 15 * scale); fl = kit.F("body", 17 * scale, lang)
    lab = label or (u"a banned player name" if lang == "en" else "一个违规的玩家名")
    fl = kit.F("body", 17 * scale, lang, lab)
    bw = 120 * scale
    w = 18 * scale + kit.text_w("QUERY", fm, 0.12) + 14 * scale + bw + 14 * scale + kit.text_w(lab, fl) + 18 * scale
    hh = 40 * scale
    kit.rrect(c, x0, y0, w, hh, hh / 2, (10, 13, 19), a * 0.86, stroke=LINE, sw=1.2, sa=a)
    xx = x0 + 18 * scale
    xx += kit.text(c, "QUERY", xx, y0 + 26 * scale, fm, MUTED, a, tracking=0.12) + 14 * scale
    redacted_bar(c, xx, y0 + 11 * scale, bw, 18 * scale, a)
    xx += bw + 14 * scale
    kit.text(c, lab, xx, y0 + 26.5 * scale, fl, INK, a)
    return w


def footnote(x: Ctx, en: str, zh: str, a: float, y: float = 92, xx: float = W - 80):
    """small source note, top right (the bottom band belongs to the subtitles)"""
    s = x.L(en, zh)
    kit.text(x.c, s, xx, y, kit.F("reg", 17, x.lang, s), MUTED, a * 0.85, align="r", shadow=5)


def big_number(c, s, x0, y0, size, color=INK, a=1.0, align="l"):
    return kit.text(c, s, x0, y0, kit.font("num", size), color, a, align=align, tracking=-0.02)


def counter(v: float, fmt: str) -> str:
    return fmt.format(v)


def hue(i, n, s=0.62, v=1.0):
    r, g, b = colorsys.hsv_to_rgb((0.52 + 0.8 * i / max(1, n - 1)) % 1.0, s, v)
    return int(r * 255), int(g * 255), int(b * 255)


def bracket_items(c, cam: Cam, items, a, t, color=CYAN, label=True, lang="en", score=True):
    for it in items:
        q = cam.q(it["quad"])
        kit.polyline(c, q, color, 1.2, a * 0.55, closed=True)
        kit.corner_brackets(c, q, color, 2.6, a, glow=5)
        if label and score:
            x0 = min(p[0] for p in q); y0 = min(p[1] for p in q)
            s = f"{it.get('score', 0):.2f}"
            kit.text(c, s, x0, y0 - 9, kit.font("monob", 15), color, a * 0.95, shadow=4)


def smooth_path(times, pts, sigma):
    """gaussian-smoothed 2D path sampled at `times` (gaps linearly filled)"""
    t = np.asarray(times); p = np.asarray(pts, float)
    ok = ~np.isnan(p[:, 0])
    if ok.sum() == 0: return lambda tt: (np.nan, np.nan)
    px = np.interp(t, t[ok], p[ok, 0]); py = np.interp(t, t[ok], p[ok, 1])
    dt = np.median(np.diff(t)) if len(t) > 1 else 1 / 30
    k = max(1, int(sigma / dt))
    if k > 1:
        ker = np.exp(-0.5 * (np.arange(-3 * k, 3 * k + 1) / k) ** 2); ker /= ker.sum()
        px = np.convolve(np.pad(px, 3 * k, mode="edge"), ker, "valid"); py = np.convolve(np.pad(py, 3 * k, mode="edge"), ker, "valid")
    return lambda tt: (float(np.interp(tt, t, px)), float(np.interp(tt, t, py)))


def wt_post(rgb, i):
    return media.privacy_wt(rgb)


def dim_overlay(c, a):
    if a > 0: c.drawRect(skia.Rect(0, 0, W, H), kit.paint(BG, a))


def bottom_scrim(c, a=0.85, h=260):
    kit.vgrad(c, H - h, H, BG, 0.0, BG, a)


# ------------------------------------------------------------------ 0 OPEN
class Open(Scene):
    """the hardest real shot first: the banned name masked frame by frame, a virtual camera locked on it"""

    SHOTS = [  # (demo, src start, src end, pick) ; pick = which instance the camera follows
        ("e2e:mask_hard_0435", 270.05, 274.3, "world"),
        ("e2e:mask_hard_0327", 201.0, 206.51, "world"),
        ("freeze", 206.51, 206.51, "world"),
        ("work:mask_541", 549.2, 556.0, "world"),
        ("work:mask_571", 571.0, 577.5, "world"),
    ]

    def __init__(self):
        super().__init__("open", ["a1", "a2", "a3"], pre=0.9, gap=0.5, tail=0.3, xstyle="cut")

    def build(self):
        v = self.voice
        f14 = self.word("a2", "Fourteen" if v.lang == "en" else "14")
        self.freeze_at = f14 - 0.4          # time stop when the voice says "fourteen pixels"
        self.freeze_len = 3.4
        d0 = 206.51 - 201.0
        # shot schedule in local time: shot 0 must end exactly at the freeze; it starts earlier if needed
        s0_start = self.freeze_at - d0
        self.sched = []
        if s0_start > 0:   # voice needs more time before the freeze: open on the other hard window first
            self.sched.append(("e2e:mask_hard_0435", 0.0, s0_start, max(270.05, 274.3 - s0_start), "world"))
        self.sched.append(("e2e:mask_hard_0327", max(0, s0_start), self.freeze_at, 201.0 + max(0, -s0_start), "world"))
        self.sched.append(("freeze", self.freeze_at, self.freeze_at + self.freeze_len, 206.51, "world"))
        t = self.freeze_at + self.freeze_len
        self.sched.append(("work:mask_541", t, t + 6.8, 549.2, "world")); t += 6.8
        self.sched.append(("work:mask_571", t, self.dur + 0.1, 571.0, "world"))
        self.sfx = [(0.0, "boom", 0.45), (self.freeze_at, "freeze", 0.8), (self.freeze_at + self.freeze_len, "unfreeze", 0.6),
                    (self.freeze_at + self.freeze_len + 6.8, "whoosh", 0.5), (self.dur - 0.25, "riser_end", 0.6)]

    def open(self):
        self.demos = {}
        for key in ("e2e:mask_hard_0435", "e2e:mask_hard_0327", "work:mask_541", "work:mask_571"):
            kind, name = key.split(":")
            if kind == "e2e":
                self.demos[key] = Demo(name, "wt", post_out=wt_post); self.demos[key].src = None
            else:
                d = WORK / "e2e" / name
                dm = Demo.__new__(Demo)
                dm.traces = media.load_traces(d / "traces.jsonl"); dm.t0 = dm.traces[0]["pts"]; dm.t_end = dm.traces[-1]["pts"]
                dm.out = Video(d / "out.mp4", src_offset=dm.t0, post=wt_post); dm.src = None
                dm._tp = [r["pts"] for r in dm.traces]
                self.demos[key] = dm
        self.paths = {}
        for key, dm in self.demos.items():
            ts, ps = [], []
            for r in dm.traces:
                ws = [it for it in r["items"] if not (it["quad"][0][0] > 860 and it["quad"][0][1] > 540) and it["quad"][0][1] > 120]
                ts.append(r["pts"])
                if ws:
                    q = np.asarray(ws[0]["quad"]); ps.append(q.mean(0))
                else: ps.append((np.nan, np.nan))
            self.paths[key] = smooth_path(ts, ps, 0.45)

    def close(self):
        for d in self.demos.values():
            d.out.close()

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        shot = next((s for s in self.sched if s[1] <= t < s[2]), self.sched[-1])
        key, a0, a1, src0, _ = shot
        frozen = key == "freeze"
        if frozen:
            key = "e2e:mask_hard_0327"; st = 206.51; ft = t - a0
        else:
            st = src0 + (t - a0); ft = None
        dm = self.demos[key]
        img, i = dm.out.image(st)
        items = dm.items(st)
        cx, cy = self.paths[key](st)
        if np.isnan(cx): cx, cy = 640, 360
        # camera: gentle push in on the tracked nameplate; the freeze pushes much closer
        if frozen:
            z = 1.35 + 1.5 * kit.ease_io(ft / 1.2)
            z = z if ft < self.freeze_len - 0.6 else kit.lerp(2.85, 1.4, kit.ease_io((ft - (self.freeze_len - 0.6)) / 0.6))
        else:
            k = (t - a0) / max(0.1, a1 - a0)
            z = 1.18 + 0.17 * k
            if key == "e2e:mask_hard_0327" and a0 < 0.5: z = kit.lerp(1.0, 1.35, kit.ease_io(t / max(0.1, self.freeze_at)))
        mcx, mcy = kit.lerp(640, cx, min(1.0, (z - 1) / 0.35)), kit.lerp(360, cy, min(1.0, (z - 1) / 0.35))
        cam = Cam(1280, 720, skia.Rect(0, 0, W, H), mcx, mcy, z)
        cam.draw(c, img, bright=0.92 if not frozen else 0.8, sat=1.0 if not frozen else 0.6)
        c.drawImage(kit.vignette_img(0.55), 0, 0)
        fade_in = kit.ramp(t, 0.0, 0.9)
        dim_overlay(c, 1 - fade_in)
        a = fade_in
        bracket_items(c, cam, items, a, t, lang=x.lang)
        # freeze: measure the nameplate (height ruler), label it
        if frozen:
            fa = kit.life(ft, self.freeze_len, 0.35, 0.3)
            world = [it for it in items if not (it["quad"][0][0] > 860 and it["quad"][0][1] > 540) and it["quad"][0][1] > 120]
            if world:
                q = cam.q(world[0]["quad"])
                xr = max(p[0] for p in q) + 26
                y0 = (q[0][1] + q[1][1]) / 2; y1 = (q[3][1] + q[2][1]) / 2
                kit.polyline(c, [(xr, y0), (xr, y1)], AMBER, 2, fa)
                kit.polyline(c, [(xr - 8, y0), (xr + 8, y0)], AMBER, 2, fa)
                kit.polyline(c, [(xr - 8, y1), (xr + 8, y1)], AMBER, 2, fa)
                lab = x.L("14 px tall", "14 像素高")
                kit.text(c, lab, xr + 18, (y0 + y1) / 2 + 12, kit.F("title", 34, x.lang, lab), AMBER, fa, shadow=8)
                hint = x.L("frozen frame · H.264 · 720p", "定格 · H.264 · 720p")
                kit.text(c, hint, xr + 18, (y0 + y1) / 2 + 44, kit.F("body", 20, x.lang, hint), INK, fa * 0.8, shadow=6)
        # top-left: the query, top-right: the frame clock (source PTS)
        query_chip(c, 80, 70, x.lang, a * kit.ramp(t, 0.6, 1.4))
        clk = f"PTS {st:7.3f} s   ·   frame {i:04d}"
        kit.text(c, clk, W - 80, 97, kit.font("mono", 18), MUTED, a * kit.ramp(t, 0.8, 1.6), align="r", shadow=4)
        if frozen:
            pa = kit.life(ft, self.freeze_len, 0.2, 0.2)
            c.drawRect(skia.Rect(W - 96, 116, W - 90, 136), kit.paint(AMBER, pa)); c.drawRect(skia.Rect(W - 86, 116, W - 80, 136), kit.paint(AMBER, pa))
        bottom_scrim(c, 0.75, 220)
        # end: dim to the search question
        q = kit.ramp(t, self.dur - 1.6, self.dur)
        dim_overlay(c, q * 0.85)


# ------------------------------------------------------------------ 1 TITLE
class Title(Scene):
    def __init__(self):
        super().__init__("title", [], pre=0, tail=0, min_dur=4.6, xin=0.0, xstyle="cut")
        self.sfx = [(0.0, "hit", 1.0), (0.55, "lock", 0.7)]

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        kit.radial(c, W / 2, H / 2 - 40, 900, (18, 40, 52), 0.55 * kit.ramp(t, 0, 1.2))
        kit.grid(c, 0.035 * kit.ramp(t, 0, 1.0), 60)
        a = kit.clamp((self.dur - t) / 0.5)
        f = kit.font("display", 250)
        trk = kit.lerp(0.5, -0.02, kit.ease_expo(t / 1.1))
        w = kit.text_w("QTS", f, trk)
        x0 = W / 2 - w / 2; yb = 560
        kit.text(c, "QTS", W / 2, yb, f, INK, a * kit.ramp(t, 0, 0.5), align="c", tracking=trk, glow=30, glow_a=0.18, glow_color=CYAN)
        # QTS spots its own name: corner brackets fly in and lock around the word
        p = kit.ease_expo((t - 0.25) / 0.7)
        pad = 34
        tgt = [(x0 - pad, yb - 196), (x0 + w + pad, yb - 196), (x0 + w + pad, yb + pad - 4), (x0 - pad, yb + pad - 4)]
        far = [(-200, -200), (W + 200, -200), (W + 200, H + 200), (-200, H + 200)]
        q = [(kit.lerp(f_[0], g[0], p), kit.lerp(f_[1], g[1], p)) for f_, g in zip(far, tgt)]
        if t > 0.25: kit.corner_brackets(c, q, CYAN, 4, a, frac=0.12, glow=10)
        sub = x.L("Query-conditioned Text Spotting", "按查询字符串，逐帧定位视频里的文字")
        fs = kit.F("semi", 40 if x.lang == "en" else 42, x.lang, sub)
        kit.text(c, sub, W / 2, 680, fs, INK, a * kit.ramp(t, 0.9, 1.6), align="c", tracking=0.02)
        if x.lang == "zh":
            kit.text(c, "Query-conditioned Text Spotting", W / 2, 728, kit.font("semi", 24), MUTED, a * kit.ramp(t, 1.1, 1.8), align="c", tracking=0.08)
        kit.text(c, "Steven Li", W / 2, 900, kit.font("semi", 26), MUTED, a * kit.ramp(t, 1.6, 2.4), align="c", tracking=0.3)


# ------------------------------------------------------------------ 2 PROBLEM
class Problem(Scene):
    """the OCR pipeline on a real frame: detect every line, read every line, search; the nameplate is misread"""

    FRAME_T = 206.51

    def __init__(self):
        super().__init__("problem", ["b1", "b2", "b3"], pre=0.7, gap=0.55, tail=1.0, xin=0.6, xstyle="fade")

    def build(self):
        self.t_det = self.word("b1", "find" if self.voice.lang == "en" else "找出")
        self.t_read = self.word("b1", "read" if self.voice.lang == "en" else "逐行")
        self.t_search = self.word("b1", "search" if self.voice.lang == "en" else "再搜索")
        self.t_ms = self.at("b2")
        self.t_miss = self.at("b3")
        self.sfx = [(self.t_det, "tick_burst", 0.5), (self.t_search, "scan", 0.5), (self.t_miss + 0.6, "error", 0.8)]

    def open(self):
        cc = json.loads((WORK / "case_compare.json").read_text())
        fr = next(f for f in cc["frames"] if f["image"].endswith("f006184.png"))
        self.gt = [s["quad"] for s in fr["spans"]]
        self.miss = [s["quad"] for s in fr["spans"] if not s["ocr"]]
        ocr = json.loads((WORK / "ocr" / "f006184.jsonl").read_text().splitlines()[0])
        self.lines = ocr["lines"]
        self.ocr_ms = ocr["ms"]
        img = cv2.cvtColor(cv2.imread(str(media.QTS / "data/eval/case_p2_tneg/frames/f006184.png")), cv2.COLOR_BGR2RGB)
        # every OCR line that overlaps a labelled target instance is redacted too (belt and braces)
        red = [l["quad"] for l in self.lines if self._is_target(l)] + self.gt
        img = media.redact_quads(media.privacy_wt(img), red, grow=0.35)
        self.img = kit.to_image(img)

    def _is_target(self, l) -> bool:
        q = np.asarray(l["quad"]); x0, y0 = q.min(0); x1, y1 = q.max(0)
        for g in self.gt:
            g = np.asarray(g); u0, v0 = g.min(0); u1, v1 = g.max(0)
            if min(x1, u1) - max(x0, u0) > 0 and min(y1, v1) - max(y0, v0) > 0: return True
        return False

    def _private(self, l) -> bool:
        q = np.asarray(l["quad"]); cx, cy = q.mean(0)
        return any(x0 <= cx <= x1 and y0 <= cy <= y1 for x0, y0, x1, y1 in media.WT_PRIVACY)

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        kit.grid(c, 0.025, 60)
        chapter(x, 1, "The problem", "问题")
        r = skia.Rect.MakeXYWH(80, 150, 1120, 630)
        # the loupe zoom at the end moves the camera onto the missed nameplate
        zt = kit.ease_io((t - (self.t_miss + 0.2)) / 1.1)
        mq = np.asarray(self.miss[0]).mean(0) if self.miss else (640, 360)
        cam = Cam(1280, 720, r, kit.lerp(640, mq[0], zt), kit.lerp(360, mq[1], zt), kit.lerp(1.0, 2.6, zt))
        c.save(); c.clipRRect(skia.RRect.MakeRectXY(r, 14, 14), True)
        cam.draw(c, self.img, a=kit.ramp(t, 0, 0.6), bright=0.85)
        n = len(self.lines)
        # 1 detect every line (staggered)
        for k, l in enumerate(self.lines):
            ta = self.t_det + 0.06 * k
            al = kit.ramp(t, ta, ta + 0.25)
            if al <= 0: continue
            q = cam.q(l["quad"])
            missed = self._is_target(l) and any(np.allclose(np.asarray(l["quad"]).mean(0), np.asarray(m).mean(0), atol=30) for m in self.miss)
            colr = RED if (missed and t > self.t_miss) else AMBER
            kit.polyline(c, q, colr, 1.6, al * 0.9, closed=True)
        c.restore()
        kit.rrect(c, r.left(), r.top(), r.width(), r.height(), 14, None, stroke=LINE, sw=1.5)
        cap = x.L("War Thunder recording · 1280×720 · one frame", "War Thunder 录像 · 1280×720 · 单帧")
        kit.text(c, cap, r.left(), r.bottom() + 34, kit.F("reg", 19, x.lang, cap), MUTED, kit.ramp(t, 0.3, 1.0))
        # 2 the transcript column
        X0, Y0 = 1260, 150
        kit.text(c, x.L("OCR TRANSCRIPT", "OCR 识别结果"), X0, Y0 + 18, kit.F("semi", 18, x.lang, "OCR"), MUTED,
                 kit.ramp(t, self.t_read - 0.3, self.t_read), tracking=0.14 if x.lang == "en" else 0.04)
        fm = kit.F("mono", 21, "zh", "汉")
        rowh = 27.5
        miss_row = None
        for k, l in enumerate(self.lines):
            ta = self.t_read + 0.11 * k
            al = kit.ramp(t, ta, ta + 0.2)
            if al <= 0: continue
            yy = Y0 + 58 + k * rowh
            if self._is_target(l) or self._private(l):
                redacted_bar(c, X0, yy - 16, min(420, 14 * len(l["text"])), 18, al, RED if self._is_target(l) else DIM)
                if self._is_target(l):
                    hit = not any(np.allclose(np.asarray(l["quad"]).mean(0), np.asarray(m).mean(0), atol=30) for m in self.miss)
                    if not hit: miss_row = (yy, l)
            else:
                s = l["text"][:24]
                kit.text(c, s, X0, yy, kit.F("mono", 20, "zh", s), INK, al * 0.85)
        # search scan + verdicts
        if t > self.t_search:
            k_scan = min(n - 1, int((t - self.t_search) / 0.09))
            yy = Y0 + 58 + k_scan * rowh
            sa = kit.clamp(1 - (t - self.t_search - n * 0.09) / 0.4)
            c.drawRect(skia.Rect(X0 - 12, yy - 21, X0 + 560, yy + 7), kit.paint(CYAN, 0.12 * sa))
            for k, l in enumerate(self.lines):
                if not self._is_target(l) or k > k_scan: continue
                yk = Y0 + 58 + k * rowh
                hit = not (miss_row and miss_row[1] is l)
                kit.mark(c, X0 + 470, yk, hit, CYAN if hit else RED, kit.ramp(t, self.t_search + k * 0.09, self.t_search + k * 0.09 + 0.2), 20)
        qa = kit.ramp(t, self.t_search - 0.4, self.t_search)
        query_chip(c, X0, 92, x.lang, qa, scale=0.9)
        # 3 the clock: ~150 ms per frame for the pipeline (report: 150.7 ms, GPU)
        ma = kit.ramp(t, self.t_ms - 0.2, self.t_ms + 0.3)
        if ma > 0:
            v = 150.7 * kit.ease_out((t - self.t_ms) / 2.2)
            yb = 872
            nw = big_number(c, f"{v:.1f}", 80, yb + 40, 96, AMBER, ma)
            kit.text(c, x.L("ms / frame", "毫秒 / 帧"), 80 + max(nw, kit.text_w("150.7", kit.font("num", 96))) + 16, yb + 40, kit.F("semi", 30, x.lang, "ms"), AMBER, ma)
            s = x.L("OCR pipeline (RapidOCR + fuzzy substring match), GPU", "OCR 流水线（RapidOCR + 模糊子串匹配），GPU")
            kit.text(c, s, 600, yb + 38, kit.F("reg", 20, x.lang, s), MUTED, ma)
            # pipeline stages
            stg = [x.L("detect all text", "检测全部文字"), x.L("read every line", "逐行识别"), x.L("search", "搜索")]
            xx = 600
            for k, s in enumerate(stg):
                fa = kit.F("semi", 20, x.lang, s); wv = kit.text_w(s, fa) + 28
                lit = t > [self.t_det, self.t_read, self.t_search][k]
                kit.rrect(c, xx, yb - 20, wv, 36, 18, (20, 24, 32), ma, stroke=AMBER if lit else LINE, sw=1.3, sa=ma)
                kit.text(c, s, xx + 14, yb + 5, fa, INK if lit else MUTED, ma)
                xx += wv + (34 if k < 2 else 0)
                if k < 2: kit.text(c, "→", xx - 25, yb + 5, kit.font("semi", 20), MUTED, ma)
        # the miss: red tag on the nameplate, misread line
        if self.miss and t > self.t_miss:
            al = kit.ramp(t, self.t_miss + 0.5, self.t_miss + 0.9)
            q = cam.q(self.miss[0])
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(r, 14, 14), True)
            kit.polyline(c, q, RED, 2.5, al, closed=True, glow=8, dash=(10, 6))
            lab = x.L("MISSED", "漏检")
            fx = kit.F("title", 24, x.lang, lab)
            x0 = q[0][0]; y0 = min(p[1] for p in q) - 16
            tw = kit.text_w(lab, fx)
            kit.rrect(c, x0, y0 - 30, tw + 24, 36, 8, RED, al)
            kit.text(c, lab, x0 + 12, y0 - 4, fx, (20, 6, 8), al)
            # the second nameplate line, same style, was read as garbage: show it
            mis = next((l for l in self.lines if "Z" in l["text"] and "九" in l["text"]), None)
            if mis is not None:
                qq = cam.q(mis["quad"])
                yb2 = max(p[1] for p in qq) + 40
                s = x.L(f"read as “{mis['text']}”  (actually 九七战乙型)", f"识别成“{mis['text']}”（实为 九七战乙型）")
                kit.text(c, s, qq[0][0], yb2, kit.F("semi", 24, x.lang, s), RED, al, shadow=8)
            c.restore()
        c.drawImage(kit.vignette_img(0.35), 0, 0)


# ------------------------------------------------------------------ 3 IDEA
class Idea(Scene):
    """architecture built step by step on real data: glyphs -> tokens; frame -> backbone; per-pixel alignment;
    match map; four corners"""

    SRC_T = 144.4      # KSP frame with "Bill's Mun Rocket" fully visible
    PLAY_END = 146.8   # the subtitle fades out right after

    def __init__(self):
        super().__init__("idea", ["c1", "c2", "c3"], pre=0.6, gap=0.6, tail=2.2, xin=0.7, xstyle="wipe")

    def build(self):
        self.t_glyph = self.word("c1", "glyphs" if self.voice.lang == "en" else "字形")
        self.t_enc = self.word("c1", "encoded" if self.voice.lang == "en" else "只编码")
        self.t_bb = self.at("c2")
        self.t_align = self.word("c2", "aligned" if self.voice.lang == "en" else "对齐")
        self.t_match = self.at("c3")
        self.t_corner = self.word("c3", "corners" if self.voice.lang == "en" else "四个角点")
        self.t_sum = self.word("c3", "One network" if self.voice.lang == "en" else "一个网络")
        self.sfx = [(0.6, "type", 0.5), (self.t_glyph, "tick_burst", 0.4), (self.t_bb, "whoosh", 0.45),
                    (self.t_align, "shimmer", 0.6), (self.t_match, "swell", 0.5), (self.t_corner + 0.2, "lock", 0.8),
                    (self.t_sum, "hit", 0.6)]

    def open(self):
        z = media.npz(str(WORK / "maps" / "ksp_bill.npz"))
        self.pts = list(z["pts"]); self.match = z["match"]; self.att = z["att"]; self.scale = float(z["scale"])
        self.dets = json.loads(str(z["dets"]))
        self.vid = Video(media.SRC["ksp"])
        i = self._idx(self.SRC_T)
        rgb, _ = self.vid.frame(self.pts[i])
        self.frame = kit.to_image(rgb)
        self.fi = i
        # glyph tiles: each query character rendered to 32x32 grey, like the model's glyph renderer
        self.tiles = []
        tf = skia.Font(kit._typeface("NotoSansCJKsc-Medium.otf"), 26)
        for ch in QUERY:
            s = skia.Surface(32, 32); cc = s.getCanvas(); cc.clear(skia.Color(0, 0, 0))
            if ch.strip(): cc.drawString(ch, 16 - tf.measureText(ch) / 2, 25, tf, kit.paint(INK))
            self.tiles.append(s.makeImageSnapshot())
        self.heat = {}
        # camera: frame the subtitle's whole path over the window that is shown
        qs = [np.asarray(d["quad"]) for k, ds in enumerate(self.dets) if self.SRC_T - 1e-3 <= self.pts[k] <= self.PLAY_END
              for d in ds if d["score"] >= 0.5]
        allp = np.concatenate(qs) if qs else np.array([[600, 300], [1500, 700]])
        (x0, y0), (x1, y1) = allp.min(0), allp.max(0)
        self.cam_c = ((x0 + x1) / 2, (y0 + y1) / 2 + 40)
        fit = min(1040 / ((x1 - x0) * 1.25 + 200), 585 / ((y1 - y0) * 1.25 + 300))
        self.cam_z = max(1.0, fit / max(1040 / 1920, 585 / 1080))

    def close(self):
        self.vid.close()

    def _idx(self, t):
        return max(0, bisect.bisect_right(self.pts, t + 1e-6) - 1)

    def heat_img(self, i, kind):
        key = (i, kind)
        if key in self.heat: return self.heat[key]
        if kind == "match":
            m = self.match[i].astype(np.float32) / 255
            rgba = np.zeros(m.shape + (4,), np.uint8)
            colr = np.clip(np.stack([255 * np.ones_like(m), 150 + 105 * m, 60 + 195 * m ** 2], -1), 0, 255)
            rgba[..., :3] = colr; rgba[..., 3] = np.clip(m * 1.3, 0, 1) * 235
        else:
            a = self.att[i].astype(np.float32) / 255        # (L, h8, w8)
            ink = [k for k, ch in enumerate(QUERY) if ch.strip()]
            sub = a[ink]
            am = sub.argmax(0); mx = sub.max(0)
            cols = np.array([hue(j, len(ink)) for j in range(len(ink))], np.uint8)
            rgba = np.zeros(am.shape + (4,), np.uint8)
            rgba[..., :3] = cols[am]; rgba[..., 3] = (np.clip((mx - 0.08) / 0.5, 0, 1) * 230).astype(np.uint8)
        img = kit.to_image(np.ascontiguousarray(rgba))
        if len(self.heat) > 6: self.heat.clear()
        self.heat[key] = img
        return img

    def draw_map(self, c, cam, i, kind, a):
        img = self.heat_img(i, kind)
        h_in = 720 if kind == "match" else 720
        stride = 4 if kind == "match" else 8
        sw = img.width() * stride / self.scale; sh = img.height() * stride / self.scale
        p0 = cam.pt((0, 0)); p1 = cam.pt((sw, sh))
        p = skia.Paint(AntiAlias=True); p.setAlphaf(kit.clamp(a))
        p.setBlendMode(skia.BlendMode.kScreen if kind == "match" else skia.BlendMode.kSrcOver)
        c.drawImageRect(img, skia.Rect.MakeWH(img.width(), img.height()), skia.Rect(p0[0], p0[1], p1[0], p1[1]), kit.SAMPLING, p)

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG)); kit.grid(c, 0.03, 60)
        chapter(x, 2, "The idea", "思路")
        # -------- opening statement (before the glyphs arrive)
        ka = kit.ramp(t, 0.4, 1.0) * (1 - kit.ramp(t, self.t_glyph - 0.5, self.t_glyph))
        if ka > 0:
            l1 = x.L("Don't read the whole frame.", "不读整个画面，")
            l2 = x.L("Ask for one string.", "只问一串字。")
            kit.text(c, l1, W / 2, 560, kit.F("title", 64, x.lang, l1), MUTED, ka, align="c")
            kit.text(c, l2, W / 2, 650, kit.F("display", 76, x.lang, l2), INK, ka * kit.ramp(t, 0.9, 1.4), align="c",
                     glow=20, glow_a=0.12, glow_color=CYAN)
        # -------- query row (top)
        ty = 205
        typed = QUERY[: int(kit.clamp((t - 0.5) / 1.0) * len(QUERY) + 0.001)]
        fa = kit.ramp(t, 0.3, 0.6)
        kit.text(c, x.L("query", "查询"), 80, ty - 52, kit.F("semi", 18, x.lang, "q"), MUTED, fa, tracking=0.1)
        kit.rrect(c, 80, ty - 36, 470, 56, 10, PANEL, fa, stroke=AMBER, sw=1.5, sa=fa)
        kit.text(c, typed + ("▍" if t < 1.7 and int(t * 3) % 2 == 0 else ""), 100, ty + 2, kit.font("monob", 28), AMBER, fa)
        # glyph tiles fly out of the query box into a row
        gx0, gy = 600, ty - 30
        ts = 38; gap = 4
        g_a = kit.ramp(t, self.t_glyph - 0.2, self.t_glyph + 0.2)
        ink = [k for k, ch in enumerate(QUERY) if ch.strip()]
        for k, ch in enumerate(QUERY):
            p = kit.ease_out((t - self.t_glyph - 0.03 * k) / 0.45)
            if p <= 0: continue
            sx = 100 + k * 16.8; tx = gx0 + k * (ts + gap)
            xx = kit.lerp(sx, tx, p); yy = kit.lerp(ty - 20, gy, p)
            dst = skia.Rect.MakeXYWH(xx, yy, ts, ts)
            pp = skia.Paint(); pp.setAlphaf(p)
            c.drawImageRect(self.tiles[k], skia.Rect.MakeWH(32, 32), dst, skia.SamplingOptions(skia.FilterMode.kNearest), pp)
            kit.rrect(c, xx, yy, ts, ts, 3, None, stroke=LINE, sw=1, sa=p)
        if g_a > 0:
            kit.text(c, x.L("32×32 glyphs, one per character", "每个字符渲染成 32×32 字形"), gx0, gy + ts + 30,
                     kit.F("reg", 18, x.lang, "汉"), MUTED, g_a)
        # glyph encoder -> tokens
        e_a = kit.ramp(t, self.t_enc - 0.2, self.t_enc + 0.3)
        ex = gx0 + len(QUERY) * (ts + gap) + 30
        if e_a > 0:
            kit.text(c, "→", ex - 8, gy + 28, kit.font("semi", 24), MUTED, e_a)
            lab = x.L("glyph encoder", "字形编码器")
            fl = kit.F("semi", 18, x.lang, lab)
            bw = kit.text_w(lab, fl) + 28
            kit.rrect(c, ex + 22, gy - 1, bw, 40, 20, (20, 26, 36), e_a, stroke=VIOLET, sw=1.4, sa=e_a)
            kit.text(c, lab, ex + 22 + 14, gy + 25, fl, INK, e_a)
            tx0 = ex + 22 + bw + 22
            kit.text(c, "→", tx0 - 18, gy + 28, kit.font("semi", 24), MUTED, e_a)
            tx0 += 12
            for j, k in enumerate(ink):
                pj = kit.ease_out((t - self.t_enc - 0.03 * j) / 0.35)
                kit.dot(c, tx0 + j * 14, gy + 19, 5, hue(j, len(ink)), pj, glow=4)
            kit.text(c, x.L("tokens, once per query", "查询向量，每个查询只算一次"), tx0 - 12, gy + 62, kit.F("reg", 17, x.lang, "汉"), MUTED, e_a)
        # -------- frame + backbone (left), alignment / match on the frame
        fr = skia.Rect.MakeXYWH(80, 320, 1040, 585)
        t_play = self.dur - (self.PLAY_END - self.SRC_T)
        play = t > t_play
        if play:      # final beat: the clip plays live (1x) with the model's own maps, ending before the scene cut
            st = min(self.SRC_T + (t - t_play), self.PLAY_END)
            i = self._idx(st)
            img, _ = self.vid.image(self.pts[i])
        else:
            i = self.fi; img = self.frame
        fa2 = kit.ramp(t, self.t_bb - 0.3, self.t_bb + 0.3)
        if fa2 > 0:
            cam = Cam(1920, 1080, fr, self.cam_c[0], self.cam_c[1], self.cam_z)
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(fr, 12, 12), True)
            al_a = kit.ramp(t, self.t_align - 0.2, self.t_align + 0.5) * (1 - kit.ramp(t, self.t_match, self.t_match + 0.8) * 0.75)
            if play: al_a *= 1 - kit.ramp(t, t_play, t_play + 0.4)
            cam.draw(c, img, a=fa2, bright=kit.lerp(1.0, 0.55, max(al_a, kit.ramp(t, self.t_match, self.t_match + 0.5))))
            if al_a > 0: self.draw_map(c, cam, i, "att", al_a)
            m_a = kit.ramp(t, self.t_match, self.t_match + 1.0)
            if m_a > 0: self.draw_map(c, cam, i, "match", m_a * (0.9 if not play else 0.75))
            # corners: four dots fly from the match blob to the corners, the quad closes
            ds = self.dets[i]
            if ds and t > self.t_corner - 0.1:
                d = max(ds, key=lambda d: d["score"])
                q = cam.q(d["quad"])
                cx = sum(p[0] for p in q) / 4; cy = sum(p[1] for p in q) / 4
                pc = kit.ease_out((t - self.t_corner + 0.1) / 0.5)
                qq = [(kit.lerp(cx, p[0], pc), kit.lerp(cy, p[1], pc)) for p in q]
                for p in qq: kit.dot(c, p[0], p[1], 6, CYAN, 1, glow=6)
                if pc > 0.95:
                    kit.polyline(c, q, CYAN, 2.5, kit.ramp(t, self.t_corner + 0.35, self.t_corner + 0.6), closed=True, glow=8)
                    if not play or True:
                        s = f"{d['score']:.2f}"
                        kit.text(c, s, q[0][0], q[0][1] - 12, kit.font("monob", 20), CYAN, 1, shadow=5)
            c.restore()
            kit.rrect(c, fr.left(), fr.top(), fr.width(), fr.height(), 12, None, stroke=LINE, sw=1.5, sa=fa2)
            cap = x.L("KSP video, 1080p · the query's own maps from the final weights", "KSP 视频 1080p · 最终权重对这条查询输出的图")
            kit.text(c, cap, fr.left(), fr.bottom() + 32, kit.F("reg", 18, x.lang, cap), MUTED, fa2)
        # backbone stack (right of the frame)
        bx = 1180
        b_a = kit.ramp(t, self.t_bb, self.t_bb + 0.6) * (1 - kit.ramp(t, self.t_sum - 0.4, self.t_sum + 0.1))
        if b_a > 0:
            labs = [("stride 4", 1.0), ("stride 8", 0.72), ("stride 16", 0.5)]
            for k, (lab, s) in enumerate(labs):
                pk = kit.ease_out((t - self.t_bb - 0.18 * k) / 0.5)
                if pk <= 0: continue
                w0 = 420 * s; h0 = 236 * s
                x0 = bx + k * 105; y0 = 380 + k * 10 + (236 - h0) / 2
                m = skia.Matrix()
                srcp = [skia.Point(0, 0), skia.Point(1920, 0), skia.Point(1920, 1080), skia.Point(0, 1080)]
                dstp = [skia.Point(x0, y0 + 20 * s), skia.Point(x0 + w0 * 0.55, y0), skia.Point(x0 + w0 * 0.55, y0 + h0), skia.Point(x0, y0 + h0 + 20 * s)]
                m.setPolyToPoly(srcp, dstp)
                c.save(); c.concat(m)
                kit.draw_image(c, self.frame, skia.Rect(0, 0, 1920, 1080), a=pk * 0.9, blur=6 + 10 * k, bright=0.55, sat=0.2)
                c.restore()
                path = skia.Path(); path.addPoly(dstp, True)
                c.drawPath(path, kit.paint(BLUE, pk * 0.8, stroke=1.4))
                kit.text(c, lab, x0 + 2, 380 + 236 + 48, kit.font("mono", 15), MUTED, pk)
            lab = x.L("convolutional backbone", "卷积主干网络")
            kit.text(c, lab, bx, 336, kit.F("semi", 20, x.lang, lab), INK, b_a)
        # side notes for alignment / match / corners
        notes = [(self.t_align, x.L("every pixel → one character of the query", "每个像素 → 查询里的一个字符"), VIOLET),
                 (self.t_match, x.L("match map: is this the string?", "匹配图：这里是不是这串字"), AMBER),
                 (self.t_corner, x.L("4 corners per occurrence", "每处出现回归四个角点"), CYAN)]
        for k, (ta, s, colr) in enumerate(notes):
            na = kit.ramp(t, ta, ta + 0.4) * (1 - kit.ramp(t, self.t_sum - 0.3, self.t_sum + 0.2))
            yy = 640 + k * 58
            if na <= 0: continue
            kit.dot(c, bx + 8, yy - 8, 6, colr, na, glow=5)
            kit.text(c, s, bx + 28, yy, kit.F("semi", 22, x.lang, s), INK, na)
        # summary lockup
        sa = kit.ramp(t, self.t_sum, self.t_sum + 0.5)
        if sa > 0:
            items = [("1", x.L("network", "个网络")), ("1", x.L("pass", "次前向")), ("5.6M", x.L("parameters", "参数"))]
            yy = 470
            for k, (n, s) in enumerate(items):
                pk = kit.ease_out((t - self.t_sum - 0.15 * k) / 0.4)
                yk = yy + k * 110
                big_number(c, n, bx, yk, 90, CYAN, pk)
                kit.text(c, s, bx + 18 + kit.text_w(n, kit.font("num", 90)), yk - 6, kit.F("semi", 34, x.lang, s), INK, pk)
        c.drawImage(kit.vignette_img(0.3), 0, 0)


# ------------------------------------------------------------------ 4 DATA
class Data(Scene):
    """synthetic data wall, clean vs H.264, training dashboard"""

    def __init__(self):
        super().__init__("data", ["d1", "d2", "d3"], pre=0.6, gap=0.6, tail=1.6, xin=0.6, xstyle="fade")

    def build(self):
        self.t_wall = 0.0
        self.t_codec = self.at("d2")
        self.t_h264 = self.word("d2", "H 264" if self.voice.lang == "en" else "H 264")
        self.t_train = self.at("d3") - 0.3
        self.t_synth = self.word("d3", "synthetic" if self.voice.lang == "en" else "合成")
        self.sfx = [(0.2, "whoosh", 0.4), (self.t_codec - 0.2, "whoosh", 0.45), (self.t_h264, "glitch", 0.6),
                    (self.t_train, "whoosh", 0.4), (self.t_train + 0.4, "riser", 0.35)]

    def open(self):
        root = WORK / "synth"
        self.deg = sorted((root / "deg").glob("clip_*"))
        self.wall = []
        for d in self.deg[:24]:
            im = cv2.cvtColor(cv2.imread(str(d / "f0.png")), cv2.COLOR_BGR2RGB)
            lb = cv2.cvtColor(cv2.imread(str(d / "f0_label.png")), cv2.COLOR_BGR2RGB)
            self.wall.append((kit.to_image(cv2.resize(im, (640, 360), interpolation=cv2.INTER_AREA)),
                              kit.to_image(cv2.resize(lb, (640, 360), interpolation=cv2.INTER_AREA))))
        pick = "clip_00108"
        # the same rendered frame before / after a real H.264 round trip (prep/codec_demo.sh), and its labels
        self.clean = kit.to_image(cv2.cvtColor(cv2.imread(str(root / "clean" / pick / "f0.png")), cv2.COLOR_BGR2RGB))
        self.dirty = kit.to_image(cv2.cvtColor(cv2.imread(str(root / f"codec_{pick}.png")), cv2.COLOR_BGR2RGB))
        self.label = kit.to_image(cv2.cvtColor(cv2.imread(str(root / "clean" / pick / "f0_label.png")), cv2.COLOR_BGR2RGB))
        tc = json.loads((WORK / "train_curve.json").read_text())
        L = np.asarray(tc["loss"], float)
        k = 25; ker = np.ones(k) / k
        sm = np.convolve(np.pad(L[:, 1], k // 2, mode="edge"), ker, "valid")[: len(L)]
        self.loss = np.stack([L[:, 0], sm], 1)
        self.ksp = np.asarray(tc["evals"]["ksp_subs"], float)
        self.syn = np.asarray(tc["evals"]["synth_heldout"], float)

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        chapter(x, 3, "Training data", "训练数据")
        wall_a = 1 - kit.ramp(t, self.t_codec - 0.3, self.t_codec + 0.4)
        if wall_a > 0:
            # a tilted wall of synthetic frames drifting up; labels sweep across
            c.save()
            c.translate(W / 2, H / 2 + 40); c.rotate(-8); c.scale(1.08, 1.08); c.translate(-W / 2, -H / 2)
            cols, tw, th, gp = 5, 400, 225, 14
            off = (t * 38) % (th + gp)
            for k, (im, lb) in enumerate(self.wall):
                row, col = divmod(k, cols)
                xx = -120 + col * (tw + gp) + (row % 2) * 60
                yy = -200 + row * (th + gp) - off - t * 6
                if yy > H + 300: continue
                r = skia.Rect.MakeXYWH(xx, yy, tw, th)
                kit.draw_image(c, im, r, a=wall_a * kit.ramp(t, 0.05 * k, 0.05 * k + 0.4))
                sweep = kit.clamp((t * 260 - (xx + yy * 0.6)) / 300)
                if sweep > 0:
                    c.save(); c.clipRect(skia.Rect(xx, yy, xx + tw * sweep, yy + th))
                    kit.draw_image(c, lb, r, a=wall_a * 0.95); c.restore()
                kit.rrect(c, xx, yy, tw, th, 4, None, stroke=LINE, sw=1, sa=wall_a)
            c.restore()
            kit.vgrad(c, 0, 360, BG, 0.95, BG, 0.0); kit.vgrad(c, 700, H, BG, 0.0, BG, 0.95)
            # kinetic type
            s1 = x.L("Trained from scratch", "从零训练")
            s2 = x.L("0 pretrained weights · 0 hand-labelled training frames", "0 预训练权重 · 0 张人工标注的训练帧")
            a1 = kit.ramp(t, 0.5, 1.1) * wall_a
            kit.text(c, s1, W / 2, 450, kit.F("display", 92, x.lang, s1), INK, a1, align="c", shadow=20, tracking=-0.01)
            kit.text(c, s2, W / 2, 520, kit.F("semi", 30, x.lang, s2), CYAN, kit.ramp(t, 1.2, 1.8) * wall_a, align="c", shadow=12)
            s3 = x.L("synthetic text over game footage, rendered on the fly", "在游戏录像上实时合成文字")
            kit.text(c, s3, W / 2, 570, kit.F("reg", 24, x.lang, s3), MUTED, kit.ramp(t, 1.6, 2.2) * wall_a, align="c", shadow=10)
        # -------- clean vs H.264
        ca = kit.ramp(t, self.t_codec - 0.2, self.t_codec + 0.4) * (1 - kit.ramp(t, self.t_train - 0.3, self.t_train + 0.3))
        if ca > 0:
            r = skia.Rect.MakeXYWH(160, 170, 1600, 720)
            # zoom into a region with small text so the codec damage is visible
            zt = kit.ease_io((t - self.t_codec) / 4.0)
            cam = Cam(1280, 720, r, 640, kit.lerp(360, 520, zt), kit.lerp(1.0, 1.25, zt))
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(r, 12, 12), True)
            cam.draw(c, self.clean, a=ca, hq=False)
            wipe = kit.ease_io((t - self.t_h264 + 0.3) / 0.9)
            if wipe > 0:
                c.save(); c.clipRect(skia.Rect(r.left(), r.top(), r.left() + r.width() * wipe, r.bottom()))
                cam.draw(c, self.dirty, a=ca, hq=False)
                c.restore()
                xw = r.left() + r.width() * wipe
                c.drawRect(skia.Rect(xw - 1.5, r.top(), xw + 1.5, r.bottom()), kit.paint(CYAN, ca))
            la = kit.ramp(t, self.t_h264 + 1.3, self.t_h264 + 1.8)
            if la > 0: cam.draw(c, self.label, a=ca * la * 0.9, hq=False)
            c.restore()
            kit.rrect(c, r.left(), r.top(), r.width(), r.height(), 12, None, stroke=LINE, sw=1.5, sa=ca)
            l1 = x.L("rendered", "渲染原样"); l2 = x.L("after real H.264 (low bitrate)", "经过真实 H.264 低码率压缩")
            kit.text(c, l1, r.right() - 24, r.top() + 44, kit.F("semi", 24, x.lang, l1), INK, ca * (1 - kit.ramp(t, self.t_h264, self.t_h264 + 0.6)), align="r", shadow=8)
            kit.text(c, l2, r.left() + 24, r.top() + 44, kit.F("semi", 24, x.lang, l2), CYAN, ca * kit.ramp(t, self.t_h264, self.t_h264 + 0.6), shadow=8)
            l3 = x.L("exact per-character labels survive the codec", "逐字符的精确标签，压缩后依然成立")
            kit.text(c, l3, r.left(), r.bottom() + 40, kit.F("reg", 21, x.lang, l3), MUTED, ca * la)
        # -------- training dashboard
        da = kit.ramp(t, self.t_train, self.t_train + 0.5)
        if da > 0:
            self.dashboard(x, da)
        c.drawImage(kit.vignette_img(0.3), 0, 0)

    def dashboard(self, x: Ctx, da: float):
        c, t = x.c, x.t
        r = skia.Rect.MakeXYWH(80, 170, 1080, 640)
        kit.rrect(c, r.left(), r.top(), r.width(), r.height(), 14, PANEL, da * 0.9, stroke=LINE, sw=1.2, sa=da)
        p = kit.ease_io((t - self.t_train - 0.2) / 3.2)
        step = 180000 * p
        title = x.L("final run · training loss (smoothed)", "最终一轮 · 训练损失（平滑）")
        kit.text(c, title, r.left() + 30, r.top() + 46, kit.F("semi", 22, x.lang, title), MUTED, da)
        big_number(c, f"{int(step):,}", r.right() - 30, r.top() + 58, 54, INK, da, align="r")
        kit.text(c, x.L("steps", "步"), r.right() - 30, r.top() + 90, kit.F("reg", 18, x.lang, "s"), MUTED, da, align="r")
        gx0, gy0, gw, gh = r.left() + 60, r.top() + 130, r.width() - 110, 300
        lmin, lmax = 2.6, 7.5
        for v in (3, 4, 5, 6, 7):
            yy = gy0 + gh * (1 - (v - lmin) / (lmax - lmin))
            c.drawLine(gx0, yy, gx0 + gw, yy, kit.paint(LINE, da * 0.7, stroke=1))
            kit.text(c, f"{v}", gx0 - 14, yy + 6, kit.font("mono", 14), DIM, da, align="r")
        pts = [(gx0 + gw * s / 180000, gy0 + gh * (1 - (min(lmax, l) - lmin) / (lmax - lmin))) for s, l in self.loss[::4] if s <= step]
        if len(pts) > 1:
            kit.polyline(c, pts, AMBER, 2.2, da, glow=6, glow_a=0.35)
            kit.dot(c, pts[-1][0], pts[-1][1], 5, AMBER, da, glow=6)
        # in-loop eval: subtitles AP@IoU0.7 (EMA weights)
        ey0 = gy0 + gh + 60; eh = 110
        lab = x.L("in-loop eval · KSP subtitles AP@IoU0.7", "训练内评测 · KSP 字幕 AP@IoU0.7")
        kit.text(c, lab, gx0, ey0 - 14, kit.F("reg", 17, x.lang, lab), MUTED, da)
        c.drawLine(gx0, ey0 + eh, gx0 + gw, ey0 + eh, kit.paint(LINE, da, stroke=1))
        ep = [(gx0 + gw * s / 180000, ey0 + eh * (1 - ap7)) for s, ap5, ap7 in self.ksp if s <= step]
        if ep:
            kit.polyline(c, [(gx0, ey0 + eh)] + ep, CYAN, 2, da, glow=5, glow_a=0.3)
            for p_ in ep: kit.dot(c, p_[0], p_[1], 3.5, CYAN, da)
        kit.text(c, "0", gx0 - 14, ey0 + eh + 5, kit.font("mono", 14), DIM, da, align="r")
        kit.text(c, "1", gx0 - 14, ey0 + 5, kit.font("mono", 14), DIM, da, align="r")
        # stat tiles
        tiles = [("180,000", x.L("steps", "步")), (x.L("5.6 M", "560"), x.L("parameters", "万参数")),
                 ("0", x.L("pretrained weights", "预训练权重")), ("100 %", x.L("synthetic training data", "合成训练数据"))]
        for k, (n, s) in enumerate(tiles):
            tk = self.t_train + 0.6 + 0.35 * k
            if k == 3: tk = self.t_synth
            pk = kit.ease_out((t - tk) / 0.45)
            if pk <= 0: continue
            yy = 170 + k * 162
            xx = 1210 + (1 - pk) * 40
            kit.rrect(c, xx, yy, 630, 142, 14, PANEL, da * pk * 0.9, stroke=CYAN if k == 3 else LINE, sw=1.4, sa=da * pk)
            big_number(c, n, xx + 30, yy + 84, 62, CYAN if k in (0, 3) else INK, da * pk)
            kit.text(c, s, xx + 30, yy + 120, kit.F("semi", 22, x.lang, s), MUTED, da * pk)


# ------------------------------------------------------------------ 5 EVAL (real footage, coverage, corner error)
class Eval(Scene):
    def __init__(self):
        super().__init__("eval", ["e1", "e2", "e3"], pre=0.6, gap=0.55, tail=1.2, xin=0.6, xstyle="fade")

    def build(self):
        self.t_cov = self.at("e2") - 0.4
        self.t_280 = self.word("e2", "280")
        self.t_zero = self.word("e2", "Zero" if self.voice.lang == "en" else "零漏检")
        self.t_corner = self.at("e3") - 0.3
        self.sfx = [(self.t_cov, "whoosh", 0.45), (self.t_280, "count", 0.6), (self.t_zero, "hit", 0.5),
                    (self.t_corner, "whoosh", 0.4), (self.t_corner + 1.0, "lock", 0.6)]

    def open(self):
        d = WORK / "e2e" / "mask_215"
        dm = Demo.__new__(Demo)
        dm.traces = media.load_traces(d / "traces.jsonl"); dm.t0 = dm.traces[0]["pts"]; dm.t_end = dm.traces[-1]["pts"]
        dm.out = Video(d / "out.mp4", src_offset=dm.t0, post=wt_post); dm.src = None; dm._tp = [r["pts"] for r in dm.traces]
        self.demo = dm
        ts, ps = [], []
        for r in dm.traces:
            ws = [it for it in r["items"] if it["quad"][0][0] < 860]
            ts.append(r["pts"]); ps.append(np.asarray(ws[0]["quad"]).mean(0) if ws else (np.nan, np.nan))
        self.path = smooth_path(ts, ps, 0.5)
        self.ksp = Demo("replace_ksp", "ksp")
        # filmstrip for e1: labelled real frames (KSP shows its GT quads; the case frames are shown redacted)
        idx = [json.loads(l) for l in open(media.QTS / "data/eval/ksp_subs/index.jsonl")]
        pick = [r for r in idx if any(q["spans"] for q in r["queries"])][::40][:8]
        self.strip = []
        for r in pick:
            im = cv2.cvtColor(cv2.imread(str(media.QTS / "data/eval/ksp_subs" / r["image"])), cv2.COLOR_BGR2RGB)
            for q in r["queries"]:
                for s in q["spans"]:
                    cv2.polylines(im, [np.round(np.asarray(s["quad"])).astype(np.int32)], True, (54, 232, 214), 3, cv2.LINE_AA)
            self.strip.append(kit.to_image(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)))
        cidx = [json.loads(l) for l in open(media.QTS / "data/eval/case_p2_tneg/index.jsonl")]
        cpick = [r for r in cidx if any(q["spans"] for q in r["queries"])][::20][:8]
        self.cstrip = []
        for r in cpick:
            im = cv2.cvtColor(cv2.imread(str(media.QTS / "data/eval/case_p2_tneg" / r["image"])), cv2.COLOR_BGR2RGB)
            quads = [s["quad"] for q in r["queries"] for s in q["spans"]]
            im = media.redact_quads(media.privacy_wt(im), quads, grow=0.5)
            for qd in quads:
                cv2.polylines(im, [np.round(np.asarray(qd)).astype(np.int32)], True, (54, 232, 214), 3, cv2.LINE_AA)
            self.cstrip.append(kit.to_image(cv2.resize(im, (480, 270), interpolation=cv2.INTER_AREA)))

    def close(self):
        self.demo.out.close(); self.ksp.close()

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        e1a = 1 - kit.ramp(t, self.t_cov, self.t_cov + 0.5)
        if e1a > 0:
            kit.grid(c, 0.025, 60)
            for row, (strip, lab, col_) in enumerate([(self.cstrip, x.L("case recording · 280 hand-labelled target instances", "案例录像 · 280 个人工标注的目标实例"), CYAN),
                                                     (self.strip, x.L("KSP subtitles · 1,090 hand-labelled instances", "KSP 字幕 · 1,090 个人工标注实例"), CYAN)]):
                yy = 230 + row * 360
                off = (t * 60 * (1 if row == 0 else -1)) % 494
                for k in range(-1, 6):
                    im = strip[(k + row * 3) % len(strip)]
                    xx = k * 494 - off + (247 if row else 0) - 200
                    kit.draw_image(c, im, skia.Rect.MakeXYWH(xx, yy, 480, 270), a=e1a * kit.ramp(t, 0.2 + 0.08 * k, 0.6 + 0.08 * k))
                kit.text(c, lab, 80, yy - 20, kit.F("semi", 24, x.lang, lab), INK, e1a * kit.ramp(t, 0.4, 0.9), shadow=8)
            s = x.L("QTS and the OCR baseline: same frames, same scorer, same threshold", "QTS 与 OCR 基线：同一批帧、同一个打分器、同一个阈值")
            kit.text(c, s, W / 2, 960, kit.F("semi", 26, x.lang, s), CYAN, e1a * kit.ramp(t, 1.2, 1.8), align="c")
            chapter(x, 4, "Evaluation", "评测", a=e1a)
        # ---- coverage on the case recording
        ca = kit.ramp(t, self.t_cov, self.t_cov + 0.5) * (1 - kit.ramp(t, self.t_corner, self.t_corner + 0.5))
        if ca > 0:
            st = 216.0 + (t - self.t_cov)
            img, i = self.demo.out.image(st)
            cx, cy = self.path(st)
            if np.isnan(cx): cx, cy = 640, 360
            z = 1.25 + 0.15 * kit.clamp((t - self.t_cov) / 8)
            cam = Cam(1280, 720, skia.Rect(0, 0, W, H), kit.lerp(640, cx, 0.6), kit.lerp(360, cy, 0.6), z)
            cam.draw(c, img, a=ca, bright=0.9)
            c.drawImage(kit.vignette_img(0.6), 0, 0)
            bracket_items(c, cam, self.demo.items(st), ca, t, lang=x.lang)
            # pipeline chips
            stg = [x.L("detect", "检测"), x.L("track", "跟踪"), x.L("margin", "边距"), x.L("mosaic", "马赛克")]
            xx = 80
            for k, s in enumerate(stg):
                f_ = kit.F("semi", 21, x.lang, s); wv = kit.text_w(s, f_) + 30
                pk = kit.ramp(t, self.t_cov + 0.5 + 0.25 * k, self.t_cov + 0.8 + 0.25 * k) * ca
                kit.rrect(c, xx, 70, wv, 40, 20, (10, 14, 20), pk * 0.85, stroke=CYAN, sw=1.3, sa=pk)
                kit.text(c, s, xx + 15, 97, f_, INK, pk)
                xx += wv + 12
                if k < 3: kit.text(c, "→", xx - 2, 97, kit.font("semi", 20), MUTED, pk); xx += 24
            # counters
            pa = kit.ramp(t, self.t_280 - 0.2, self.t_280 + 0.3) * ca
            if pa > 0:
                kit.rrect(c, 1310, 610, 530, 290, 18, (8, 11, 16), pa * 0.82, stroke=LINE, sw=1.2, sa=pa)
                n = int(round(280 * kit.ease_out((t - self.t_280) / 1.4)))
                big_number(c, f"{n}", 1350, 730, 104, CYAN, pa)
                big_number(c, "/ 280", 1350 + kit.text_w(f"{n}", kit.font("num", 104)) + 14, 730, 52, MUTED, pa)
                s = x.L("target instances covered ≥ 90 %", "个目标实例盖住 ≥ 90%")
                kit.text(c, s, 1352, 776, kit.F("semi", 24, x.lang, s), INK, pa)
                za = kit.ramp(t, self.t_zero - 0.1, self.t_zero + 0.3) * ca
                big_number(c, "0", 1350, 866, 64, CYAN, za)
                s2 = x.L("missed", "漏检")
                kit.text(c, s2, 1400, 862, kit.F("semi", 26, x.lang, s2), INK, za)
            footnote(x, "Full pipeline as shipped (qts.apply defaults) · masked footage: the product's own output",
                     "整条流程，qts.apply 默认参数 · 画面里的马赛克就是成品输出", ca, y=150)
        # ---- corner error close-up on a subtitle
        ka = kit.ramp(t, self.t_corner, self.t_corner + 0.5)
        if ka > 0:
            st = 145.6
            img, i = self.ksp.src.image(st)
            items = [it for it in self.ksp.items(st) if it["query"] == QUERY]
            dets = self._raw_det(st)
            r = skia.Rect(0, 0, W, H)
            zt = kit.ease_io((t - self.t_corner) / 1.6)
            q0 = np.asarray(dets["quad"]) if dets else np.asarray(items[0]["quad"]) if items else np.array([[900, 80], [1500, 80], [1500, 160], [900, 160]])
            cam = Cam(1920, 1080, r, kit.lerp(960, q0[:, 0].mean(), zt), kit.lerp(540, q0[:, 1].mean() + 60, zt), kit.lerp(1.0, 2.0, zt))
            cam.draw(c, img, a=ka, bright=0.75)
            if dets:
                q = cam.q(dets["quad"])
                kit.polyline(c, q, CYAN, 2, ka, closed=True, glow=6)
                hgt = np.linalg.norm(np.asarray(q[3]) - np.asarray(q[0]))
                for p in q:
                    kit.dot(c, p[0], p[1], 5, CYAN, ka)
                    c.drawCircle(p[0], p[1], 0.1 * hgt, kit.paint(AMBER, ka * kit.ramp(t, self.t_corner + 1.0, self.t_corner + 1.4), stroke=1.6))
                lab = x.L("circle = 0.1 × text height", "圆 = 0.1 倍字高")
                kit.text(c, lab, q[3][0], q[3][1] + 46, kit.F("semi", 22, x.lang, lab), AMBER, ka * kit.ramp(t, self.t_corner + 1.1, self.t_corner + 1.5), shadow=8)
            pa = ka * kit.ramp(t, self.t_corner + 1.2, self.t_corner + 1.7)
            kit.vgrad(c, H - 420, H, BG, 0.0, BG, 0.92 * pa)
            for k, (v, s) in enumerate([("0.098", x.L("game recording", "游戏录像")), ("0.089", x.L("subtitles", "字幕"))]):
                xx = 80 + k * 420
                big_number(c, v, xx, 880, 96, CYAN, pa)
                kit.text(c, s, xx + 4, 920, kit.F("semi", 24, x.lang, s), INK, pa)
            s = x.L("mean corner error, in text heights (line: ≤ 0.10)", "平均角点误差，单位为字高（硬线：≤ 0.10）")
            kit.text(c, s, 940, 880, kit.F("reg", 22, x.lang, s), MUTED, pa)

    def _raw_det(self, st):
        z = media.npz(str(WORK / "maps" / "ksp_bill.npz"))
        pts = list(z["pts"]); i = max(0, bisect.bisect_right(pts, st + 1e-6) - 1)
        ds = json.loads(str(z["dets"]))[i]
        return max(ds, key=lambda d: d["score"]) if ds else None


# ------------------------------------------------------------------ 6 REPLACE + baseline
class Replace(Scene):
    def __init__(self):
        super().__init__("replace", ["f1", "f2"], pre=0.5, gap=0.7, tail=1.4, xin=0.6, xstyle="wipe")

    def build(self):
        self.t_side = self.at("f2") - 0.4
        self.t_bars = self.word("f2", "0.999") - 0.2
        self.sfx = [(0.5, "whoosh", 0.4), (self.t_side, "whoosh", 0.45), (self.t_bars, "count", 0.6)]

    def open(self):
        self.demo = Demo("replace_ksp", "ksp")
        self.iou = {int(r["frame"]): r for r in json.loads((WORK / "ksp_iou.json").read_text())}
        self.vid2 = Video(media.SRC["ksp"])

    def close(self):
        self.demo.close(); self.vid2.close()

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        fa = 1 - kit.ramp(t, self.t_side, self.t_side + 0.5)
        if fa > 0:
            # the product's output full frame (qts.apply replace), the original as picture-in-picture
            st = min(141.0 + t, 148.4)
            before, _ = self.demo.src.image(st)
            after, _ = self.demo.out.image(st)
            mr = skia.Rect.MakeXYWH(560, 150, 1280, 720)   # main window: the bottom band stays free for the narration subtitles
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(mr, 12, 12), True)
            Cam(1920, 1080, mr).draw(c, after, a=fa)
            c.restore()
            kit.rrect(c, mr.left(), mr.top(), mr.width(), mr.height(), 12, None, stroke=CYAN, sw=1.5, sa=fa * 0.7)
            kit.text(c, x.L("QTS · REPLACED", "QTS · 替换后"), mr.left(), mr.top() - 18, kit.F("semi", 22, x.lang, "Q"), CYAN, fa,
                     tracking=0.1 if x.lang == "en" else 0)
            pa = fa * kit.ramp(t, 0.4, 1.0)
            pr = skia.Rect.MakeXYWH(80, 300, 440, 248)
            kit.rrect(c, pr.left() - 3, pr.top() - 3, pr.width() + 6, pr.height() + 6, 12, (8, 11, 16), pa)
            pc = Cam(1920, 1080, pr)
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(pr, 10, 10), True)
            pc.draw(c, before, a=pa)
            items = self.demo.items(st)
            for it in items:
                kit.polyline(c, pc.q(it["quad"]), CYAN, 1.6, pa, closed=True, glow=3)
            c.restore()
            kit.rrect(c, pr.left(), pr.top(), pr.width(), pr.height(), 10, None, stroke=LINE, sw=1.5, sa=pa)
            kit.text(c, x.L("ORIGINAL · tracked quads", "原片 · 跟踪到的四角点"), pr.left(), pr.top() - 16,
                     kit.F("semi", 20, x.lang, "汉"), INK, pa)
            # the active mapping, under the inset
            REPL = {"a lot of power": "动力十足", "Bill": "比尔", QUERY: ZH_REPL, "Bob's Mun rocket": "鲍勃的 Mun 火箭"}
            qs = [it["query"] for it in items if it["query"] in REPL]
            if qs:
                qn = QUERY if QUERY in qs else max(qs, key=len)
                fq = kit.font("monob", 22); fz = kit.F("semi", 24, "zh", REPL[qn])
                w1 = kit.text_w(qn, fq)
                ww = w1 + kit.text_w(REPL[qn], fz) + 100
                kit.rrect(c, 80, 580, ww, 50, 25, (8, 11, 16), pa * 0.88, stroke=LINE, sw=1.2, sa=pa)
                kit.text(c, qn, 102, 613, fq, AMBER, pa)
                kit.text(c, "→", 102 + w1 + 18, 613, kit.font("semi", 22), MUTED, pa)
                kit.text(c, REPL[qn], 102 + w1 + 56, 614, fz, INK, pa)
            chapter(x, 5, "Subtitle replacement", "字幕替换", a=fa)
            footnote(x, "KSP video by Kerbas (YouTube J6ZHrNRN6UQ) · full frame: qts.apply replace output",
                     "KSP 视频作者 Kerbas（YouTube J6ZHrNRN6UQ）· 大画面为 qts.apply replace 成品", fa, y=92)
        # ---- side by side with the OCR baseline
        sa = kit.ramp(t, self.t_side, self.t_side + 0.5)
        if sa > 0:
            chapter(x, 5, "Against the OCR baseline", "对比 OCR 基线", a=sa)
            tt = t - self.t_side
            st = min(141.05 + tt, 148.6)     # ksp_a, every frame hand-labelled; plays once at 1x, then holds
            img, _ = self.vid2.image(st)
            fno = int(round(st * 30))
            row = self.iou.get(fno)
            for k, (name, colr, lab) in enumerate([("ocr", RED, x.L("OCR baseline", "OCR 基线")), ("qts", CYAN, "QTS")]):
                r = skia.Rect.MakeXYWH(80 + k * 900, 170, 860, 484)
                cam = Cam(1920, 1080, r)
                c.save(); c.clipRRect(skia.RRect.MakeRectXY(r, 12, 12), True)
                cam.draw(c, img, a=sa, bright=0.8)
                if row:
                    for g in row["gt"]:   # the hand label, faint white
                        kit.polyline(c, cam.q([(p_[0] * 1.5, p_[1] * 1.5) for p_ in g["quad"]]), INK, 1.2, sa * 0.45, closed=True, dash=(6, 5))
                    best = {}
                    for d in row[name]:
                        if d["q"] not in best or d["iou"] > best[d["q"]]["iou"]: best[d["q"]] = d
                    for d in best.values():
                        if d["iou"] <= 0: continue
                        q = cam.q([(p_[0] * 1.5, p_[1] * 1.5) for p_ in d["quad"]])
                        good = d["iou"] >= 0.7
                        kit.polyline(c, q, colr, 2.2, sa, closed=True, glow=4)
                        tag = f"IoU {d['iou']:.2f}"
                        ft = kit.font("monob", 17)
                        x0 = min(p_[0] for p_ in q); y0 = max(p_[1] for p_ in q) + 8
                        if y0 + 30 > r.bottom(): y0 = min(p_[1] for p_ in q) - 34
                        tw = kit.text_w(tag, ft) + 14
                        kit.rrect(c, x0, y0, tw, 26, 6, colr if good else (40, 14, 18), sa * 0.9)
                        kit.text(c, tag, x0 + 7, y0 + 19, ft, (8, 10, 14) if good else RED, sa)
                c.restore()
                kit.rrect(c, r.left(), r.top(), r.width(), r.height(), 12, None, stroke=colr, sw=1.5, sa=sa * 0.8)
                kit.text(c, lab, r.left(), r.top() - 18, kit.F("semi", 26, x.lang, lab), colr, sa)
            leg = x.L("dashed = hand label · tag = IoU with it (pass ≥ 0.70)", "虚线 = 人工标注 · 标签 = 与标注的 IoU（≥ 0.70 算对）")
            kit.text(c, leg, W - 80, 690, kit.F("reg", 18, x.lang, leg), MUTED, sa, align="r")
            # bars
            ba = kit.ramp(t, self.t_bars - 0.2, self.t_bars + 0.3)
            if ba > 0:
                p = kit.ease_out((t - self.t_bars) / 1.2)
                y0 = 730
                lab = x.L("AP at IoU ≥ 0.7 (strict box fit) · KSP subtitles", "AP，IoU ≥ 0.7（框要贴合）· KSP 字幕")
                kit.text(c, lab, 80, y0 - 22, kit.F("semi", 22, x.lang, lab), MUTED, ba)
                for k, (name, v, colr) in enumerate([("QTS", 0.999, CYAN), (x.L("OCR baseline", "OCR 基线"), 0.114, RED)]):
                    yy = y0 + k * 92
                    kit.text(c, name, 80, yy + 44, kit.F("semi", 26, x.lang, name), INK, ba)
                    bw = 1150 * v * p
                    kit.rrect(c, 330, yy + 10, 1150, 46, 8, (20, 24, 32), ba)
                    kit.rrect(c, 330, yy + 10, max(8, bw), 46, 8, colr, ba * 0.9)
                    big_number(c, f"{v * p:.3f}", 330 + max(8, bw) + 20, yy + 50, 44, colr, ba)
                s = x.L("At IoU ≥ 0.5 the baseline does find them (0.913): its boxes are loose, not missing.",
                        "IoU ≥ 0.5 时基线也能找到（0.913）：差在框不准，不是找不到。")
                kit.text(c, s, 80, 930, kit.F("reg", 21, x.lang, s), MUTED, ba * kit.ramp(t, self.t_bars + 1.2, self.t_bars + 1.8))


# ------------------------------------------------------------------ 7 FUZZY
class Fuzzy(Scene):
    VARIANTS = [("Bill's Mun Rokcet", (13, 14), "swap", "相邻换位"), ("Bill's Mun Racket", (12, 12), "substitute", "替换一个字"),
                ("Bill's Mn Rocket", (7, 8), "delete", "少一个字"), ("Bill's Munn Rocket", (10, 10), "insert", "多一个字")]

    def __init__(self):
        super().__init__("fuzzy", ["g1"], pre=0.5, gap=0.5, tail=1.4, xin=0.6, xstyle="fade")

    def build(self):
        self.t_bars = self.word("g1", "93.3" if self.voice.lang == "en" else "命中率")
        self.sfx = [(0.4, "whoosh", 0.4), (1.0, "lock", 0.5), (self.t_bars, "count", 0.6)]

    def open(self):
        self.vid = Video(media.SRC["ksp"])
        self.dets = []
        for k in range(1, 5):
            d = {}
            for l in open(WORK / "fuzzy" / f"v{k}" / "dets.jsonl"):
                r = json.loads(l)
                d[round(r["pts"], 4)] = [dd for dd in r["dets"] if dd["score"] >= 0.5]
            self.dets.append(d)
        self.pts = sorted(self.dets[0])
        ts, ps = [], []
        for l in open(WORK / "fuzzy" / "v0" / "dets.jsonl"):
            r = json.loads(l)
            ds = [dd for dd in r["dets"] if dd["score"] >= 0.5]
            ts.append(r["pts"]); ps.append(np.asarray(max(ds, key=lambda d: d["score"])["quad"]).mean(0) if ds else (np.nan, np.nan))
        self.path = smooth_path(ts, ps, 0.35)

    def close(self):
        self.vid.close()

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        chapter(x, 6, "One edit away", "差一个字")
        st = min(143.8 + t, 145.8)
        img, _ = self.vid.image(st)
        i = max(0, bisect.bisect_right(self.pts, st + 1e-6) - 1)
        key = self.pts[i]
        ga = kit.ramp(t, 0.2, 0.7) * (1 - 0.6 * kit.ramp(t, self.t_bars - 0.3, self.t_bars + 0.3))
        for k, (q, (e0, e1), en, zh) in enumerate(self.VARIANTS):
            row, col_ = divmod(k, 2)
            r = skia.Rect.MakeXYWH(80 + col_ * 890, 175 + row * 405, 870, 330)
            cx, cy = self.path(st)
            cam = Cam(1920, 1080, r, cx, cy, 1.15)
            c.save(); c.clipRRect(skia.RRect.MakeRectXY(r, 10, 10), True)
            cam.draw(c, img, a=ga, bright=0.85)
            for d in self.dets[k].get(key, []):
                qq = cam.q(d["quad"])
                kit.polyline(c, qq, CYAN, 2.2, ga, closed=True, glow=5)
                kit.text(c, f"{d['score']:.2f}", qq[0][0], qq[3][1] + 26, kit.font("monob", 18), CYAN, ga, shadow=5)
            c.restore()
            kit.rrect(c, r.left(), r.top(), r.width(), r.height(), 10, None, stroke=LINE, sw=1.2, sa=ga)
            # the query with the edited characters in amber
            fq = kit.font("monob", 24); xx = r.left(); yy = r.top() - 16
            for j, ch in enumerate(q):
                colr = AMBER if e0 <= j <= e1 else INK
                kit.text(c, ch, xx, yy, fq, colr, ga); xx += fq.measureText(ch)
            kind = x.L(en, zh)
            kit.text(c, kind, r.right(), yy, kit.F("reg", 19, x.lang, kind), MUTED, ga, align="r")
        ba = kit.ramp(t, self.t_bars - 0.2, self.t_bars + 0.3)
        if ba > 0:
            kit.rrect(c, 360, 380, 1200, 360, 20, (8, 11, 16), ba * 0.92, stroke=LINE, sw=1.2, sa=ba)
            s = x.L("one-edit variants of the target name that still hit · case recording", "目标名字只差一处编辑的变体，照样命中 · 案例录像")
            kit.text(c, s, W / 2, 440, kit.F("semi", 24, x.lang, s), MUTED, ba, align="c")
            p = kit.ease_out((t - self.t_bars) / 1.2)
            for k, (name, v, colr) in enumerate([("QTS", 93.3, CYAN), (x.L("OCR baseline", "OCR 基线"), 75.4, RED)]):
                yy = 500 + k * 110
                kit.text(c, name, 420, yy + 46, kit.F("semi", 28, x.lang, name), INK, ba)
                kit.rrect(c, 680, yy + 12, 600, 48, 8, (20, 24, 32), ba)
                kit.rrect(c, 680, yy + 12, 600 * v / 100 * p, 48, 8, colr, ba * 0.9)
                big_number(c, f"{v * p:.1f}%", 1500, yy + 54, 52, colr, ba, align="r")
            fn = x.L("765 / 820 vs 618 / 820 variants (substitute, confusable, swap, insert, delete)", "765 / 820 对 618 / 820 个变体（替换、形近字、换位、插入、删除）")
            kit.text(c, fn, W / 2, 712, kit.F("reg", 19, x.lang, fn), DIM, ba, align="c")


# ------------------------------------------------------------------ 8 SPEED
class Speed(Scene):
    def __init__(self):
        super().__init__("speed", ["h1"], pre=0.5, gap=0.5, tail=1.6, xin=0.6, xstyle="fade")

    def build(self):
        self.t_qts = self.word("h1", "13.9")
        self.t_ocr = self.word("h1", "OCR")
        self.sfx = [(0.3, "whoosh", 0.4), (self.t_qts, "count", 0.6), (self.t_ocr, "count", 0.5)]

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG)); kit.grid(c, 0.025, 60)
        chapter(x, 7, "Deployment", "部署")
        a = kit.ramp(t, 0.2, 0.7)
        s = x.L("One second of 60 fps video", "60 fps 视频的一秒")
        kit.text(c, s, 80, 210, kit.F("title", 40, x.lang, s), INK, a)
        s2 = x.L("each slot is one frame: 16.7 ms", "每格是一帧：16.7 毫秒")
        kit.text(c, s2, 80, 252, kit.F("reg", 22, x.lang, s2), MUTED, a)
        X0, X1 = 80, 1840; slot = (X1 - X0) / 60
        rows = [(x.L("QTS · Mac mini M4 Neural Engine · Core ML fp16", "QTS · Mac mini M4 神经引擎 · Core ML fp16"), 14.3, CYAN, self.t_qts, "13.9–14.3 ms"),
                (x.L("OCR pipeline · GPU", "OCR 流水线 · GPU"), 150.7, RED, self.t_ocr, "≈ 150 ms")]
        for k, (lab, ms, colr, t0, num) in enumerate(rows):
            yy = 350 + k * 250
            ra = kit.ramp(t, t0 - 0.4, t0)
            kit.text(c, lab, X0, yy - 20, kit.F("semi", 26, x.lang, lab), colr if ra > 0 else DIM, max(a * 0.5, ra))
            for j in range(60):
                xx = X0 + j * slot
                kit.rrect(c, xx + 2, yy, slot - 4, 90, 3, (18, 22, 30), a)
            if ra > 0:
                # fill as time runs: each job takes `ms`; a new job starts when the previous one ends
                elapsed = (t - t0) * 400.0  # ms of the simulated second shown per real second
                tt = 0.0
                while tt < min(elapsed, 1000):
                    x0 = X0 + tt / 1000 * (X1 - X0)
                    x1 = X0 + min(tt + ms, elapsed, 1000) / 1000 * (X1 - X0)
                    c.drawRect(skia.Rect(x0 + 2, yy + 8, max(x0 + 3, x1 - 2), yy + 82), kit.paint(colr, ra * 0.85))
                    tt += ms
                jobs = int(min(elapsed, 1000) // ms)
                big_number(c, num, X1, yy - 18, 44, colr, ra, align="r")
                done = x.L(f"{jobs} frames analysed", f"已分析 {jobs} 帧")
                kit.text(c, done, X0, yy + 128, kit.F("semi", 22, x.lang, done), INK, ra)
        fn = x.L("QTS: network only, one query, 1280×736 input, median of 300 runs. OCR: whole pipeline per frame, same scorer's timing.",
                 "QTS：仅网络本身、单个查询、输入 1280×736、300 次中位数。OCR：整条流水线每帧耗时。")
        kit.text(c, fn, 80, 930, kit.F("reg", 19, x.lang, fn), DIM, a)


# ------------------------------------------------------------------ 9 LIMITS
class Limits(Scene):
    def __init__(self):
        super().__init__("limits", ["i1"], pre=0.5, gap=0.5, tail=1.2, xin=0.6, xstyle="fade")

    def build(self):
        self.t_bad = self.word("i1", "street" if self.voice.lang == "en" else "街景")
        self.sfx = [(0.3, "whoosh", 0.3)]

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        chapter(x, 8, "Limits", "局限")
        a = kit.ramp(t, 0.2, 0.7)
        s = x.L("Built for screen text", "专为屏幕文字设计")
        kit.text(c, s, 80, 250, kit.F("display", 64, x.lang, s), INK, a)
        ok = [x.L("game UI, nameplates, kill feeds", "游戏界面、名牌、击杀栏"), x.L("burned-in, animated subtitles", "烧录的、带动画的字幕")]
        for k, s in enumerate(ok):
            kit.mark(c, 84, 340 + k * 56, True, CYAN, a * kit.ramp(t, 0.5 + 0.2 * k, 0.9 + 0.2 * k), 26)
            kit.text(c, s, 130, 340 + k * 56, kit.F("semi", 30, x.lang, s), INK, a * kit.ramp(t, 0.5 + 0.2 * k, 0.9 + 0.2 * k))
        ba = kit.ramp(t, self.t_bad - 0.2, self.t_bad + 0.4)
        s = x.L("Out of scope: scene and document text", "不在能力范围：街景与文档文字")
        kit.text(c, s, 80, 560, kit.F("title", 36, x.lang, s), RED, ba)
        sets = [("LSVT", x.L("street signs", "街景招牌"), 0.528), ("ICDAR 2015", x.L("incidental scene text", "随拍场景文字"), 0.516),
                ("HierText", x.L("dense natural images", "密集自然图像"), 0.283)]
        p = kit.ease_out((t - self.t_bad) / 1.2)
        for k, (name, desc, v) in enumerate(sets):
            yy = 620 + k * 100
            kit.text(c, name, 80, yy + 40, kit.font("semi", 28), INK, ba)
            kit.text(c, desc, 80, yy + 70, kit.F("reg", 19, x.lang, desc), MUTED, ba)
            kit.rrect(c, 420, yy + 12, 1000, 40, 6, (20, 24, 32), ba)
            kit.rrect(c, 420, yy + 12, max(6, 1000 * v * p), 40, 6, RED, ba * 0.75)
            big_number(c, f"{v * p:.2f}", 1440, yy + 46, 40, RED, ba)
        fn = x.L("recall at IoU ≥ 0.5, score ≥ 0.5 · public datasets converted to text queries", "召回率，IoU ≥ 0.5、分数 ≥ 0.5 · 公开数据集转成按文字查询的评测")
        kit.text(c, fn, 80, 935, kit.F("reg", 19, x.lang, fn), DIM, ba)


# ------------------------------------------------------------------ 10 OUTRO
class Outro(Scene):
    def __init__(self):
        super().__init__("outro", ["j1"], pre=0.5, gap=0.5, tail=4.2, xin=0.8, xstyle="fade")
        self.sfx = [(0.4, "swell", 0.5)]

    def build(self):
        self.sfx = [(0.4, "swell", 0.5), (self.end("j1") - 0.6, "hit", 0.6)]

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        kit.radial(c, W / 2, 380, 900, (18, 40, 52), 0.45)
        out = kit.clamp((self.dur - t) / 1.2)
        a = kit.ramp(t, 0.2, 0.9) * out
        f = kit.font("display", 150)
        w = kit.text_w("QTS", f, -0.02)
        kit.text(c, "QTS", W / 2, 400, f, INK, a, align="c", tracking=-0.02, glow=24, glow_a=0.16, glow_color=CYAN)
        pad = 24
        kit.corner_brackets(c, [(W / 2 - w / 2 - pad, 270), (W / 2 + w / 2 + pad, 270), (W / 2 + w / 2 + pad, 420), (W / 2 - w / 2 - pad, 420)], CYAN, 3, a, frac=0.1, glow=8)
        tag = x.L("Ask for a string. Get every place it appears.", "给一串字，找出它出现的每一处。")
        kit.text(c, tag, W / 2, 500, kit.F("semi", 38, x.lang, tag), INK, a * kit.ramp(t, 0.6, 1.2), align="c")
        la = kit.ramp(t, 1.2, 1.8) * out
        links = [("GitHub", "github.com/StevenLi-phoenix/qts-query-text-spotting"), ("Hugging Face", "huggingface.co/Steven10429/qts-query-text-spotting")]
        fn, fu, gap = kit.font("semi", 24), kit.font("mono", 26), 30
        wn = max(kit.text_w(n, fn) for n, _ in links)
        wu = max(kit.text_w(u, fu) for _, u in links)
        xc = (W - (wn + gap + wu)) / 2 + wn  # label/URL seam, so the whole block is centred
        for k, (n, u) in enumerate(links):
            yy = 610 + k * 62
            kit.text(c, n, xc, yy, fn, MUTED, la, align="r")
            kit.text(c, u, xc + gap, yy, fu, CYAN, la)
        kit.text(c, "Steven Li", W / 2, 800, kit.font("semi", 30), INK, kit.ramp(t, 1.8, 2.4) * out, align="c", tracking=0.3)


# ------------------------------------------------------------------ 11 CREDITS (no narration)
CREDITS = [  # (role EN, role ZH, names EN, names ZH)
    ("Concept & direction", "策划与监制", "Steven Li", "Steven Li"),
    ("Model design, training & evaluation", "模型设计、训练与评测", "Claude Fable 5.2 (Anthropic) · Gemini (Google)", "Claude Fable 5.2（Anthropic）· Gemini（Google）"),
    ("This film: script, graphics, narration, music", "本片脚本、画面、配音、音乐", "Claude Opus 5.5 (Anthropic)", "Claude Opus 5.5（Anthropic）"),
    ("Voices", "旁白语音", "Microsoft Edge neural TTS (Christopher, Yunxi)", "Microsoft Edge 神经网络语音（Christopher、云希）"),
    ("Footage", "素材", "War Thunder gameplay (Gaijin Entertainment) · KSP video by Kerbas (YouTube J6ZHrNRN6UQ)",
     "War Thunder 游戏录像（Gaijin Entertainment）· Kerbas 的 KSP 视频（YouTube J6ZHrNRN6UQ）"),
    ("Fonts", "字体", "Inter · JetBrains Mono · Noto Sans CJK SC (SIL OFL)", "Inter · JetBrains Mono · Noto Sans CJK SC（SIL OFL）"),
]


class Credits(Scene):
    def __init__(self):
        super().__init__("credits", [], pre=0.0, gap=0.0, tail=0.0, min_dur=9.0, xin=0.8, xstyle="fade")

    def draw(self, x: Ctx):
        c, t = x.c, x.t
        c.clear(kit.col(BG))
        kit.radial(c, W / 2, 300, 900, (18, 40, 52), 0.35)
        out = kit.clamp((self.dur - t) / 1.4)
        ha = kit.ramp(t, 0.3, 0.9) * out
        head = x.L("Credits", "制作名单")
        kit.text(c, head, W / 2, 190, kit.F("semi", 44, x.lang, head), INK, ha, align="c", tracking=0.08)
        c.drawLine(W / 2 - 60, 222, W / 2 + 60, 222, kit.paint(CYAN, ha, stroke=2))
        for k, (ren, rzh, nen, nzh) in enumerate(CREDITS):
            a = kit.ramp(t, 0.7 + 0.25 * k, 1.3 + 0.25 * k) * out
            yy = 315 + k * 108
            role, names = x.L(ren, rzh), x.L(nen, nzh)
            kit.text(c, role, W / 2, yy, kit.F("reg", 22, x.lang, role), MUTED, a, align="c")
            kit.text(c, names, W / 2, yy + 42, kit.F("semi", 30, x.lang, names), CYAN if k in (1, 2) else INK, a, align="c")
        note = x.L("The banned name is masked or blurred in every frame. Music and sound effects are synthesized for this film.",
                   "违规玩家名在每一帧都已打码或模糊。音乐与音效为本片程序合成。")
        kit.text(c, note, W / 2, 990, kit.F("reg", 19, x.lang, note), DIM, kit.ramp(t, 2.4, 3.0) * out, align="c")


def build_scenes() -> list[Scene]:
    return [Open(), Title(), Problem(), Idea(), Data(), Eval(), Replace(), Fuzzy(), Speed(), Limits(), Outro(), Credits()]
