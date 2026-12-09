"""Timeline: scenes in order, narration placement, transitions, subtitles.

A Scene knows its narration lines; its length follows the voice of the chosen language (so both cuts keep the same
shots and pacing while the English and Chinese narrations differ in length). Animation inside a scene is keyed to
the voice: `sc.at(line)` is the local start of a line, `sc.word(line, needle)` the time the voice reaches a word.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field

import skia

import kit
from script import BY_ID

TTS = kit.ROOT / "work" / "tts"


class Voice:
    def __init__(self, lang: str):
        self.lang = lang
        self.meta = {}
        for ln in BY_ID:
            p = TTS / lang / f"{ln}.json"
            self.meta[ln] = json.loads(p.read_text())

    def speech(self, lid: str) -> float:
        """time the voice stops speaking (last boundary), not the padded mp3 length"""
        w = [x for x in self.meta[lid]["words"] if x.get("k", "W") == "W"] or self.meta[lid]["words"]
        return (w[-1]["t"] + w[-1]["d"]) if w else self.meta[lid]["dur"]

    def char_times(self, lid: str) -> tuple[str, list[float]]:
        """per-character clock over the TTS text from the word boundaries (unmatched characters interpolated)"""
        txt = BY_ID[lid].tts(self.lang)
        times = [None] * len(txt)
        pos = 0
        for w in self.meta[lid]["words"]:
            if w.get("k", "W") != "W": continue
            k = txt.find(w["w"], pos)
            if k < 0: continue
            n = len(w["w"])
            for j in range(n): times[k + j] = w["t"] + w["d"] * j / max(1, n)
            pos = k + n
        last, out = 0.0, []
        for i, t in enumerate(times):
            if t is None:
                nxt = next((times[j] for j in range(i + 1, len(times)) if times[j] is not None), None)
                t = last if nxt is None else (last + nxt) / 2
            out.append(t); last = t
        return txt, out

    def word_time(self, lid: str, needle: str) -> float:
        txt, ct = self.char_times(lid)
        k = txt.find(needle)
        return ct[k] if k >= 0 else 0.0


@dataclass
class Ctx:
    c: skia.Canvas
    t: float          # local scene time
    dur: float
    lang: str
    n: int            # global frame number
    T: float          # global time

    def L(self, en: str, zh: str) -> str:
        return en if self.lang == "en" else zh


@dataclass
class Scene:
    name: str
    lines: list[str] = field(default_factory=list)
    pre: float = 0.6          # silence before the first line
    gap: float = 0.45         # between lines
    tail: float = 0.8         # after the last line
    min_dur: float = 0.0
    xin: float = 0.0          # transition overlap with the previous scene
    xstyle: str = "fade"      # fade | wipe | zoom | flash | cut
    gaps: dict = field(default_factory=dict)   # per-line extra gap before it
    chapter: tuple | None = None
    dur: float = 0.0
    starts: dict = field(default_factory=dict)
    sfx: list = field(default_factory=list)    # (local t, kind, gain)
    voice: Voice | None = None

    def layout(self, voice: Voice) -> None:
        self.voice = voice
        t = self.pre
        for lid in self.lines:
            t += self.gaps.get(lid, 0.0)
            self.starts[lid] = t
            t += voice.speech(lid) + self.gap
        self.dur = max(self.min_dur, t - self.gap + self.tail)
        self.build()

    def build(self) -> None:
        """subclasses: precompute anything that depends on the voice timing"""

    def at(self, lid: str) -> float:
        return self.starts[lid]

    def end(self, lid: str) -> float:
        return self.starts[lid] + self.voice.speech(lid)

    def word(self, lid: str, needle: str) -> float:
        return self.starts[lid] + self.voice.word_time(lid, needle)

    def draw(self, x: Ctx) -> None:
        raise NotImplementedError

    def open(self) -> None:
        """open media (called in the render worker)"""

    def close(self) -> None:
        pass


# ------------------------------------------------------------------ subtitles
PUNCT_ZH = "，。：；？！、"


def _chunks(txt: str, lang: str) -> list[str]:
    if lang == "zh":
        f = kit.F("body", 42, "zh", "汉")
        wmax, wpref = 1380.0, 980.0
        parts, cur = [], ""
        for ch in txt:
            cur += ch
            if ch in "，。：；？！" and len(cur) >= 4: parts.append(cur); cur = ""
        if cur.strip(): parts.append(cur)
        out = []
        for p in parts:   # merge neighbours while the line stays comfortably short
            if out and kit.text_w(out[-1] + p, f) <= wpref and not out[-1].endswith(("。", "？", "！")): out[-1] += p
            else: out.append(p)
        res = []
        for p in out:     # too wide: split between two CJK characters (never inside a Latin word or number) near the middle
            while kit.text_w(p.rstrip(PUNCT_ZH), f) > wmax:
                cands = [k for k in range(2, len(p) - 2) if kit.has_cjk(p[k - 1]) and kit.has_cjk(p[k]) or p[k - 1] == "、"]
                if not cands: break
                k = min(cands, key=lambda k: abs(kit.text_w(p[:k], f) - kit.text_w(p, f) / 2))
                res.append(p[:k]); p = p[k:]
            res.append(p)
        return [r for r in res if r.strip()]
    maxc = 56
    sents = re.split(r"(?<=[.:?!;])\s+", txt)
    res = []
    for s in sents:
        if len(s) <= maxc: res.append(s); continue
        n = math.ceil(len(s) / maxc)
        words = s.split(" ")
        # split points: word boundaries closest to equal shares, a comma nearby wins
        bounds, acc = [], 0
        for i, w in enumerate(words[:-1]):
            acc += len(w) + 1; bounds.append((acc, i + 1, w.endswith(",")))
        cuts = []
        for k in range(1, n):
            target = len(s) * k / n
            best = min(bounds, key=lambda b: abs(b[0] - target) - (8 if b[2] else 0))
            cuts.append(best[1])
        cuts = sorted(set(cuts)); prev = 0
        for ccut in cuts + [len(words)]:
            res.append(" ".join(words[prev:ccut])); prev = ccut
    out = []
    pend = ""
    for r in res:   # glue very short pieces to a neighbour when the result still fits
        r = (pend + " " + r).strip() if pend else r; pend = ""
        if len(r) < 16 and not out: pend = r; continue
        if out and len(r) < 16 and len(out[-1]) + len(r) + 1 <= maxc + 8: out[-1] += " " + r
        else: out.append(r)
    if pend: out.append(pend)
    return out


def cues(sc: Scene, lid: str, lang: str, offset: float) -> list[tuple[float, float, str]]:
    ln = BY_ID[lid]
    sub = ln.text(lang)
    tts_txt, ct = sc.voice.char_times(lid)
    parts = _chunks(sub, lang)
    res, pos = [], 0
    for p in parts:
        f = pos / max(1, len(sub))
        k = min(len(ct) - 1, int(round(f * len(tts_txt))))
        res.append([offset + sc.at(lid) + max(0.0, ct[k] - 0.08), p])
        pos += len(p)
    out = []
    for i, (a, p) in enumerate(res):
        b = res[i + 1][0] if i + 1 < len(res) else offset + sc.end(lid) + 0.35
        s = p.strip()
        if lang == "zh": s = s.rstrip("，。、；：")
        out.append((a, b, s))
    return out


def subtitle(c: skia.Canvas, s: str, lang: str, a: float, y: float = 1012.0):
    if not s or a <= 0: return
    f = kit.F("body", 40 if lang == "en" else 42, lang, s)
    lines = kit.wrap(s, f, 1500, lang)
    lh = 56
    for i, ln in enumerate(reversed(lines)):
        yy = y - i * lh
        kit.text(c, ln, kit.W / 2, yy, f, kit.INK, a, align="c", shadow=7)
        kit.text(c, ln, kit.W / 2, yy, f, kit.INK, a * 0.35, align="c", shadow=3)


# ------------------------------------------------------------------ timeline
class Timeline:
    def __init__(self, scenes: list[Scene], lang: str):
        self.scenes, self.lang = scenes, lang
        self.voice = Voice(lang)
        t = 0.0
        self.t0 = []
        for i, s in enumerate(scenes):
            s.layout(self.voice)
            if i > 0: t -= s.xin
            self.t0.append(t); t += s.dur
        self.total = t
        self.subs = []
        for s, t0 in zip(scenes, self.t0):
            for lid in s.lines: self.subs += cues(s, lid, lang, t0)

    def active(self, T: float) -> list[tuple[Scene, float]]:
        return [(s, T - t0) for s, t0 in zip(self.scenes, self.t0) if t0 <= T < t0 + s.dur]

    def voice_events(self) -> list[tuple[str, float]]:
        return [(lid, t0 + s.at(lid)) for s, t0 in zip(self.scenes, self.t0) for lid in s.lines]

    def sfx_events(self) -> list[tuple[float, str, float]]:
        ev = []
        for s, t0 in zip(self.scenes, self.t0):
            ev += [(t0 + t, k, g) for t, k, g in s.sfx]
        return sorted(ev)
