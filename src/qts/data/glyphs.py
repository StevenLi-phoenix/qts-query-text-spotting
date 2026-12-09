"""Canonical glyph bitmaps for query characters.

Every character of a query is rendered with one fixed, ordered font stack into a 32x32 grayscale bitmap
(white ink on black, baseline and em box at fixed positions so that size and vertical placement stay
informative: ``.`` vs ``·`` vs ``。``, ``o`` vs ``O``). The first font of the stack that has the code
point wins; characters without ink (spaces) give a blank bitmap; characters no font covers get a
deterministic bit-pattern glyph derived from the code point (logged once per character).

The same stack must be used for training and inference: ``fingerprint()`` is stored in checkpoints and
compared when a checkpoint is loaded.
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
import unicodedata
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from qts.model.config import GLYPH_SIZE, MAX_QUERY_LEN

log = logging.getLogger(__name__)

_EM_PX = 24  # em size inside the 32 px box
_BASELINE_Y = 25  # baseline row; leaves room for descenders (y, g, p) and tall accents

# (path, face index inside a .ttc). Order matters and is part of the model contract.
DEFAULT_FONT_STACK: tuple[tuple[str, int], ...] = (
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 2),  # Noto Sans CJK SC: CJK, kana, hangul, Latin
    ("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", 0),  # extended Latin, Cyrillic, Greek
    ("/usr/share/fonts/truetype/noto/NotoSansSymbols-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansMath-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansThai-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansHebrew-Regular.ttf", 0),
    ("/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf", 0),
)
# Long-tail scripts: every other "NotoSans<Script>-Regular.ttf", sorted by name, consulted lazily.
DEFAULT_TAIL_GLOB = "/usr/share/fonts/truetype/noto/NotoSans*-Regular.ttf"

# Hosts without the Debian/Ubuntu font packages (the Mac that runs inference) keep a byte-identical copy of the
# files of the stack under one directory and point this variable at it: paths under SYSTEM_FONT_ROOT are looked up
# below it instead (same relative layout, e.g. $QTS_FONT_ROOT/opentype/noto/NotoSansCJK-Regular.ttc). The fingerprint
# hashes file names, sizes and content, not directories, so a faithful copy matches the checkpoint.
SYSTEM_FONT_ROOT = "/usr/share/fonts"
FONT_ROOT_ENV = "QTS_FONT_ROOT"


def font_root_path(path: str) -> str:
    """``path`` moved below ``$QTS_FONT_ROOT`` when it lies under ``/usr/share/fonts`` and the variable is set."""
    root = os.environ.get(FONT_ROOT_ENV)
    prefix = SYSTEM_FONT_ROOT + "/"
    if not root or not path.startswith(prefix):
        return path
    return os.path.join(root, path[len(prefix) :])


@dataclass
class _Face:
    path: str
    index: int
    cmap: frozenset[int]
    font: ImageFont.FreeTypeFont | None = None

    def pil(self) -> ImageFont.FreeTypeFont:
        if self.font is None:
            self.font = ImageFont.truetype(
                self.path, _EM_PX, index=self.index, layout_engine=ImageFont.Layout.BASIC
            )
        return self.font


def _load_face(path: str, index: int) -> _Face | None:
    try:
        tt = TTFont(path, fontNumber=index, lazy=True)
        cmap = frozenset(tt.getBestCmap().keys())
        tt.close()
    except Exception as exc:  # noqa: BLE001 - a broken font must not kill training
        log.warning("glyph font %s[%d] unusable: %s", path, index, exc)
        return None
    return _Face(path=path, index=index, cmap=cmap)


def has_ink(ch: str) -> bool:
    """False for characters that draw nothing (spaces, format/control characters)."""
    if ch.isspace():
        return False
    return unicodedata.category(ch) not in ("Zs", "Zl", "Zp", "Cc", "Cf")


def clip_query(text: str, max_len: int = MAX_QUERY_LEN) -> str:
    """Queries longer than ``max_len`` characters are truncated (with a warning)."""
    if len(text) > max_len:
        log.warning("query longer than %d characters, truncated: %r -> %r", max_len, text, text[:max_len])
        return text[:max_len]
    return text


class GlyphRenderer:
    """Renders and caches canonical glyph bitmaps. Cheap to construct; fonts are parsed on first use."""

    def __init__(
        self,
        font_stack: Sequence[tuple[str, int]] = DEFAULT_FONT_STACK,
        tail_glob: str | None = DEFAULT_TAIL_GLOB,
    ) -> None:
        self._stack_spec = tuple((font_root_path(str(p)), int(i)) for p, i in font_stack)
        self._tail_glob = font_root_path(tail_glob) if tail_glob else tail_glob
        self._faces: list[_Face] | None = None
        self._tail: list[_Face] | None = None
        self._cache: dict[str, np.ndarray] = {}
        self._warned: set[str] = set()
        self._found: dict[str, tuple[np.ndarray | None, str]] = {}
        self._covered: dict[str, bool] = {}
        self.stats = {"rendered": 0, "fallback_tail": 0, "fallback_pattern": 0, "blank": 0}

    # ------------------------------------------------------------------ fonts
    def _primary(self) -> list[_Face]:
        if self._faces is None:
            faces = []
            for path, index in self._stack_spec:
                if not os.path.exists(path):
                    log.warning("glyph font missing: %s", path)
                    continue
                face = _load_face(path, index)
                if face is not None:
                    faces.append(face)
            if not faces:
                log.error("no usable font in the glyph stack: every glyph falls back to bit patterns")
            self._faces = faces
            log.info("glyph font stack: %d faces, fingerprint %s", len(faces), self.fingerprint())
        return self._faces

    def _tail_faces(self) -> list[_Face]:
        if self._tail is None:
            used = {p for p, _ in self._stack_spec}
            paths = sorted(p for p in glob.glob(self._tail_glob or "") if p not in used)
            self._tail = [f for f in (_load_face(p, 0) for p in paths) if f is not None]
            log.info("glyph tail fonts loaded: %d faces", len(self._tail))
        return self._tail

    def fingerprint(self) -> str:
        """Hash of the primary stack (paths, face indices, file sizes and a content prefix)."""
        h = hashlib.sha1()
        for path, index in self._stack_spec:
            h.update(f"{os.path.basename(path)}:{index}:".encode())
            if os.path.exists(path):
                h.update(str(os.path.getsize(path)).encode())
                with open(path, "rb") as f:
                    h.update(f.read(1 << 16))
            else:
                h.update(b"missing")
        return h.hexdigest()[:16]

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def _pattern(ch: str) -> np.ndarray:
        """Deterministic stand-in for a character no font covers: framed 5x5 bit grid of the code point."""
        img = np.zeros((GLYPH_SIZE, GLYPH_SIZE), np.uint8)
        img[4:28, 4:6] = img[4:28, 26:28] = 255
        img[4:6, 4:28] = img[26:28, 4:28] = 255
        code = ord(ch) * 2654435761 % (1 << 25) ^ ord(ch)
        for bit in range(25):
            if (code >> bit) & 1:
                r, c = divmod(bit, 5)
                img[7 + r * 4 : 10 + r * 4, 7 + c * 4 : 10 + c * 4] = 255
        return img

    @staticmethod
    def _draw(face: _Face, ch: str) -> np.ndarray:
        font = face.pil()
        adv = float(font.getlength(ch))
        left, top, right, bottom = font.getbbox(ch, anchor="ls")
        ink_w = max(right - left, 1)
        width = max(adv, float(ink_w))
        if width <= GLYPH_SIZE and top + _BASELINE_Y >= -2 and bottom + _BASELINE_Y <= GLYPH_SIZE + 2:
            img = Image.new("L", (GLYPH_SIZE, GLYPH_SIZE), 0)
            x0 = (GLYPH_SIZE - adv) / 2.0 if adv >= ink_w else (GLYPH_SIZE - ink_w) / 2.0 - left
            ImageDraw.Draw(img).text((x0, _BASELINE_Y), ch, fill=255, font=font, anchor="ls")
            return np.asarray(img, dtype=np.uint8)
        # oversized glyph (very wide ligature, stacked diacritics): draw on a big canvas, shrink to fit
        pad = 8
        cw = int(width + 2 * pad)
        chh = int(max(bottom, 8) - min(top, -_EM_PX) + 2 * pad)
        big = Image.new("L", (cw, chh), 0)
        ImageDraw.Draw(big).text((pad - min(left, 0), pad - min(top, -_EM_PX)), ch, fill=255, font=font, anchor="ls")
        box = big.getbbox()
        if box is None:
            return np.zeros((GLYPH_SIZE, GLYPH_SIZE), np.uint8)
        crop = big.crop(box)
        scale = min((GLYPH_SIZE - 2) / crop.width, (GLYPH_SIZE - 2) / crop.height, 1.0)
        size = (max(1, round(crop.width * scale)), max(1, round(crop.height * scale)))
        crop = crop.resize(size, Image.Resampling.LANCZOS)
        out = Image.new("L", (GLYPH_SIZE, GLYPH_SIZE), 0)
        out.paste(crop, ((GLYPH_SIZE - size[0]) // 2, (GLYPH_SIZE - size[1]) // 2))
        return np.asarray(out, dtype=np.uint8)

    def _lookup(self, ch: str) -> tuple[np.ndarray | None, str]:
        """(bitmap, source) of the first font that draws ``ch``; ``(None, "none")`` when no font does.

        ``source`` is ``blank`` (no ink by design), ``primary`` or ``tail``. Cached: this is the single
        place that decides whether a character is renderable (``covers``, ``render`` and the synthetic
        data generator all go through it).
        """
        hit = self._found.get(ch)
        if hit is not None:
            return hit
        res: tuple[np.ndarray | None, str] = (None, "none")
        if not has_ink(ch):
            res = (np.zeros((GLYPH_SIZE, GLYPH_SIZE), np.uint8), "blank")
        else:
            code = ord(ch)
            for source, faces in (("primary", self._primary), ("tail", self._tail_faces)):
                for face in faces():
                    if code in face.cmap:
                        img = self._draw(face, ch)
                        if img.any():
                            if source == "tail":
                                log.debug("glyph U+%04X from tail font %s", code, os.path.basename(face.path))
                            res = (img, source)
                            break
                if res[0] is not None:
                    break
        self._found[ch] = res
        return res

    def covers(self, ch: str) -> bool:
        """True when ``render(ch)`` is a real glyph (or blank for spaces), False for the bit-pattern fallback."""
        v = self._covered.get(ch)  # hot path of the synthetic generator: one dict hit per character
        if v is None:
            v = self._covered[ch] = self._lookup(ch)[0] is not None
        return v

    def uncovered(self, text: str) -> list[str]:
        """Characters of ``text`` that only have the bit-pattern fallback (in order, with repeats)."""
        return [c for c in text if not self.covers(c)]

    def _render(self, ch: str) -> np.ndarray:
        img, source = self._lookup(ch)
        if img is not None:
            self.stats[{"blank": "blank", "primary": "rendered", "tail": "fallback_tail"}[source]] += 1
            return img.copy()
        self.stats["fallback_pattern"] += 1
        if ch not in self._warned:
            self._warned.add(ch)
            log.warning(
                "no font covers U+%04X %r: using the bit-pattern fallback glyph (%d distinct uncovered characters so far)",
                ord(ch), ch, len(self._warned),
            )
        return self._pattern(ch)

    def summary(self) -> dict[str, int]:
        """Counters of this renderer plus the number of distinct uncovered characters (also logged)."""
        out = {**self.stats, "fallback_chars": len(self._warned)}
        log.info("glyph renderer summary: %s", out)
        return out

    def render(self, ch: str) -> np.ndarray:
        """One character (a single code point) -> (32, 32) uint8, cached."""
        img = self._cache.get(ch)
        if img is None:
            if len(ch) != 1:
                raise ValueError(f"render() takes one character, got {ch!r}")
            img = self._render(ch)
            img.setflags(write=False)
            self._cache[ch] = img
        return img

    def render_many(self, chars: Iterable[str]) -> np.ndarray:
        """(N, 32, 32) uint8 for a sequence of characters."""
        imgs = [self.render(c) for c in chars]
        if not imgs:
            return np.zeros((0, GLYPH_SIZE, GLYPH_SIZE), np.uint8)
        return np.stack(imgs)


_DEFAULT: GlyphRenderer | None = None


def default_renderer() -> GlyphRenderer:
    """Process-wide renderer on the canonical stack (what training and inference use).

    The synthetic generator asks it which characters the query side can draw, so the check can
    never drift from the stack the queries are rendered with.
    """
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = GlyphRenderer()
    return _DEFAULT


def can_render(text: str) -> bool:
    """True when every character of ``text`` has a real glyph on the canonical stack (cached per character)."""
    r = default_renderer()
    return all(map(r.covers, text))
