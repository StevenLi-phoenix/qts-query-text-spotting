"""Font bank: the train/heldout font lists, real cmap coverage and cached PIL font objects.

Coverage is always checked against the font's actual cmap (fontTools), never against the
manifest's summary flags, so a character is only rendered with a font that has its glyph (no
tofu boxes labelled as text). Cmaps are cached on disk (``cache_dir/cmaps``) because parsing a
CJK font takes tens of milliseconds and every DataLoader worker needs them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import subprocess
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import ImageFont

from qts.synth.config import SynthConfig

log = logging.getLogger(__name__)

# Categories of the font manifest (tools/fetch/fonts_curate.py).
UI_CATS = ("sans", "condensed_sans", "rounded", "mono")
DISPLAY_CATS = ("display_heavy", "brush_hand", "serif")


@dataclass
class FontEntry:
    path: Path
    family: str
    style: str
    category: str
    split: str
    cjk_han: int
    latin: bool
    cyrillic: bool
    kana: bool
    weight: int = 400
    gb_cov: float = 0.0  # share of GB2312 level-1 hanzi in the cmap (manifest)
    index: int = 0  # face index inside .ttc collections
    native_px: int = 0  # >0 for bitmap-style pixel fonts that only look right at multiples of it
    _cmap: np.ndarray | None = field(default=None, repr=False)

    @property
    def key(self) -> str:
        return f"{self.path}#{self.index}"

    @property
    def is_pixel(self) -> bool:
        return self.category == "pixel"


def _cache_name(path: Path, index: int) -> str:
    st = path.stat()
    h = hashlib.sha1(f"{path}|{index}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
    return f"{h}.npy"


def _read_cmap(path: Path, index: int) -> np.ndarray:
    from fontTools.ttLib import TTFont

    kw = {"fontNumber": index} if path.suffix.lower() in (".ttc", ".otc") else {}
    f = TTFont(str(path), lazy=True, **kw)
    try:
        cm = f.getBestCmap() or {}
    finally:
        f.close()
    return np.array(sorted(cm.keys()), dtype=np.uint32)


_PIXEL_RX = re.compile(r"(\d+)px", re.IGNORECASE)


def _native_px(path: Path, category: str) -> int:
    if category != "pixel":
        return 0
    m = _PIXEL_RX.search(path.name)
    if m:
        return int(m.group(1))
    if "zpix" in path.name.lower():
        return 12
    return 0


class FontBank:
    """All fonts of one split, with lazy per-process cmap and PIL font caches."""

    def __init__(self, cfg: SynthConfig, split: str) -> None:
        self.cfg = cfg
        self.split = split
        self._lock = threading.Lock()
        self.entries: list[FontEntry] = self._load_manifest(cfg.data_root / "fonts", split)
        self.source = "manifest"
        if not self.entries:
            self.entries = self._load_system_fonts(split)
            self.source = "system"
        if not self.entries:
            raise RuntimeError("no usable fonts found (manifest and system fallback both empty)")
        self._bmps: dict[str, np.ndarray] = {}
        self._cmap_dir = cfg.cache_dir / "cmaps"
        self._cmap_dir.mkdir(parents=True, exist_ok=True)
        self.cjk = [e for e in self.entries if e.cjk_han >= 3000]
        self.cjk_ui = [e for e in self.cjk if e.category in UI_CATS]
        # fonts that draw (almost) every common simplified hanzi: preferred for Chinese text
        self.zh_good = [e for e in self.cjk if e.gb_cov >= 0.99]
        self.latin = [e for e in self.entries if e.latin]
        log.info(
            "font bank split=%s source=%s fonts=%d cjk=%d cjk_ui=%d latin=%d",
            split,
            self.source,
            len(self.entries),
            len(self.cjk),
            len(self.cjk_ui),
            len(self.latin),
        )

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _load_manifest(root: Path, split: str) -> list[FontEntry]:
        man = root / "manifest.jsonl"
        if not man.is_file():
            log.warning("font manifest %s missing, using system fonts", man)
            return []
        out: list[FontEntry] = []
        with man.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("split", "train") != split:
                    continue
                p = root / r["path"]
                if not p.is_file():
                    continue
                cat = str(r.get("category", "sans"))
                out.append(
                    FontEntry(
                        path=p,
                        family=str(r.get("family", p.stem)),
                        style=str(r.get("style", "")),
                        category=cat,
                        split=split,
                        cjk_han=int(r.get("cjk_han", 0) or 0),
                        latin=bool(r.get("latin", False)),
                        cyrillic=bool(r.get("cyrillic", False)),
                        kana=bool(r.get("kana", False)),
                        weight=int(r.get("weight", 400) or 400),
                        gb_cov=float(r.get("gb2312_l1_cov", 0.0) or 0.0),
                        index=int(r.get("index", 0) or 0),
                        native_px=_native_px(p, cat),
                    )
                )
        out.sort(key=lambda e: e.key)
        return out

    def _load_system_fonts(self, split: str) -> list[FontEntry]:
        """fc-list fallback. Deterministic split: every 8th family goes to heldout."""
        try:
            res = subprocess.run(
                ["fc-list", "--format", "%{file}|%{index}|%{family[0]}|%{style[0]}|%{lang}\n"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            lines = res.stdout.splitlines()
        except (OSError, subprocess.SubprocessError):
            lines = []
        fams: dict[str, list[tuple[str, int, str, str]]] = {}
        for ln in lines:
            parts = ln.split("|")
            if len(parts) < 5:
                continue
            fp, idx, fam, sty, langs = parts[0], parts[1], parts[2], parts[3], parts[4]
            if not fp.lower().endswith((".ttf", ".otf", ".ttc")):
                continue
            fams.setdefault(fam, []).append((fp, int(idx or 0), sty, langs))
        out: list[FontEntry] = []
        for i, fam in enumerate(sorted(fams)):
            fsplit = "heldout" if i % 8 == 7 else "train"
            if fsplit != split:
                continue
            for fp, idx, sty, langs in fams[fam]:
                lang_set = set(langs.split("|"))
                cjk = 20000 if ({"zh-cn", "zh-tw", "ja"} & lang_set) else 0
                gb = 1.0 if "zh-cn" in lang_set else 0.0
                low = (fam + " " + sty).lower()
                cat = "serif" if "serif" in low else ("mono" if "mono" in low else "sans")
                out.append(
                    FontEntry(
                        path=Path(fp),
                        family=fam,
                        style=sty,
                        category=cat,
                        split=fsplit,
                        cjk_han=cjk,
                        latin="en" in lang_set,
                        cyrillic="ru" in lang_set,
                        kana="ja" in lang_set,
                        gb_cov=gb,
                        index=idx,
                    )
                )
        out.sort(key=lambda e: e.key)
        return out

    # ------------------------------------------------------------------ coverage
    def cmap(self, e: FontEntry) -> np.ndarray:
        if e._cmap is not None:
            return e._cmap
        with self._lock:
            if e._cmap is not None:
                return e._cmap
            cp = self._cmap_dir / _cache_name(e.path, e.index)
            arr: np.ndarray | None = None
            if cp.is_file():
                try:
                    arr = np.load(cp)
                except (OSError, ValueError):
                    arr = None
            if arr is None:
                try:
                    arr = _read_cmap(e.path, e.index)
                except Exception as exc:  # noqa: BLE001 - broken/untrusted font files
                    log.warning("cannot read cmap of %s: %s", e.path, exc)
                    arr = np.zeros(0, dtype=np.uint32)
                tmp = cp.with_suffix(f".{os.getpid()}.tmp.npy")
                np.save(tmp, arr)
                os.replace(tmp, cp)
                log.debug("cmap %s: %d codepoints", e.path.name, arr.size)
            e._cmap = arr
            return arr

    def _bmp(self, e: FontEntry) -> np.ndarray:
        bm = self._bmps.get(e.key)
        if bm is None:
            arr = self.cmap(e)
            bm = np.zeros(0x10000, np.bool_)
            bm[arr[arr < 0x10000].astype(np.int64)] = True
            self._bmps[e.key] = bm
        return bm

    def has(self, e: FontEntry, ch: str) -> bool:
        if ch.isspace():
            return True
        cp = ord(ch)
        if cp < 0x10000:
            return bool(self._bmp(e)[cp])
        arr = self.cmap(e)
        i = int(np.searchsorted(arr, cp))
        return i < arr.size and int(arr[i]) == cp

    def covers(self, e: FontEntry, text: str) -> bool:
        return all(self.has(e, c) for c in text)

    def missing(self, e: FontEntry, text: str) -> list[str]:
        return [c for c in text if not self.has(e, c)]

    # ------------------------------------------------------------------ selection
    def pick(
        self,
        rng: np.random.Generator,
        *,
        need_cjk: bool = False,
        cats: tuple[str, ...] | None = None,
        exclude_pixel: bool = False,
        zh: bool = False,
        weights: tuple[int, int] | None = None,
    ) -> FontEntry:
        pool = self.cjk if need_cjk else self.entries
        if need_cjk and zh and self.zh_good and rng.random() < 0.85:
            pool = self.zh_good
        if weights is not None:
            sub = [e for e in pool if weights[0] <= e.weight <= weights[1]]
            if sub:
                pool = sub
        if cats:
            sub = [e for e in pool if e.category in cats]
            if sub:
                pool = sub
        if exclude_pixel:
            sub = [e for e in pool if not e.is_pixel]
            if sub:
                pool = sub
        if not pool:
            pool = self.entries
        return pool[int(rng.integers(len(pool)))]

    def find_cover(self, rng: np.random.Generator, ch: str, prefer: list[FontEntry]) -> FontEntry | None:
        """A font that has ``ch``: first from ``prefer`` (in order), then a random scan of the bank."""
        for e in prefer:
            if self.has(e, ch):
                return e
        cp = ord(ch)
        if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF:
            pool = self.cjk or self.entries
        elif 0x3040 <= cp <= 0x30FF:
            pool = [e for e in self.entries if e.kana] or self.entries
        elif 0x0400 <= cp <= 0x04FF:
            pool = [e for e in self.entries if e.cyrillic] or self.entries
        else:
            pool = self.entries
        order = rng.permutation(len(pool))[:40]
        for i in order:
            e = pool[int(i)]
            if self.has(e, ch):
                return e
        return None


@lru_cache(maxsize=512)
def pil_font(path: str, index: int, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size=max(1, int(size)), index=index, layout_engine=ImageFont.Layout.BASIC)


def font_for(e: FontEntry, size: int) -> ImageFont.FreeTypeFont:
    return pil_font(str(e.path), e.index, int(size))
