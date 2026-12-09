"""Near-negative query construction: "give me strings that look like X but are not X".

Public API (also used by the evaluators to build hard negatives for real labelled frames)::

    make_near_negatives(text, rng, k=4, forbid=[...screen strings...]) -> [(neg, kind), ...]

``kind`` is one of the ``QueryTarget.neg_kind`` values: substitute | confusable | swap | insert |
delete | shuffle | other_image | random. ``forbid`` rejects candidates that occur as a substring of
any of the given strings (pass every transcription of the frame, and the joined text of wrapped
paragraphs) — callers holding a :class:`~qts.types.FrameLabel` should prefer
``qts.synth.queries.verified_negatives`` which checks the full matching semantics.

Confusable characters come from ``data/corpus/confusables_*.txt`` (shape-similar CJK groups and
Latin/digit/kana lookalikes). Lookalikes the query-side glyph stack cannot draw
(``qts.data.glyphs.can_render``) are skipped. Pairs whose glyphs are visually identical in the canonical font
(cross-script homoglyphs such as Latin A / Cyrillic А, fullwidth forms) are dropped: such a
"negative" would be indistinguishable from the positive for any model, so it would only add label
noise.
"""

from __future__ import annotations

import logging
import unicodedata
from collections.abc import Callable, Iterable
from functools import lru_cache
from pathlib import Path

import numpy as np

from qts.data.glyphs import can_render
from qts.synth.config import SynthConfig

log = logging.getLogger(__name__)

NEG_KINDS = ("substitute", "confusable", "swap", "insert", "delete", "shuffle", "other_image", "random")
DEFAULT_NEG_WEIGHTS: dict[str, float] = {
    "substitute": 0.18,
    "confusable": 0.27,
    "swap": 0.1,
    "insert": 0.15,
    "delete": 0.1,
    "shuffle": 0.05,
    "other_image": 0.1,
    "random": 0.05,
}
# Kinds that keep the string "looking like" the source (used for in-frame near-duplicate lines).
EDIT_KINDS = ("substitute", "confusable", "swap", "insert", "delete")

_BUILTIN_CONFUSABLE_GROUPS = [
    "0 O o D Q", "1 l I i ! |", "5 S s", "8 B 3", "2 Z z", "6 b G", "9 g q", "u v", "n h", "m n", "c e o",
    "E F", "P R", "C G", "U V", "M N", "w v", "x y", ". ,", ": ;", "( [", ") ]", "- _ ~",
    "己 已 巳", "未 末", "土 士", "人 入 八", "大 太 犬 天", "王 玉 主", "日 曰 目", "千 干 于", "刀 力 九",
    "戊 戌 戍", "贝 见", "鸟 乌", "折 拆", "候 侯", "历 厉", "免 兔", "设 没", "清 请 情 晴", "末 未",
    "シ ツ", "ソ ン", "ク ケ", "ぬ め", "る ろ", "わ れ ね", "は ほ", "Ш Щ", "И Й", "Ь Ъ", "Е Ё",
]


def _script(ch: str) -> str:
    o = ord(ch)
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
        return "han"
    if 0x3040 <= o <= 0x309F:
        return "hira"
    if 0x30A0 <= o <= 0x30FF:
        return "kata"
    if 0x0400 <= o <= 0x04FF:
        return "cyr"
    if ch.isdigit():
        return "digit"
    if ch.isascii() and ch.isalpha():
        return "upper" if ch.isupper() else "lower"
    if ch.isspace():
        return "space"
    return "sym"


def _family(ch: str) -> str:
    """Writing system, for homoglyph detection (Latin A vs Cyrillic А vs Greek Α)."""
    if ch.isascii():
        return "latin"
    name = unicodedata.name(ch, "")
    for pre, fam in (("LATIN", "latin"), ("CYRILLIC", "cyr"), ("GREEK", "greek"), ("HIRAGANA", "kana"),
                     ("KATAKANA", "kana"), ("CJK", "han"), ("FULLWIDTH", "full"), ("HALFWIDTH", "half")):
        if name.startswith(pre):
            return fam
    return "other"


_POOLS: dict[str, str] = {
    "upper": "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "lower": "abcdefghijklmnopqrstuvwxyz",
    "digit": "0123456789",
    "hira": "".join(chr(c) for c in range(0x3041, 0x3094)),
    "kata": "".join(chr(c) for c in range(0x30A1, 0x30F5)),
    "cyr": "".join(chr(c) for c in range(0x0410, 0x0450)),
    "sym": "-_.:#()[]+/!?@&*",
}


class Confusables:
    """char -> visually similar (but not identical) characters."""

    def __init__(self, cfg: SynthConfig) -> None:
        self.cfg = cfg
        self.map: dict[str, list[str]] = {}
        root = cfg.data_root / "corpus"
        n_groups = 0
        files = sorted(root.glob("confusables_*.txt")) if root.is_dir() else []
        for p in files:
            n_groups += self._load(p, head_mode="zh_shape" in p.name)
        if not files:
            for g in _BUILTIN_CONFUSABLE_GROUPS:
                self._add_group(g.split(), head_mode=False)
                n_groups += 1
        self._render: object | None = None
        self._bank: object | None = None
        self._fonts: list = []
        self._ok: dict[tuple[str, str], bool] = {}
        log.info("confusables: %d groups, %d chars (files=%d)", n_groups, len(self.map), len(files))

    def _load(self, path: Path, head_mode: bool) -> int:
        n = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                toks = line.split()
                if len(toks) < 2:
                    continue
                self._add_group(toks, head_mode)
                n += 1
        return n

    def _add_group(self, toks: list[str], head_mode: bool) -> None:
        toks = [t for t in toks if len(t) == 1]
        if len(toks) < 2:
            return
        if head_mode:  # "head n1 n2 ...": similar to the head
            h = toks[0]
            for t in toks[1:]:
                if t != h:
                    self.map.setdefault(h, []).append(t)
                    self.map.setdefault(t, []).append(h)
        else:
            for a in toks:
                for b in toks:
                    if a != b:
                        self.map.setdefault(a, []).append(b)

    # -------------------------------------------------------------- identical-glyph filter
    def _setup_render(self) -> None:
        if self._render is not None:
            return
        from qts.synth.fonts import FontBank

        try:
            self._bank = FontBank(self.cfg, "train")
        except RuntimeError:
            self._bank = None
        if self._bank is not None:
            b = self._bank
            lat = [e for e in b.latin if e.cyrillic and e.category == "sans" and e.cjk_han == 0]
            cjk = [e for e in b.cjk if e.category == "sans" and e.kana] or b.cjk
            self._fonts = lat[:2] + cjk[:2] + b.entries[:2]
        else:
            self._fonts = []
        self._render = self._render_in

    @lru_cache(maxsize=40000)  # noqa: B019 - per-process singleton
    def _render_in(self, key: str, ch: str) -> np.ndarray | None:
        import cv2

        from qts.synth.fonts import font_for

        fe = next((e for e in self._fonts if e.key == key), None)
        if fe is None:
            return None
        f = font_for(fe, 28)
        core, (ox, oy) = f.getmask2(ch, mode="L", anchor="ls")
        w, h = core.size
        img = np.zeros((48, 48), np.float32)
        if w and h:
            m = np.frombuffer(bytes(core), np.uint8).reshape(h, w).astype(np.float32) / 255.0
            x0, y0 = 6 + ox, 36 + oy  # same pen origin for every glyph of the font
            xs, ys = max(0, x0), max(0, y0)
            xe, ye = min(48, x0 + w), min(48, y0 + h)
            if xe > xs and ye > ys:
                img[ys:ye, xs:xe] = m[ys - y0 : ye - y0, xs - x0 : xe - x0]
        img = cv2.GaussianBlur(img, (0, 0), 0.8)
        v = img.ravel()
        nv = float(np.linalg.norm(v))
        return v / nv if nv > 0 else v

    def similarity(self, a: str, b: str) -> float | None:
        """Cosine similarity of the two glyphs drawn by one font that has both (None if none has)."""
        self._setup_render()
        if self._bank is None:
            return None
        for fe in self._fonts:
            if self._bank.has(fe, a) and self._bank.has(fe, b):
                ra, rb = self._render_in(fe.key, a), self._render_in(fe.key, b)
                if ra is not None and rb is not None:
                    return float(ra @ rb)
        return None

    def distinct(self, a: str, b: str) -> bool:
        """False when the two characters would look the same (homoglyphs / width variants)."""
        key = (a, b) if a < b else (b, a)
        r = self._ok.get(key)
        if r is not None:
            return r
        ok = True
        if unicodedata.normalize("NFKC", a) == unicodedata.normalize("NFKC", b):
            ok = False
        else:
            sim = self.similarity(a, b)
            cross = _family(a) != _family(b)
            if sim is not None and sim > (0.93 if cross else 0.998):
                ok = False
        self._ok[key] = ok
        return ok

    def neighbors(self, ch: str) -> list[str]:
        """Distinct lookalikes of ``ch`` that the query-side glyph stack can draw (else the query shows a bit pattern)."""
        return [c for c in self.map.get(ch, []) if can_render(c) and self.distinct(ch, c)]


_CONF: dict[str, Confusables] = {}


def get_confusables(cfg: SynthConfig | None = None) -> Confusables:
    cfg = cfg or SynthConfig()
    key = str(cfg.data_root)
    c = _CONF.get(key)
    if c is None:
        c = Confusables(cfg)
        _CONF[key] = c
    return c


# --------------------------------------------------------------------------------------------
def _same_class_char(ch: str, rng: np.random.Generator, cfg: SynthConfig | None) -> str:
    sc = _script(ch)
    if sc == "han":
        from qts.synth.text import get_text_source

        for _ in range(5):
            c = get_text_source(cfg).hanzi_char(rng)
            if c != ch:
                return c
        return "国" if ch != "国" else "家"
    pool = _POOLS.get(sc, _POOLS["lower"])
    if sc in ("upper", "lower") and rng.random() < 0.15:
        sw = ch.swapcase()
        if sw != ch:
            return sw
    for _ in range(5):
        c = pool[int(rng.integers(len(pool)))]
        if c != ch:
            return c
    return pool[0] if pool[0] != ch else pool[1]


def _inked(text: str) -> list[int]:
    return [i for i, c in enumerate(text) if not c.isspace()]


def _one(text: str, kind: str, rng: np.random.Generator, cfg: SynthConfig | None) -> str | None:
    ink = _inked(text)
    if not ink:
        return None
    if kind == "substitute":
        i = ink[int(rng.integers(len(ink)))]
        return text[:i] + _same_class_char(text[i], rng, cfg) + text[i + 1 :]
    if kind == "confusable":
        conf = get_confusables(cfg)
        order = [ink[int(j)] for j in rng.permutation(len(ink))]
        for i in order:
            nb = conf.neighbors(text[i])
            if nb:
                return text[:i] + nb[int(rng.integers(len(nb)))] + text[i + 1 :]
        return None
    if kind == "swap":
        pairs = [(a, b) for a, b in zip(ink, ink[1:]) if text[a] != text[b]]
        if not pairs:
            return None
        a, b = pairs[int(rng.integers(len(pairs)))]
        lst = list(text)
        lst[a], lst[b] = lst[b], lst[a]
        return "".join(lst)
    if kind == "insert":
        r = rng.random()
        if r < 0.3:
            pos = len(text)  # extend at the end: screen shows a prefix of the query
        elif r < 0.5:
            pos = 0
        else:
            pos = int(rng.integers(1, len(text))) if len(text) > 1 else len(text)
        ref = text[min(pos, len(text) - 1)]
        c = _same_class_char(ref if not ref.isspace() else text[ink[0]], rng, cfg)
        return text[:pos] + c + text[pos:]
    if kind == "delete":
        if len(ink) < 3:
            return None
        inner = ink[1:-1]
        i = inner[int(rng.integers(len(inner)))]
        out = text[:i] + text[i + 1 :]
        return " ".join(out.split()) if "  " in out else out
    if kind == "shuffle":
        if len(ink) < 3:
            return None
        chars = [text[i] for i in ink]
        for _ in range(6):
            perm = [chars[int(j)] for j in rng.permutation(len(chars))]
            if perm != chars:
                lst = list(text)
                for i, c in zip(ink, perm):
                    lst[i] = c
                return "".join(lst)
        return None
    if kind == "other_image":
        from qts.synth.text import get_text_source

        src = get_text_source(cfg)
        s = src.player_name(rng) if rng.random() < 0.3 else "".join(x.text for x in src.any_text(rng, max(4, len(text) + 4)))
        s = s.strip()
        if len(s) > max(2, len(text) * 2):
            st = int(rng.integers(0, len(s) - len(text) + 1)) if len(s) > len(text) else 0
            s = s[st : st + max(1, len(text))].strip()
        return s or None
    if kind == "random":
        n = max(1, len(ink) + int(rng.integers(-1, 2)))
        return "".join(_same_class_char(text[ink[int(rng.integers(len(ink)))]], rng, cfg) for _ in range(n))
    raise ValueError(f"unknown negative kind {kind}")


def make_near_negatives(
    text: str,
    rng: np.random.Generator,
    k: int = 1,
    *,
    kinds: dict[str, float] | Iterable[str] | None = None,
    forbid: Callable[[str], bool] | Iterable[str] | None = None,
    max_len: int = 64,
    cfg: SynthConfig | None = None,
    max_tries: int | None = None,
) -> list[tuple[str, str]]:
    """Up to ``k`` distinct strings near ``text`` that are *not* ``text``.

    ``forbid``: a predicate returning True for strings that must be rejected (e.g. "occurs on
    screen"), or an iterable of on-screen strings (a candidate is rejected if it is a substring of
    any of them).
    """
    if kinds is None:
        w = dict(DEFAULT_NEG_WEIGHTS)
    elif isinstance(kinds, dict):
        w = dict(kinds)
    else:
        w = {kd: 1.0 for kd in kinds}
    names = [kd for kd in w if w[kd] > 0]
    if not names:
        return []
    p = np.asarray([w[kd] for kd in names], np.float64)
    p /= p.sum()
    if forbid is None:
        reject: Callable[[str], bool] = lambda s: False
    elif callable(forbid):
        reject = forbid
    else:
        screen = [s for s in forbid if s]
        reject = lambda s: any(s in x for x in screen)
    out: list[tuple[str, str]] = []
    seen = {text}
    tries = max_tries or 8 * k + 8
    for _ in range(tries):
        if len(out) >= k:
            break
        kind = names[int(rng.choice(len(names), p=p))]
        cand = _one(text, kind, rng, cfg)
        if cand is None:
            continue
        cand = cand.strip()
        if not cand or cand in seen or len(cand) > max_len or not _inked(cand):
            continue
        if kind != "other_image" and kind != "random" and cand in text:
            continue
        if not can_render("".join(set(cand) - set(text))):
            continue  # a character introduced by the edit that the query glyph stack cannot draw
        if reject(cand):
            continue
        seen.add(cand)
        out.append((cand, kind))
    return out
