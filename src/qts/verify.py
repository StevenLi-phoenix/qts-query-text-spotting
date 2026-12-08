"""Chunk verification: re-check a long query's detections with short overlapping sub-queries.

Why: the model separates "one wrong character" reliably for short queries but scores long queries roughly by the
share of matching characters, so a 14-character near miss still fires (measured on ``synth_heldout``: with one
unrelated character replaced, 8% / 30% / 59% of the near misses still score >= 0.3 for 3-5 / 6-11 / 12-24 characters).
A short query is in-distribution and sharper. So a detection (the *parent*) of a long query is verified by cutting
the query into short overlapping windows, running every window as an ordinary query on the same frame, and asking,
window by window, "does the match map of this window light up where the window should be inside the parent?".

Pipeline (``ChunkVerifier.predict`` has the signature of ``Predictor.predict``):

1. ``plan_windows``: a query with at least ``min_len`` characters is cut into windows of ``lens`` characters (stride
   ``stride``, the last window flush with the end, extra windows until every inked character is covered at least
   ``min_cover`` times). A window never starts or ends with a space and needs ``min_ink`` inked characters. Queries
   shorter than ``min_len`` (<= 6 characters) are not cut and keep the model's own score.
2. the distinct windows of all queries run as extra queries of the same frame. At ``chunk_scale == 1`` they ride on
   the frame's own backbone pass (only the alignment/aggregator head runs per window, ~2 ms on GPU); at another scale
   one extra backbone pass serves all windows. The raw match maps are taken through ``Predictor.match_sink`` (the
   windows themselves are not decoded): a soft, threshold-free score keeps a weak but present match graded instead of 0.
3. for every parent detection, ``window_scores`` maps the parent quad to a flat unit rectangle (a homography, so
   rotation and perspective are handled), places each window at its expected interval along the reading direction
   (``char_edges``: per-character width model), and takes the mean match probability of the window map on the core
   band of that interval (best over a +-``slack`` character shift, which absorbs the width-model error).
4. ``char_scores`` / ``aggregate``: every inked character gets the mean score of the windows covering it (several
   windows cover each character, so one weak window dilutes but does not veto), and the characters are reduced by
   their minimum: one wrong character is covered by windows that all fail, whatever the length of the query.
   When the windows of a parent are weak across the board (median character score below ``min_evidence``: blur, tiny
   or dark text that short windows cannot read either) they carry no information and the parent keeps the model's own
   score instead of being vetoed. ``fuse_scores`` merges the result with the parent score; ``gain`` stretches the verified score (``1 - exp(-gain * x)``, ``gain=0`` leaves it raw)
   so that the useful operating point sits near the model's usual 0.3 (window maps are lower than whole-line maps).

Occurrences broken over several lines (one box per line, each box covering only part of the query) and partly
hidden occurrences give parents clearly shorter than the full query. ``fragment_ranges`` assigns such a parent the
sub-range of the query that fits its length and verifies best, and the score is scaled by how much of the query all
the parents of the query explain together (``completeness``), so a lone fragment cannot stand for the whole string.
"""

from __future__ import annotations

import logging
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Any

import cv2
import numpy as np

from qts.model.decode import DecodeConfig
from qts.types import Detection

log = logging.getLogger(__name__)

# ------------------------------------------------------------------------------------------------ width model
_NARROW = set("iljtfrI1|!.,:;'`")
_WIDE_LATIN = set("mwMW")
_PUNCT_NARROW = set("()[]{}-_/\\\"")


def char_width(ch: str) -> float:
    """Advance width of ``ch`` in units of the text height (a rough model: CJK / full-width = 1.0). Only used to
    place windows inside the parent; the matching tolerance absorbs the error (p95 about 0.4 character widths on the
    synthetic validation set)."""
    if ch.isspace():
        return 0.3
    if unicodedata.east_asian_width(ch) in ("W", "F"):
        return 1.0
    if ch in _NARROW:
        return 0.3
    if ch in _PUNCT_NARROW:
        return 0.38
    if ch in _WIDE_LATIN:
        return 0.85
    if ch.isdigit():
        return 0.55
    if ch.isascii() and ch.isalpha():
        return 0.65 if ch.isupper() else 0.52
    return 0.6


def char_edges(text: str) -> np.ndarray:
    """(len+1,) cumulative widths: character ``i`` occupies ``[edges[i], edges[i+1]]``."""
    return np.concatenate([[0.0], np.cumsum([char_width(c) for c in text])])


def is_ink(ch: str) -> bool:
    return not ch.isspace()


# ------------------------------------------------------------------------------------------------ config
@dataclass(frozen=True)
class VerifyConfig:
    # --- windows
    min_len: int = 7  # queries with fewer characters are not cut (<= 6 characters keep the model's score)
    lens: tuple[int, ...] = (4,)  # window lengths in characters; every length is tiled with ``stride``
    stride: int = 2
    min_cover: int = 2  # every inked character must lie in this many windows (as far as the query allows)
    min_ink: int = 2  # a window needs this many inked characters
    max_windows: int = 48  # per query; a longer query gets a coarser stride instead of a longer batch
    # --- position of a window inside the parent
    slack: float = 0.5  # the window may sit this many character widths off its expected place (best shift is taken)
    v_lo: float = 0.3  # the match map is read on this band of the parent's height (0 = top edge, 1 = bottom edge) ...
    v_hi: float = 0.7  # ... the model's training kernel is the middle half of the line
    # --- scores
    char_stat: str = "mean"  # per character, over the windows covering it: mean | max | top2
    agg: str = "min"  # over characters: min | q<percent> | mean | softmin<p>
    fuse: str = "child"  # with the parent score: child (verified score only) | min | geo | prod
    min_evidence: float = 0.0  # >0: when the median character score is below this the windows say nothing (blur, tiny text) and the parent score stands (0.2 trades precision for recall on blurry text, off by default)
    gain: float = 5.0  # verified score = 1 - exp(-gain * aggregated window score): window maps are weak, this puts the 85%-recall point near 0.3
    # --- fragments (one box per line, partly hidden text)
    fragment_ratio: float = 0.85  # a parent shorter than this share of the full query's expected length may be a fragment (fonts vary +-20%)
    range_tol: float = 0.3  # a fragment's candidate ranges have an expected length within this fraction of the box
    completeness_floor: float = 0.9  # fragments explaining at least this share of the query are not penalised
    # --- windows' own backbone pass
    chunk_scale: float = 1.0  # input scale the windows are run at (1.0 = the frame's own backbone pass)

    @staticmethod
    def from_opts(opts: str | None, base: VerifyConfig | None = None) -> VerifyConfig:
        """``"lens=4,6;stride=2;fuse=min"`` -> config (``;``-separated ``key=value``, tuples are comma lists)."""
        cfg = base or VerifyConfig()
        if not opts:
            return cfg
        types = {f.name: f.type for f in fields(VerifyConfig)}
        kw: dict[str, Any] = {}
        for item in opts.split(";"):
            if not item.strip():
                continue
            k, _, v = item.partition("=")
            k, v = k.strip(), v.strip()
            if k not in types:
                raise KeyError(f"unknown verify option {k!r}; known: {sorted(types)}")
            t = str(types[k])
            if k == "lens":
                kw[k] = tuple(int(x) for x in v.split(","))
            elif "int" in t:
                kw[k] = int(v)
            elif "float" in t:
                kw[k] = float(v)
            else:
                kw[k] = v
        return replace(cfg, **kw)


@dataclass(frozen=True)
class Window:
    start: int
    end: int  # exclusive; the window text is ``text[start:end]``


def _trim(text: str, a: int, b: int) -> tuple[int, int]:
    while a < b and not is_ink(text[a]):
        a += 1
    while b > a and not is_ink(text[b - 1]):
        b -= 1
    return a, b


def window_cover(text: str, wins: Sequence[Window]) -> np.ndarray:
    cover = np.zeros(len(text), np.int32)
    for w in wins:
        cover[w.start : w.end] += 1
    return cover


def plan_windows(text: str, cfg: VerifyConfig) -> list[Window]:
    """Windows of one query (empty = do not verify). Deterministic. Every inked character is covered at least
    ``min_cover`` times as far as the lengths allow (extra windows anchored on the short ones)."""
    n = len(text)
    ink = sum(is_ink(c) for c in text)
    if n < cfg.min_len or ink < max(cfg.min_ink, 2):
        return []
    stride = max(cfg.stride, 1)
    wins: dict[tuple[int, int], None] = {}
    for _ in range(64):  # a very long query gets a coarser stride instead of more than ``max_windows`` windows
        wins = {}
        for length in cfg.lens:
            length = min(length, n)
            starts = list(range(0, n - length + 1, stride))
            if starts[-1] != n - length:
                starts.append(n - length)
            for s in starts:
                a, b = _trim(text, s, s + length)
                if sum(is_ink(c) for c in text[a:b]) >= cfg.min_ink:
                    wins[(a, b)] = None
        if len(wins) <= cfg.max_windows:
            break
        stride += 1
    out = [Window(a, b) for a, b in wins]
    base = min(cfg.lens) if cfg.lens else 4
    cover = window_cover(text, out)
    for i in range(n):  # coverage repair: a not yet used window around the character, lengths close to the base length
        if not is_ink(text[i]) or cover[i] >= cfg.min_cover:
            continue
        done = False
        for length in (base, base - 1, base + 1, base - 2, base + 2, base + 3):
            if length < 2 or length > n or done:
                continue
            for s in sorted(range(max(0, i - length + 1), min(i, n - length) + 1), key=lambda s: abs(s + length / 2 - i)):
                a, b = _trim(text, s, s + length)
                w = Window(a, b)
                if a <= i < b and w not in out and sum(is_ink(c) for c in text[a:b]) >= cfg.min_ink:
                    out.append(w)
                    cover = window_cover(text, out)
                    done = True
                    break
    out.sort(key=lambda w: (w.start, w.end))
    return out


def window_texts(text: str, cfg: VerifyConfig) -> list[str]:
    return [text[w.start : w.end] for w in plan_windows(text, cfg)]


# ------------------------------------------------------------------------------------------------ geometry
def flat_transform(quad: np.ndarray) -> np.ndarray | None:
    """Homography image -> unit square of ``quad`` (u along the reading direction, v from the top to the bottom
    edge); None for a degenerate quad."""
    q = np.asarray(quad, np.float32).reshape(4, 2)
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    try:
        h = cv2.getPerspectiveTransform(q, unit)
    except cv2.error:
        return None
    return h if np.all(np.isfinite(h)) else None


def to_flat(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, h).reshape(-1, 2)


def quad_length_height(quad: np.ndarray) -> tuple[float, float]:
    q = np.asarray(quad, np.float64)
    length = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    height = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return float(length), float(height)


@dataclass
class MapSet:
    """Match probability maps (stride 4 of the image scaled by (sx, sy)) of the window queries of one frame."""

    probs: dict[str, np.ndarray]  # window text -> (h, w) probabilities
    sx: float = 1.0
    sy: float = 1.0


def sample_map(prob: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear samples of ``prob`` (cell centres at (i + 0.5) * 4 px) at cell coordinates ``x``, ``y``; 0 outside."""
    h, w = prob.shape
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    out = np.zeros(x.shape, np.float32)
    for dx, dy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        xi, yi = x0 + dx, y0 + dy
        ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
        out[ok] += wt[ok] * prob[yi[ok], xi[ok]].astype(np.float32)
    return out


_N_U, _N_V = 9, 3  # sample points per window along / across the band


def window_scores(
    parent_quad: np.ndarray,
    text: str,
    wins: Sequence[Window],
    maps: MapSet,
    cfg: VerifyConfig,
    char_range: tuple[int, int] | None = None,
) -> np.ndarray:
    """Soft score of every window inside ``parent_quad`` (0 = nothing lights up where the window should be).

    The window's match map is sampled on the core band of its expected interval of the parent (flat coordinates,
    homography), averaged, and the best of several shifts within +-``slack`` characters is kept.

    ``char_range=(i0, i1)``: the parent only covers ``text[i0:i1]`` (a fragment); the expected intervals are computed
    inside that range and windows outside it are NaN."""
    out = np.full(len(wins), 0.0 if char_range is None else np.nan, np.float64)
    h = flat_transform(parent_quad)
    if h is None:
        return np.where(np.isnan(out), np.nan, 0.0)
    hinv = np.linalg.inv(h)
    i0, i1 = char_range if char_range else (0, len(text))
    edges = char_edges(text)
    total = max(edges[i1] - edges[i0], 1e-6)
    shifts = np.arange(-cfg.slack, cfg.slack + 1e-6, 0.25) / total  # character widths -> flat u
    us = np.linspace(0.0, 1.0, _N_U)
    vs = np.linspace(cfg.v_lo, cfg.v_hi, _N_V)
    for k, w in enumerate(wins):
        if w.start < i0 or w.end > i1:
            continue
        prob = maps.probs.get(text[w.start : w.end])
        if prob is None:
            out[k] = 0.0
            continue
        e0, e1 = (edges[w.start] - edges[i0]) / total, (edges[w.end] - edges[i0]) / total
        uu = e0 + (e1 - e0) * us[None, :, None] + shifts[:, None, None]  # (S, U, 1)
        pts = np.stack(np.broadcast_arrays(uu, vs[None, None, :]), -1).reshape(-1, 2).astype(np.float32)
        xy = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), hinv).reshape(len(shifts), -1, 2)
        cx = xy[..., 0] * maps.sx / 4.0 - 0.5
        cy = xy[..., 1] * maps.sy / 4.0 - 0.5
        out[k] = float(sample_map(prob, cx, cy).mean(axis=1).max())
    return out


def char_scores(text: str, wins: Sequence[Window], ws: np.ndarray, how: str = "mean") -> np.ndarray:
    """(n,) per-character score over the windows covering the character; NaN for spaces and characters no (valid)
    window covers."""
    per: list[list[float]] = [[] for _ in text]
    for w, s in zip(wins, ws):
        if np.isnan(s):
            continue
        for i in range(w.start, w.end):
            per[i].append(float(s))
    out = np.full(len(text), np.nan)
    for i, v in enumerate(per):
        if not v or not is_ink(text[i]):
            continue
        if how == "mean":
            out[i] = float(np.mean(v))
        elif how == "max":
            out[i] = float(np.max(v))
        elif how == "top2":
            out[i] = float(np.mean(sorted(v)[-2:]))
        else:
            raise ValueError(f"unknown char_stat {how!r}")
    return out


def aggregate(cs: np.ndarray, agg: str) -> float:
    v = cs[~np.isnan(cs)]
    if v.size == 0:
        return 0.0
    if agg == "min":
        return float(v.min())
    if agg == "mean":
        return float(v.mean())
    if agg.startswith("q"):  # low quantile (lower interpolation: one bad character of a long string is not averaged away)
        return float(np.quantile(v, float(agg[1:]) / 100.0, method="lower"))
    if agg.startswith("softmin"):
        p = float(agg[7:] or 4)
        return float(np.mean(np.maximum(v, 1e-4) ** -p) ** (-1.0 / p))
    raise ValueError(f"unknown agg {agg!r}")


def fuse_scores(parent: float, child: float, how: str) -> float:
    if how == "child":
        return child
    if how == "min":
        return min(parent, child)
    if how == "geo":
        return float(np.sqrt(max(parent, 0.0) * max(child, 0.0)))
    if how == "prod":
        return parent * child
    raise ValueError(f"unknown fuse {how!r}")


@dataclass
class VerifyResult:
    score: float  # final, on the scale of a plain detection score
    parent: float
    child: float  # aggregated character score (1.0 when nothing was verified)
    verified: bool
    char_scores: np.ndarray | None = None
    window_scores: np.ndarray | None = None
    char_range: tuple[int, int] | None = None  # fragments: the part of the query this parent was matched against
    note: str = ""


def verify_detection(
    det: Detection,
    text: str,
    wins: Sequence[Window],
    maps: MapSet,
    cfg: VerifyConfig,
    char_range: tuple[int, int] | None = None,
) -> VerifyResult:
    """Verified score of one parent detection of ``text`` against the window maps ``maps``."""
    if not wins:
        return VerifyResult(det.score, det.score, 1.0, False, note="short")
    sub = [w for w in wins if char_range is None or (w.start >= char_range[0] and w.end <= char_range[1])]
    if not sub:
        return VerifyResult(det.score, det.score, 1.0, False, char_range=char_range, note="no-window-in-range")
    ws = window_scores(det.quad, text, sub, maps, cfg, char_range)
    cs = char_scores(text, sub, ws, cfg.char_stat)
    valid = cs[~np.isnan(cs)]
    if valid.size and float(np.median(valid)) < cfg.min_evidence:  # uninformative: do not veto, keep the model's own score
        return VerifyResult(det.score, det.score, 1.0, True, cs, ws, char_range, note="uninformative")
    x = aggregate(cs, cfg.agg)
    child = float(1.0 - np.exp(-cfg.gain * x)) if cfg.gain > 0 else x
    return VerifyResult(fuse_scores(det.score, child, cfg.fuse), det.score, child, True, cs, ws, char_range)


# ------------------------------------------------------------------------------------------------ fragments
def is_fragment(quad: np.ndarray, text: str, cfg: VerifyConfig) -> bool:
    """True when the box is clearly shorter than the whole query would be at this text height."""
    length, height = quad_length_height(quad)
    return length < cfg.fragment_ratio * char_edges(text)[-1] * max(height, 1e-6)


def fragment_ranges(quad: np.ndarray, text: str, cfg: VerifyConfig) -> list[tuple[int, int]]:
    """Sub-ranges ``[i0, i1)`` (starting and ending on ink) whose expected length at the box's text height is within
    ``range_tol`` of the box length: what a one-line piece of a wrapped (or partly hidden) occurrence can cover."""
    length, height = quad_length_height(quad)
    edges = char_edges(text)
    n = len(text)
    out: list[tuple[int, int]] = []
    for i0 in range(n):
        if not is_ink(text[i0]):
            continue
        for i1 in range(i0 + 1, n + 1):
            if is_ink(text[i1 - 1]) and abs((edges[i1] - edges[i0]) * height - length) <= cfg.range_tol * length:
                out.append((i0, i1))
    return out


def completeness(text: str, ranges: Sequence[tuple[int, int]]) -> float:
    """Share of the query's inked characters that the ranges of all its fragments cover."""
    ink = [i for i, c in enumerate(text) if is_ink(c)]
    if not ink:
        return 0.0
    cov = np.zeros(len(text), bool)
    for a, b in ranges:
        cov[a:b] = True
    return float(np.mean([cov[i] for i in ink]))


def verify_query(
    text: str,
    wins: Sequence[Window],
    dets: Sequence[Detection],
    maps: MapSet,
    cfg: VerifyConfig,
) -> list[VerifyResult]:
    """Verify all parent detections of one query (same order as ``dets``).

    A parent that is clearly shorter than the whole query is verified under several hypotheses -- it covers the whole
    query, or one of the sub-ranges that fit its length -- and keeps the best (ties go to the range whose length fits the
    box). The fragments' scores are then scaled by the share of the query that all fragments explain together."""
    if not wins:
        return [VerifyResult(d.score, d.score, 1.0, False, note="short") for d in dets]
    res: list[VerifyResult] = []
    frag_idx: list[int] = []
    edges = char_edges(text)
    for k, d in enumerate(dets):
        if not is_fragment(d.quad, text, cfg):
            res.append(verify_detection(d, text, wins, maps, cfg))
            continue
        length, height = quad_length_height(d.quad)
        best: VerifyResult | None = None
        best_key: tuple[float, float] = (-1.0, 0.0)
        for rng in [None, *fragment_ranges(d.quad, text, cfg)]:
            r = verify_detection(d, text, wins, maps, cfg, rng)
            if not r.verified:
                continue
            a, b = rng if rng else (0, len(text))
            misfit = abs((edges[b] - edges[a]) * height - length) / max(length, 1e-6)
            key = (round(r.score / 0.02), -misfit)  # best verification; among equals the range whose length fits the box
            if key > best_key:
                best, best_key = r, key
        res.append(best or VerifyResult(0.0, d.score, 0.0, True, note="fragment-no-range"))
        if res[-1].char_range is not None:  # a sub-range: the rest of the query must be explained by other fragments
            frag_idx.append(k)
    if frag_idx:
        ranges = [res[k].char_range for k in frag_idx if res[k].child >= 0.2 and res[k].char_range]
        comp = completeness(text, ranges)
        factor = min(1.0, comp / max(cfg.completeness_floor, 1e-6)) ** 2
        for k in frag_idx:
            res[k].score *= factor
            res[k].note = f"fragment completeness={comp:.2f}"
    return res


# ------------------------------------------------------------------------------------------------ predictor wrapper
NO_DECODE = DecodeConfig(bin_thr=2.0, min_score=2.0)  # window queries are read from their maps, never decoded


class _MapCollector:
    """``Predictor.match_sink``: keeps the probability maps of the wanted query strings."""

    def __init__(self, wanted: set[str]) -> None:
        self.wanted = wanted
        self.probs: dict[str, np.ndarray] = {}
        self.sx = self.sy = 1.0

    def __call__(self, texts: Sequence[str], match: np.ndarray, sx: float, sy: float) -> None:
        self.sx, self.sy = float(sx), float(sy)
        for t, m in zip(texts, match):
            if t in self.wanted:
                self.probs[t] = (1.0 / (1.0 + np.exp(-m.astype(np.float32)))).astype(np.float16)


class ChunkVerifier:
    """Wraps a ``Predictor``: ``predict`` has the same signature and return value, with every detection's score replaced
    by the verified score (geometry untouched, detections re-sorted). All windows of a frame share one backbone pass;
    the cost of the windows is charged to the queries that needed them (``per_query``). Extra keys of the timing dict:
    ``verify`` (bookkeeping ms), ``n_windows`` (distinct window queries), ``chunk_ms`` (window queries, head only)."""

    def __init__(self, predictor: Any, cfg: VerifyConfig | None = None) -> None:
        self.predictor = predictor
        self.cfg = cfg or VerifyConfig()
        self.last_info: list[list[VerifyResult]] = []

    def __getattr__(self, name: str) -> Any:  # everything else (scales, device, ...) is the wrapped predictor's
        return getattr(self.predictor, name)

    def predict(
        self, image: np.ndarray, queries: Sequence[str], scales: Sequence[float] | None = None
    ) -> tuple[list[list[Detection]], dict[str, Any]]:
        from qts.infer import parse_scales  # lazy: qts.infer imports this module from its CLI

        cfg, pred = self.cfg, self.predictor
        texts = list(queries)
        plans = [plan_windows(q, cfg) for q in texts]
        chunks = list(dict.fromkeys(q[w.start : w.end] for q, p in zip(texts, plans) for w in p))
        own = set(texts)
        extra = [c for c in chunks if c not in own]
        user_scales = tuple(pred.scales if scales is None else parse_scales(scales))
        shared = cfg.chunk_scale == 1.0 and user_scales == (1.0,)
        collector = _MapCollector(set(chunks))
        old_sink, old_ovr = pred.match_sink, dict(pred.decode_override)
        t_chunk = 0.0
        try:
            if shared:  # windows are extra queries of the same pass
                pred.match_sink, pred.decode_override = collector, {**old_ovr, **{c: NO_DECODE for c in extra}}
                res, tm = pred.predict(image, texts + extra, scales)
                parents = res[: len(texts)]
                per_query = list(tm["per_query"][: len(texts)])
                t_chunk = float(sum(tm["per_query"][len(texts) :]))
            else:  # windows at their own scale: one extra backbone pass for all windows of the frame
                parents, tm = pred.predict(image, texts, scales)
                per_query = list(tm["per_query"])
                if chunks:
                    pred.match_sink, pred.decode_override = collector, {**old_ovr, **{c: NO_DECODE for c in chunks}}
                    _, tmc = pred.infer_scales(image, chunks, [cfg.chunk_scale])
                    tm = dict(tm)
                    tm["image"] = tm["image"] + float(tmc["backbone"])
                    t_chunk = float(sum(tmc["per_query"]))
        finally:
            pred.match_sink, pred.decode_override = old_sink, old_ovr
        maps = MapSet(collector.probs, collector.sx, collector.sy)
        t0 = time.perf_counter()
        out: list[list[Detection]] = []
        info: list[list[VerifyResult]] = []
        for q, p, dets in zip(texts, plans, parents):
            vr = verify_query(q, p, dets, maps, cfg)
            order = sorted(range(len(dets)), key=lambda j: -vr[j].score)
            out.append([Detection(quad=dets[j].quad, score=float(vr[j].score), track_id=dets[j].track_id) for j in order])
            info.append([vr[j] for j in order])
        self.last_info = info
        t_ver = (time.perf_counter() - t0) * 1e3
        need = [len(p) for p in plans]
        tot = sum(need)
        n = max(len(texts), 1)
        pq = [per_query[i] + (t_chunk * need[i] / tot if tot else 0.0) + t_ver / n for i in range(len(texts))]
        tm2 = dict(tm)
        tm2.update({"per_query": pq, "verify": t_ver, "n_windows": len(chunks), "chunk_ms": t_chunk})
        log.debug("verify: %d queries -> %d distinct windows, window queries %.1f ms, bookkeeping %.2f ms", len(texts), len(chunks), t_chunk, t_ver)
        return out, tm2
