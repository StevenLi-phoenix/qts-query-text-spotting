"""Turn (frame, FrameLabel, queries) into the compact training targets of one sample (numpy, CPU side).

Per sample (stride-4 grid of h x w cells, cell (y, x) has its centre at pixel (4x + 2, 4y + 2)):

* ``char_map``  (h, w) int16      index into the sample's character table, -1 background, -2 ignore
* ``char_cp``   (Nc,) int32       code point of every table character
* ``align``     (M, 3) int32      rows (query k, table character c, query index i): pixel of character c may
                                  align to query position i (several rows per (k, c) = multi-positive)
* ``qcp``       (K, L) int32      query code points, -1 padding; ``qvalid`` (K,) bool; ``qneg`` (K,) int8
* ``match``     (K, h, w) uint8   1 kernel of a matched span, 0 negative, 255 ignore
* ``span_map``  (K, h, w) int8    span index for every cell inside a matched span's quadrilateral, else -1
* ``span_quad`` (K, S, 4, 2) f32  the quadrilaterals (pixels, reading order tl, tr, br, bl)
* ``span_full`` (K, S) bool       the span shows every inked character of the query on this one line (not
                                  occluded, cut by the frame or wrapped): an in-order chain must exist

Dense geometry targets and the dense multi-hot alignment target are expanded on the GPU from these.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace

import cv2
import numpy as np

from qts.data.glyphs import has_ink
from qts.model.config import MAX_QUERY_LEN, STRIDE
from qts.types import FrameLabel, QueryTarget, Span, TextInstance

log = logging.getLogger(__name__)

NEG_KINDS = ("random", "substitute", "confusable", "swap", "insert", "delete", "shuffle", "other_image")
_SHIFT = 4  # sub-pixel bits for cv2.fillPoly
_BG, _IGN = 0, 1  # raster codes before the -2 offset of ``char_map``


@dataclass
class EncodeConfig:
    stride: int = STRIDE
    max_len: int = MAX_QUERY_LEN
    num_queries: int = 6
    max_spans: int = 32  # per query (span ids are stored as int8)
    max_chars: int = 4096  # per image
    vis_min: float = 0.3  # CharBox.vis below this = not visible
    char_shrink: float = 0.8  # cells inside the shrunk glyph box carry the character, the rim is ignored
    kernel_half: float = 0.25  # match kernel = middle 2 * kernel_half of the text height ...
    kernel_min_px: float = 3.0  # ... but at least this half-height in pixels (so thin lines keep a cell row)
    kernel_half_max: float = 0.42
    end_shrink_h: float = 0.3  # kernel ends pulled in by min(end_shrink_h * height, end_shrink_w * width)
    end_shrink_w: float = 0.2
    context: int = 2  # +- neighbourhood of the context-consistency alignment rule


# ----------------------------------------------------------------------------- geometry helpers
def sub_quad(quad: np.ndarray, u0: float, u1: float, v0: float, v1: float) -> np.ndarray:
    """Bilinear sub-rectangle of a quadrilateral: u runs tl->tr (reading direction), v runs top->bottom."""
    tl, tr, br, bl = np.asarray(quad, dtype=np.float64)

    def pt(u: float, v: float) -> np.ndarray:
        return (1 - v) * ((1 - u) * tl + u * tr) + v * ((1 - u) * bl + u * br)

    return np.stack([pt(u0, v0), pt(u1, v0), pt(u1, v1), pt(u0, v1)]).astype(np.float32)


def quad_size(quad: np.ndarray) -> tuple[float, float]:
    """(width along reading direction, height) of a quadrilateral, averaged over opposite edges."""
    q = np.asarray(quad, dtype=np.float64)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return float(w), float(h)


def kernel_quad(quad: np.ndarray, cfg: EncodeConfig) -> np.ndarray:
    """Positive region of a span: its quadrilateral shrunk to the middle band and pulled in at both ends."""
    q = np.asarray(quad, dtype=np.float64)
    w, _ = quad_size(q)
    h_min = max(min(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1])), 1e-3)
    h_avg = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    half = float(np.clip(cfg.kernel_min_px / h_min, cfg.kernel_half, cfg.kernel_half_max))
    eu = min(cfg.end_shrink_h * h_avg, cfg.end_shrink_w * w) / max(w, 1e-3)
    return sub_quad(q, eu, 1 - eu, 0.5 - half, 0.5 + half)


def union_quad(char_quads: list[np.ndarray | None]) -> np.ndarray | None:
    """Quadrilateral spanned by the first and last drawn character of a run on one line.

    ``None`` entries (spaces, hidden characters, characters that sit on another line of a wrapped
    occurrence) may appear anywhere, including in the middle.
    """
    drawn = [np.asarray(q, dtype=np.float32) for q in char_quads if q is not None]
    if not drawn:
        return None
    first, last = drawn[0], drawn[-1]
    return np.stack([first[0], last[1], last[2], first[3]]).astype(np.float32)


def _fill(img: np.ndarray, quad: np.ndarray, value: int) -> None:
    pts = np.round(np.asarray(quad, dtype=np.float64) * (1 << _SHIFT)).astype(np.int32)
    cv2.fillPoly(img, [pts.reshape(-1, 1, 2)], int(value), lineType=cv2.LINE_8, shift=_SHIFT)


def _cells(img: np.ndarray, stride: int) -> np.ndarray:
    """Sample a full-resolution raster at the cell centres (pixel 4x+2, 4y+2)."""
    return img[stride // 2 :: stride, stride // 2 :: stride]


def _center_cell(quad: np.ndarray, stride: int, h: int, w: int) -> tuple[int, int] | None:
    cx, cy = np.asarray(quad, dtype=np.float64).mean(0)
    x, y = int(np.floor(cx / stride)), int(np.floor(cy / stride))
    return (y, x) if 0 <= x < w and 0 <= y < h else None


# ----------------------------------------------------------------------------- queries
def truncate_query(qt: QueryTarget, max_len: int) -> QueryTarget:
    """Queries longer than ``max_len`` are cut; spans are rebuilt from the surviving character quads."""
    if len(qt.text) <= max_len:
        return qt
    log.warning("query longer than %d characters, truncated: %r", max_len, qt.text[: max_len + 8])

    def cut(spans: list[Span]) -> list[Span]:
        out = []
        for s in spans:
            if len(s.char_quads) != len(qt.text):  # hand label without per-character boxes: keep the quad
                out.append(s)
                continue
            quads = list(s.char_quads[:max_len])
            quad = union_quad(quads)
            if quad is not None:
                out.append(replace(s, quad=quad, char_quads=quads))
        return out

    return QueryTarget(
        text=qt.text[:max_len], spans=cut(qt.spans), ignore_spans=cut(qt.ignore_spans), neg_kind=qt.neg_kind
    )


def _codes(text: str) -> np.ndarray:
    return np.fromiter((ord(c) for c in text), dtype=np.int64, count=len(text))


def _context_variants(inst: TextInstance, blocks: dict[int, dict[int, TextInstance]]) -> list[tuple[np.ndarray, int]]:
    """Strings in which the line is scored for context, with the offset of the line inside each.

    A line of a wrapped block is extended by its neighbouring lines, joined both without a separator and
    with one space (a line break stands for zero characters or one space of the query).
    """
    own = _codes(inst.text)
    if inst.block_id < 0:
        return [(own, 0)]
    lines = blocks.get(inst.block_id, {})
    prev, nxt = lines.get(inst.line_index - 1), lines.get(inst.line_index + 1)
    if prev is None and nxt is None:
        return [(own, 0)]
    p = _codes(prev.text) if prev is not None else np.zeros(0, np.int64)
    n = _codes(nxt.text) if nxt is not None else np.zeros(0, np.int64)
    sp = np.array([32], np.int64)
    return [
        (np.concatenate([p, own, n]), len(p)),
        (np.concatenate([p, sp[: len(p) > 0], own, sp[: len(n) > 0], n]), len(p) + int(len(p) > 0)),
    ]


def align_targets(text_codes: np.ndarray, variants: list[tuple[np.ndarray, int]], q: np.ndarray, ctx: int) -> np.ndarray:
    """Context-consistency rule. Returns a boolean (len(line), len(query)) matrix of allowed alignments.

    Screen character at line position p may align to query index i when q[i] equals it; among those
    candidates only the ones with the highest number of agreeing neighbours within +-ctx survive (ties
    all survive and are trained as multi-positives).
    """
    n, m = len(text_codes), len(q)
    cand = text_codes[:, None] == q[None, :]
    if not cand.any():
        return cand
    best = np.zeros((n, m), np.int32)
    for full, off in variants:
        eq = np.zeros((len(full) + 2 * ctx, m + 2 * ctx), bool)
        eq[ctx : ctx + len(full), ctx : ctx + m] = full[:, None] == q[None, :]
        score = np.zeros((n, m), np.int32)
        for d in range(-ctx, ctx + 1):
            if d:
                score += eq[ctx + off + d : ctx + off + d + n, ctx + d : ctx + d + m]
        np.maximum(best, score, out=best)
    best = np.where(cand, best, -1)
    return cand & (best == best.max(1, keepdims=True))


# ----------------------------------------------------------------------------- encoder
def encode_sample(
    image: np.ndarray, label: FrameLabel, queries: list[QueryTarget], cfg: EncodeConfig
) -> dict[str, np.ndarray]:
    """See the module docstring. ``image`` is (H, W, 3) uint8 with H and W multiples of 32."""
    hh, ww = image.shape[:2]
    s = cfg.stride
    h, w = hh // s, ww // s
    k_max, l_max, s_max = cfg.num_queries, cfg.max_len, cfg.max_spans

    # ---- character map -------------------------------------------------------------------------
    raster = np.zeros((hh, ww), np.int32)
    for quad in label.ignore:
        _fill(raster, quad, _IGN)
    chars: list[tuple[int, int, np.ndarray, float]] = []  # (instance, position, quad, vis)
    for ii, inst in enumerate(label.instances):
        if len(inst.chars) != len(inst.text):
            log.warning("instance %d: %d chars for text of length %d, skipped", ii, len(inst.chars), len(inst.text))
            continue
        for p, cb in enumerate(inst.chars):
            if cb is None:
                continue
            _fill(raster, cb.quad, _IGN)  # rim of visible glyphs and whole hidden glyphs: no alignment loss
            if cb.vis >= cfg.vis_min:
                chars.append((ii, p, np.asarray(cb.quad, np.float32), float(cb.vis)))
    if len(chars) > cfg.max_chars:
        log.warning("%d visible characters in one image, keeping the %d most visible", len(chars), cfg.max_chars)
        chars = sorted(chars, key=lambda c: -c[3])[: cfg.max_chars]
    order = sorted(range(len(chars)), key=lambda i: chars[i][3])  # most visible drawn last (on top)
    for ci in order:
        quad = chars[ci][2]
        centre = quad.mean(0, keepdims=True)
        _fill(raster, centre + (quad - centre) * cfg.char_shrink, ci + 2)
    char_map = _cells(raster, s).astype(np.int32) - 2  # -2 -> bg, -1 -> ignore (swapped below)
    present = np.zeros(len(chars) + 2, bool)
    present[np.unique(char_map) + 2] = True
    for ci, (_, _, quad, _) in enumerate(chars):  # tiny glyphs that fell between cell centres
        if not present[ci + 2]:
            cell = _center_cell(quad, s, h, w)
            if cell is not None and char_map[cell] < 0:
                char_map[cell] = ci
    cm = np.where(char_map == -2, -1, np.where(char_map == -1, -2, char_map)).astype(np.int16)

    # ---- queries -------------------------------------------------------------------------------
    queries = [truncate_query(q, l_max) for q in queries if len(q.text) > 0]
    if len(queries) > k_max:
        log.warning("%d queries for one image, keeping %d", len(queries), k_max)
        queries = queries[:k_max]
    qcp = np.full((k_max, l_max), -1, np.int32)
    qvalid = np.zeros(k_max, bool)
    qneg = np.full(k_max, -1, np.int8)
    match = np.zeros((k_max, h, w), np.uint8)
    span_map = np.full((k_max, h, w), -1, np.int8)
    span_quad = np.zeros((k_max, s_max, 4, 2), np.float32)
    span_full = np.zeros((k_max, s_max), bool)

    blocks: dict[int, dict[int, TextInstance]] = {}
    for inst in label.instances:
        if inst.block_id >= 0:
            blocks.setdefault(inst.block_id, {})[inst.line_index] = inst
    by_inst: dict[int, list[tuple[int, int]]] = {}
    for ci, (ii, p, _, _) in enumerate(chars):
        by_inst.setdefault(ii, []).append((ci, p))
    inst_codes = {ii: _codes(label.instances[ii].text) for ii in by_inst}
    inst_sets = {ii: set(c.tolist()) for ii, c in inst_codes.items()}
    inst_vars = {ii: _context_variants(label.instances[ii], blocks) for ii in by_inst}
    align_rows: list[np.ndarray] = []

    m_raster = np.zeros((hh, ww), np.uint8)
    s_raster = np.zeros((hh, ww), np.uint8)
    for k, qt in enumerate(queries):
        q = _codes(qt.text)
        qcp[k, : len(q)] = q
        qvalid[k] = True
        if qt.neg_kind in NEG_KINDS:
            qneg[k] = NEG_KINDS.index(qt.neg_kind)
        elif not qt.spans:
            qneg[k] = len(NEG_KINDS)  # negative of unknown kind
        # alignment targets for every on-screen character that occurs in the query
        qset = set(q.tolist())
        for ii, members in by_inst.items():
            if qset.isdisjoint(inst_sets[ii]):
                continue
            allowed = align_targets(inst_codes[ii], inst_vars[ii], q, cfg.context)
            ci = np.fromiter((m[0] for m in members), np.int64, len(members))
            pp = np.fromiter((m[1] for m in members), np.int64, len(members))
            rows, cols = np.nonzero(allowed[pp])
            if len(rows):
                align_rows.append(np.stack([np.full(len(rows), k), ci[rows], cols], 1))
        # match map: ignore regions first, then span bodies (ignore band + geometry support), then kernels
        m_raster[:] = 0
        s_raster[:] = 0
        for quad in label.ignore:
            _fill(m_raster, quad, 255)
        for sp in qt.ignore_spans:
            centre = np.asarray(sp.quad, np.float32).mean(0, keepdims=True)
            _fill(m_raster, centre + (np.asarray(sp.quad, np.float32) - centre) * 1.1, 255)
        spans = qt.spans
        if len(spans) > s_max:
            log.debug("query %r has %d spans, keeping %d (the rest is ignored)", qt.text, len(spans), s_max)
            for sp in spans[s_max:]:
                _fill(m_raster, sp.quad, 255)
            spans = spans[:s_max]
        inked = [has_ink(c) for c in qt.text]
        for si, sp in enumerate(spans):
            quad = np.asarray(sp.quad, np.float32)
            span_quad[k, si] = quad
            per_char = len(sp.char_quads) == len(qt.text)
            span_full[k, si] = sp.coverage >= 0.99 and (
                not per_char or all(q is not None for q, ink in zip(sp.char_quads, inked) if ink)
            )
            _fill(m_raster, quad, 255)
            _fill(s_raster, quad, si + 1)
        for sp in spans:
            _fill(m_raster, kernel_quad(sp.quad, cfg), 1)
        match[k] = _cells(m_raster, s)
        span_map[k] = _cells(s_raster, s).astype(np.int16) - 1
        for si, sp in enumerate(spans):  # a span too small to own a cell centre still gets one positive cell
            cell = _center_cell(sp.quad, s, h, w)
            if cell is not None and not ((span_map[k] == si) & (match[k] == 1)).any():
                match[k][cell] = 1
                span_map[k][cell] = si

    align = np.concatenate(align_rows).astype(np.int32) if align_rows else np.zeros((0, 3), np.int32)
    char_cp = np.fromiter((ord(label.instances[ii].text[p]) for ii, p, _, _ in chars), np.int32, len(chars))
    return {
        "image": np.ascontiguousarray(image),
        "char_map": cm,
        "char_cp": char_cp,
        "align": align,
        "qcp": qcp,
        "qvalid": qvalid,
        "qneg": qneg,
        "match": match,
        "span_map": span_map,
        "span_quad": span_quad,
        "span_full": span_full,
    }
