"""Query sampling and ground truth (docs/DESIGN.md section 1).

* :func:`query_target` — the ground truth of an arbitrary query string for one ``FrameLabel``:
  every occurrence on a single line, across the line breaks of a wrapped paragraph
  (``block_id``), and as the visible prefix of a UI-truncated line, classified into positive spans,
  ignore spans or nothing by the coverage / truncation / legibility rules.
* :func:`sample_queries` — a mix of positives (whole lines, words/phrases, fields such as names
  or numbers, 1–2 character queries, paragraph queries crossing line breaks, long sentences up to
  ``max_len``) and verified near-negatives.
* :func:`verified_negatives` — near-negatives of any string checked against a label.

Rules implemented (per occurrence; "inked" = non-space query characters):

1. ``geo`` (character visible geometrically: vis / fade) ≥ 0.3 for < 30 % of inked chars →
   not an occurrence (hidden / out of frame).
2. Illegible: median effective em size of the visible characters < ``min_px`` (6 px), or the
   line's effective opacity < ``min_opacity`` → ignore span.
3. Truncated line (prefix + ellipsis): visible-prefix share of the query < 40 % → nothing,
   40–60 % → ignore, ≥ 60 % → continue with 4.
4. ``vis`` ≥ 0.3 for ≥ 60 % of inked chars → positive span(s) (one per line); otherwise ignore.

A line break inside a paragraph matches the separator the layout actually removed (a space for
word wrapping, nothing for CJK wrapping, stored as ``style["wrap_sep"]``); a query using the other
separator at a break gets ignore spans.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace

import cv2
import numpy as np

from qts.synth.negatives import DEFAULT_NEG_WEIGHTS, make_near_negatives
from qts.types import FUZZY_KINDS, FrameLabel, QueryTarget, Span, TextInstance

log = logging.getLogger(__name__)

MIN_PX = 6.0
MIN_OPACITY = 0.35
VIS_T = 0.3
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef\u3000-\u303f]")
_ELLIPSES = ("…", "...")

Pos = tuple[int, int] | None  # (instance index, char index) or None (separator / cut away)


# --------------------------------------------------------------------------------------------
# Label index
# --------------------------------------------------------------------------------------------
@dataclass
class _Block:
    insts: list[int]  # instance indices in line order
    text: str  # joined with the real separators
    pos: list[Pos]  # joined position -> (inst, char) or None for separators
    alt_text: str  # joined with the opposite separators
    alt_pos: list[Pos]


def _default_sep(prev: str, nxt: str) -> str:
    if prev and nxt and _CJK.match(prev[-1]) and _CJK.match(nxt[0]):
        return ""
    return " "


class LabelIndex:
    def __init__(self, label: FrameLabel) -> None:
        self.label = label
        self.insts = label.instances
        self.blocks: list[_Block] = []
        groups: dict[int, list[int]] = {}
        for i, inst in enumerate(self.insts):
            if inst.block_id >= 0:
                groups.setdefault(inst.block_id, []).append(i)
        for bid in sorted(groups):
            ids = sorted(groups[bid], key=lambda j: self.insts[j].line_index)
            if len(ids) < 2:
                continue
            text, pos, alt, apos = "", [], "", []
            for n, j in enumerate(ids):
                t = self.insts[j].text
                if n > 0:
                    prev_inst = self.insts[ids[n - 1]]
                    # lines must be consecutive to join
                    if self.insts[j].line_index != prev_inst.line_index + 1:
                        sep = "\n"  # a missing line: never matches across
                    else:
                        sep = self.insts[j].style.get("wrap_sep")
                        if sep is None:
                            sep = _default_sep(prev_inst.text, t)
                    text += sep
                    pos += [None] * len(sep)
                    asep = sep if sep == "\n" else ("" if sep == " " else " ")
                    alt += asep
                    apos += [None] * len(asep)
                text += t
                pos += [(j, c) for c in range(len(t))]
                alt += t
                apos += [(j, c) for c in range(len(t))]
            self.blocks.append(_Block(ids, text, pos, alt, apos))

    # ---------------------------------------------------------------- per char attributes
    def char_info(self, i: int, c: int) -> tuple[float, float, float, float] | None:
        """(vis, geo, px, opacity) of instance i char c; None for spaces."""
        inst = self.insts[i]
        cb = inst.chars[c]
        if cb is None:
            return None
        st = inst.style or {}
        fade = float(st.get("fade", 1.0))
        opacity = float(st.get("opacity", fade))
        vis = float(cb.vis)
        geo = vis / fade if fade > 0.03 else 0.0
        cpx = st.get("char_px")
        if cpx is not None and c < len(cpx) and cpx[c] is not None:
            px = float(cpx[c])
        else:
            px = _line_height(inst)
        return vis, min(1.0, geo), px, opacity


def _line_height(inst: TextInstance) -> float:
    q = np.asarray(inst.quad, np.float32)
    return float((np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2)


def _find_all(hay: str, needle: str) -> list[int]:
    out, st = [], 0
    while True:
        i = hay.find(needle, st)
        if i < 0:
            return out
        out.append(i)
        st = i + 1


# --------------------------------------------------------------------------------------------
# Geometry
# --------------------------------------------------------------------------------------------
def span_quad(inst: TextInstance, char_idx: list[int]) -> np.ndarray:
    """Quad covering the given characters, in the line's own (possibly perspective) frame."""
    quads = [np.asarray(inst.chars[c].quad, np.float32) for c in char_idx if inst.chars[c] is not None]
    if not quads:
        raise ValueError("no inked characters")
    pts = np.concatenate(quads)
    Q = np.asarray(inst.quad, np.float32)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    area = abs(cv2.contourArea(Q))
    if area > 1e-3:
        try:
            Hm = cv2.getPerspectiveTransform(Q, unit)
            uv = cv2.perspectiveTransform(pts[None].astype(np.float32), Hm)[0]
            if np.all(np.isfinite(uv)):
                u0, v0 = uv.min(axis=0)
                u1, v1 = uv.max(axis=0)
                rect = np.float32([[u0, v0], [u1, v0], [u1, v1], [u0, v1]])
                Hi = cv2.getPerspectiveTransform(unit, Q)
                out = cv2.perspectiveTransform(rect[None], Hi)[0]
                if np.all(np.isfinite(out)):
                    return out.astype(np.float32)
        except cv2.error:
            pass
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


# --------------------------------------------------------------------------------------------
# Occurrence classification
# --------------------------------------------------------------------------------------------
def _classify(
    idx: LabelIndex,
    query: str,
    pos: list[Pos],
    *,
    truncated: bool,
    force_ignore: bool,
    min_px: float,
    min_opacity: float,
) -> tuple[str, list[Span]]:
    """pos[k] = screen location of query[k] (None if cut away / separator). Returns (cls, spans)."""
    inked = [k for k, ch in enumerate(query) if not ch.isspace()]
    if not inked:
        return "none", []
    n_ink = len(inked)
    infos: dict[int, tuple[float, float, float, float]] = {}
    for k in inked:
        p = pos[k]
        if p is None:
            continue
        ci = idx.char_info(*p)
        if ci is not None:
            infos[k] = ci
    geo_ok = [k for k in infos if infos[k][1] >= VIS_T]
    if len(geo_ok) / n_ink < 0.3:
        return "none", []
    present = [k for k in inked if pos[k] is not None]
    cls: str
    if truncated:
        share = len(present) / n_ink
        if share < 0.4:
            return "none", []
        cls = "ignore" if share < 0.6 else "check"
    else:
        cls = "check"
    if cls == "check":
        pxs = sorted(infos[k][2] for k in geo_ok)
        med_px = pxs[len(pxs) // 2]
        min_op = min(infos[k][3] for k in geo_ok)
        if force_ignore or med_px < min_px or min_op < min_opacity:
            cls = "ignore"
        else:
            vis_ok = [k for k in infos if infos[k][0] >= VIS_T]
            cls = "pos" if len(vis_ok) / n_ink >= 0.6 else "ignore"
    # build one span per line
    coverage = sum(1 for k in infos if infos[k][0] >= VIS_T) / n_ink
    by_inst: dict[int, list[int]] = {}
    for k in inked:
        p = pos[k]
        if p is None or k not in infos:
            continue
        if cls == "pos" and infos[k][0] < VIS_T:
            continue
        if cls == "ignore" and infos[k][1] <= 0.0:
            continue
        by_inst.setdefault(p[0], []).append(k)
    spans: list[Span] = []
    for i, ks in by_inst.items():
        inst = idx.insts[i]
        cq: list[np.ndarray | None] = [None] * len(query)
        for k in ks:
            cq[k] = np.asarray(inst.chars[pos[k][1]].quad, np.float32)  # type: ignore[index]
        try:
            quad = span_quad(inst, [pos[k][1] for k in ks])  # type: ignore[index]
        except ValueError:
            continue
        spans.append(Span(quad=quad, char_quads=cq, track_id=inst.track_id, instance_index=i, coverage=round(coverage, 4)))
    if not spans:
        return "none", []
    return cls, spans


def _target(
    idx: LabelIndex, query: str, neg_kind: str | None, min_px: float, min_opacity: float
) -> QueryTarget:
    spans: list[Span] = []
    ign: list[Span] = []
    L = len(query)
    if L == 0:
        return QueryTarget(text=query, spans=[], neg_kind=neg_kind)

    def add(cls: str, ss: list[Span]) -> None:
        if cls == "pos":
            spans.extend(ss)
        elif cls == "ignore":
            ign.extend(ss)

    # 1) single lines
    for i, inst in enumerate(idx.insts):
        t = inst.text
        for st in _find_all(t, query):
            pos: list[Pos] = [(i, st + k) for k in range(L)]
            add(*_classify(idx, query, pos, truncated=False, force_ignore=False, min_px=min_px, min_opacity=min_opacity))
        # 3) truncated: the query extends past the visible prefix of the full string
        if inst.truncated and inst.full_text:
            vis_len = len(t)
            for e in _ELLIPSES:
                if t.endswith(e):
                    vis_len = len(t) - len(e)
                    break
            full = inst.full_text
            for st in _find_all(full, query):
                if st < vis_len < st + L:
                    pos = [(i, st + k) if st + k < vis_len else None for k in range(L)]
                    add(*_classify(idx, query, pos, truncated=True, force_ignore=False, min_px=min_px, min_opacity=min_opacity))
    # 2) across line breaks of wrapped paragraphs
    for b in idx.blocks:
        for text, bpos, alt in ((b.text, b.pos, False), (b.alt_text, b.alt_pos, True)):
            for st in _find_all(text, query):
                seg = bpos[st : st + L]
                lines = {p[0] for p in seg if p is not None}
                if len(lines) < 2:
                    continue
                add(*_classify(idx, query, list(seg), truncated=False, force_ignore=alt, min_px=min_px, min_opacity=min_opacity))
    return QueryTarget(text=query, spans=spans, ignore_spans=ign, neg_kind=neg_kind)


def query_target(
    query: str,
    label: FrameLabel,
    *,
    neg_kind: str | None = None,
    min_px: float = MIN_PX,
    min_opacity: float = MIN_OPACITY,
    index: LabelIndex | None = None,
) -> QueryTarget:
    """Ground truth of ``query`` in ``label`` (all occurrences)."""
    return _target(index or LabelIndex(label), query, neg_kind, min_px, min_opacity)


def verified_negatives(
    text: str,
    label: FrameLabel,
    rng: np.random.Generator,
    k: int = 1,
    *,
    kinds: dict[str, float] | None = None,
    max_len: int = 64,
    index: LabelIndex | None = None,
) -> list[QueryTarget]:
    """Near-negatives of ``text`` that have neither spans nor ignore spans in ``label``."""
    idx = index or LabelIndex(label)

    def on_screen(s: str) -> bool:
        t = _target(idx, s, None, MIN_PX, MIN_OPACITY)
        return bool(t.spans or t.ignore_spans) or _loose_present(idx, s)

    out: list[QueryTarget] = []
    for s, kind in make_near_negatives(text, rng, k, kinds=kinds, forbid=on_screen, max_len=max_len):
        out.append(QueryTarget(text=s, spans=[], ignore_spans=[], neg_kind=kind))
    return out


def _loose_present(idx: LabelIndex, s: str) -> bool:
    """Also reject strings that occur in hidden / illegible text (safety for negatives)."""
    for inst in idx.insts:
        if s in inst.text or (inst.full_text and s in inst.full_text):
            return True
    for b in idx.blocks:
        if s in b.text or s in b.alt_text:
            return True
    return False


# --------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------
# Target mix of positive query types (names stay well under a third).
_POS_TYPES: dict[str, float] = {
    "line": 0.18,
    "name": 0.15,
    "field": 0.09,
    "word": 0.16,
    "short": 0.11,
    "number": 0.07,
    "block": 0.1,
    "long": 0.08,
    "trunc": 0.03,
    "multi": 0.03,
}
_NUM_RX = re.compile(r"[+\-]?\d[\d,.:/%]*")
_WORD_RX = re.compile(r"\S+")


def _visible_inst(inst: TextInstance) -> bool:
    return any(c is not None and c.vis >= VIS_T for c in inst.chars)


def _window(rng: np.random.Generator, s: str, lo: int, hi: int) -> str | None:
    s = s.strip()
    if not s:
        return None
    n = len(s)
    hi = min(hi, n)
    if hi < lo:
        return None
    ln = int(rng.integers(lo, hi + 1))
    st = int(rng.integers(0, n - ln + 1))
    out = s[st : st + ln].strip()
    return out if out and not out.isspace() else None


def _candidates(idx: LabelIndex, rng: np.random.Generator, max_len: int) -> dict[str, list[str]]:
    c: dict[str, list[str]] = {t: [] for t in _POS_TYPES}
    vis_insts = [i for i, inst in enumerate(idx.insts) if _visible_inst(inst)]
    counts: dict[str, int] = {}
    for i in vis_insts:
        inst = idx.insts[i]
        t = inst.text.strip()
        if not t:
            continue
        counts[t] = counts.get(t, 0) + 1
        if len(t) <= max_len:
            c["line"].append(t)
        else:
            w = _window(rng, t, 20, max_len)
            if w:
                c["long"].append(w)
        if len(t) > 32:
            w = _window(rng, t, 33, max_len)
            if w:
                c["long"].append(w)
        for a, b, role in (inst.style or {}).get("fields", []):
            f = inst.text[a:b].strip()
            if f and len(f) <= max_len:
                (c["name"] if role in ("name", "clan") else c["field"]).append(f)
        words = _WORD_RX.findall(t)
        if len(words) >= 2:
            n = int(rng.integers(1, min(4, len(words)) + 1))
            st = int(rng.integers(0, len(words) - n + 1))
            ph = " ".join(words[st : st + n])
            if ph != t and len(ph) <= max_len:
                c["word"].append(ph)
        if _CJK.search(t):
            w = _window(rng, t, 2, min(10, len(t)))
            if w:
                c["word"].append(w)
        ink = [ch for ch in t if not ch.isspace()]
        if ink:
            c["short"].append(ink[int(rng.integers(len(ink)))])
            w = _window(rng, t, 2, 2)
            if w and len(w.replace(" ", "")) >= 1:
                c["short"].append(w)
        for m in _NUM_RX.findall(t):
            if m.strip():
                c["number"].append(m.strip())
        if inst.truncated and inst.full_text and len(inst.full_text) <= max_len:
            c["trunc"].append(inst.full_text.strip())
    for b in idx.blocks:
        if not any(i in vis_insts for i in b.insts):
            continue
        bt = b.text.replace("\n", " ").strip()
        if "\n" in b.text:
            continue
        if len(bt) <= max_len:
            c["block"].append(bt)
        # a window crossing a line break
        cuts = [k for k, p in enumerate(b.pos) if p is not None and k > 0 and b.pos[k - 1] is not None and b.pos[k - 1][0] != p[0]]
        seps = [k for k, p in enumerate(b.pos) if p is None]
        brk = (cuts + seps)
        if brk:
            k = brk[int(rng.integers(len(brk)))]
            lo = int(rng.integers(max(0, k - 12), k))
            hi = int(rng.integers(k + 1, min(len(b.text), k + 12) + 1))
            w = b.text[lo:hi].strip()
            if w and "\n" not in w and len(w) <= max_len:
                c["block"].append(w)
        if len(bt) > 32:
            w = _window(rng, bt, 33, max_len)
            if w:
                c["long"].append(w)
    c["multi"] = [t for t, n in counts.items() if n >= 2 and len(t) <= max_len]
    return c


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance (insert / delete / substitute, each 1)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _multi_edit(
    src: str, start: str, rng: np.random.Generator, n_min: int, on_screen: Callable[[str], bool], max_len: int
) -> str | None:
    """Keep editing ``start`` (already one edit from ``src``) until it is ``n_min`` edits from ``src``; None when
    that fails or the result is on screen."""
    cur = start
    for _ in range(4 * n_min + 8):
        if edit_distance(src, cur) >= n_min:
            break
        nxt = make_near_negatives(cur, rng, 1, kinds=FUZZY_KINDS, max_len=max_len)
        if nxt:
            cur = nxt[0][0]
    if edit_distance(src, cur) < n_min or on_screen(cur):
        return None
    return cur


def sample_queries(
    label: FrameLabel,
    rng: np.random.Generator,
    k: int,
    *,
    max_len: int = 64,
    pos_frac: float = 0.5,
    neg_weights: dict[str, float] | None = None,
    max_ignore_only: float = 0.1,
    fuzzy_min_len: int = 0,
    multi_edit_frac: float = 0.5,
) -> list[QueryTarget]:
    """``k`` queries with ground truth for one frame: ~``pos_frac`` positives, rest verified negatives.

    ``fuzzy_min_len`` > 0 (fuzzy matching, docs/DESIGN.md section 1): a query that differs by ONE edit
    (substitute / confusable / swap / insert / delete) from an on-screen string with at least that many inked
    characters is a positive whose box is the box of the on-screen string (``Span.char_quads`` empty: the
    characters no longer correspond one to one). Shorter strings keep their one-edit variants as negatives.
    So that "one edit" does not grow into "roughly similar", ``multi_edit_frac`` of these draws are edited
    further instead, until they are at least max(3, 20 % of the inked length) edits away from the on-screen
    string, and stay negatives (``neg_kind`` "multi_edit"): another player's similar name, a different
    subtitle with the same ending.

    Queries whose only occurrences are ambiguous (ignore spans, e.g. tiny or faded text) can be
    returned with ``neg_kind=None`` and no spans (at most ``max_ignore_only`` of ``k``); they carry
    no positive loss but their ignore regions must not be punished.
    """
    idx = LabelIndex(label)
    cands = _candidates(idx, rng, max_len)
    out: list[QueryTarget] = []
    used: set[str] = set()
    n_pos = int(round(k * pos_frac))
    n_ign_max = int(np.floor(k * max_ignore_only))
    n_ign = 0
    types = [t for t in _POS_TYPES if cands.get(t)]
    pos_sources: list[str] = []
    tries = 0
    while types and sum(1 for q in out if q.present) < n_pos and tries < 6 * n_pos + 10:
        tries += 1
        w = np.asarray([_POS_TYPES[t] for t in types], np.float64)
        t = types[int(rng.choice(len(types), p=w / w.sum()))]
        pool = cands[t]
        q = pool[int(rng.integers(len(pool)))].strip()
        if not q or q in used or len(q) > max_len:
            continue
        tgt = _target(idx, q, None, MIN_PX, MIN_OPACITY)
        if tgt.present:
            out.append(tgt)
            used.add(q)
            pos_sources.append(q)
        elif tgt.ignore_spans and n_ign < n_ign_max:
            out.append(tgt)
            used.add(q)
            n_ign += 1
    # negatives
    n_neg = k - len(out)
    srcs = pos_sources + [x for t in ("line", "name", "field", "word", "block") for x in cands.get(t, [])]
    neg_w = neg_weights or DEFAULT_NEG_WEIGHTS

    def on_screen(s: str) -> bool:
        if s in used:
            return True
        tq = _target(idx, s, None, MIN_PX, MIN_OPACITY)
        return bool(tq.spans or tq.ignore_spans) or _loose_present(idx, s)

    guard = 0
    while n_neg > 0 and guard < 4 * k + 10:
        guard += 1
        if srcs and rng.random() < 0.9:
            src = srcs[int(rng.integers(len(srcs)))]
        else:
            from qts.synth.text import get_text_source

            src = get_text_source().player_name(rng) if rng.random() < 0.3 else get_text_source().zh_phrase(rng)
        negs = make_near_negatives(src, rng, 1, kinds=neg_w, forbid=on_screen, max_len=max_len)
        for s, kind in negs:
            fuzzy = None
            n_ink = sum(1 for c in src if not c.isspace())
            if fuzzy_min_len > 0 and kind in FUZZY_KINDS and n_ink >= fuzzy_min_len:
                tq = _target(idx, src, None, MIN_PX, MIN_OPACITY)
                src_on = bool(tq.spans or tq.ignore_spans)
                far = None
                if src_on and multi_edit_frac > 0 and rng.random() < multi_edit_frac:
                    far = _multi_edit(src, s, rng, max(3, int(np.ceil(0.2 * n_ink))), on_screen, max_len)
                if far is not None:
                    s, kind = far, "multi_edit"
                elif src_on:  # the source really is on screen: its one-edit variant matches there
                    fuzzy = QueryTarget(
                        text=s,
                        spans=[replace(sp, char_quads=[]) for sp in tq.spans],
                        ignore_spans=[replace(sp, char_quads=[]) for sp in tq.ignore_spans],
                        neg_kind=None,
                    )
            out.append(fuzzy or QueryTarget(text=s, spans=[], ignore_spans=[], neg_kind=kind))
            used.add(s)
            n_neg -= 1
    # truncated-short negatives (screen shows < 40 % of the query + ellipsis) are produced by
    # the "trunc" positives path when they classify as nothing; label them honestly here.
    order = rng.permutation(len(out))
    res = [out[int(i)] for i in order]
    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            "sample_queries: k=%d pos=%d ign_only=%d neg=%d cand_types=%s",
            k, sum(q.present for q in res), n_ign, sum(q.neg_kind is not None for q in res),
            {t: len(v) for t, v in cands.items() if v},
        )
    return res
