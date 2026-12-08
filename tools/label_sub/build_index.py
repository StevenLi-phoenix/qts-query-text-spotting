"""Merge the clip labels into the eval set: ``python -m tools.label_sub.build_index`` -> ``data/eval/ksp_subs/index.jsonl``.

Per frame and per query text of the clip one ``QueryTarget``:
  * state ``pos``  -> one ``Span`` per visual line (tight quad of the visible glyph fill, per-character quads, stable
    ``track_id``, ``coverage`` = visible fraction of the query's inked characters);
  * state ``ign``  -> the same spans in ``ignore_spans`` (tiny / faded / mostly out of frame);
  * otherwise      -> negative (``neg_kind="other_image"``: a string that is a subtitle elsewhere in the clip).
The quads written here are the white glyph fill only (``index.fill_only.jsonl``); ``tools.label_sub.outline`` grows them to
fill + black outline (the project's box convention) and writes ``index.jsonl``.
``frame`` is the decoded-frame number of the source video, ``t`` its PTS, coordinates are 1280x720 px.
"""

from __future__ import annotations

import json
import logging

import numpy as np

from qts.io import EvalItem, write_index
from qts.types import QueryTarget, Span
import cv2

from tools.label_sub.common import CLIPS, OUT, W, WORK, char_fractions, quad_height, sub_quad
from tools.label_sub.ink import ink_mask, rectify
from tools.label_sub.labels import LABEL_DIR, LineObs, QDef, load_labels

log = logging.getLogger("label_sub.build")
CLIP_ORDER = list(CLIPS)


def line_span(q: QDef, li: int, obs: LineObs, track_id: int) -> Span:
    quad = np.asarray(obs.quad, np.float64)
    text = q.text
    offs = sum(len(l) + 1 for l in q.lines[:li])
    line = q.lines[li]
    w_vis = float(np.linalg.norm(quad[1] - quad[0]))
    full_w = obs.full_w if obs.full_w > w_vis + 1e-6 else w_vis
    u = (quad[1] - quad[0]) / max(w_vis, 1e-9)
    left_cut = full_w > w_vis + 1e-6 and quad[:, 0].min() <= 10.0
    right_cut = full_w > w_vis + 1e-6 and quad[:, 0].max() >= W - 10.0
    hidden = full_w - w_vis
    if left_cut and not right_cut:
        F = quad.copy()
        F[0] -= u * hidden
        F[3] -= u * hidden
        v0, v1 = hidden / full_w, 1.0
    elif right_cut and not left_cut:
        F = quad.copy()
        F[1] += u * hidden
        F[2] += u * hidden
        v0, v1 = 0.0, w_vis / full_w
    else:
        F, v0, v1 = quad, 0.0, 1.0
    fr = char_fractions(line)
    if q.char_edges and str(li) in q.char_edges:
        fr = [tuple(e) for e in q.char_edges[str(li)]]
        fr_full = []
        k = 0
        for ch in line:
            if ch == " ":
                fr_full.append(None)
            else:
                fr_full.append(fr[k])
                k += 1
        fr = fr_full
    cq: list[np.ndarray | None] = [None] * len(text)
    vis_chars = 0
    for i, f in enumerate(fr):
        if f is None:
            continue
        a, b = f
        ov = max(0.0, min(b, v1) - max(a, v0))
        if ov / max(b - a, 1e-9) >= 0.5:
            cq[offs + i] = sub_quad(F, max(a, v0), min(b, v1))
            vis_chars += 1
    inked_total = sum(1 for ch in text if not ch.isspace())
    return Span(quad=quad.astype(np.float32), char_quads=[None if c is None else c.astype(np.float32) for c in cq],
                track_id=track_id, coverage=vis_chars / max(inked_total, 1))


def _full_quad(quad: np.ndarray, obs: LineObs) -> np.ndarray:
    """Whole (unclipped) line quad of a line that is cut by the left / right image border."""
    w_vis = float(np.linalg.norm(quad[1] - quad[0]))
    hidden = obs.full_w - w_vis
    u = (quad[1] - quad[0]) / max(w_vis, 1e-9)
    F = quad.copy()
    if quad[:, 0].min() <= 10.0:
        F[0] -= u * hidden
        F[3] -= u * hidden
    elif quad[:, 0].max() >= W - 10.0:
        F[1] += u * hidden
        F[2] += u * hidden
    return F


def calibrate(clip: str, lab, hi: int, li: int, target: str) -> tuple[float, float] | None:
    """Median measured extent (fractions of the line width) of ``target`` inside host line ``li`` over the uncut, large frames."""
    hq = lab.queries[hi]
    k = hq.lines[li].find(target)
    vals = []
    for f in sorted(lab.frames)[::2]:
        fq = lab.frames[f][hi]
        if fq.state != "pos" or len(fq.lines) != len(hq.lines):
            continue
        ob = fq.lines[li]
        quad = np.asarray(ob.quad, np.float64)
        if ob.full_w > 0 or quad_height(quad) < 30 or ob.alpha < 0.9:
            continue
        ed = column_edges(cv2.imread(str(OUT / "frames" / clip / f"{f:06d}.png"), cv2.IMREAD_COLOR), quad, hq.lines[li], k, k + len(target))
        if ed is not None:
            vals.append(ed)
    if len(vals) < 3:
        return None
    return float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals]))


def column_edges(img: np.ndarray, quad: np.ndarray, line: str, c0: int, c1: int) -> tuple[float, float] | None:
    """Measured extent (fractions of the line width) of characters ``line[c0:c1]``: nearest ink-column run edges to the
    estimated ones (outline-style lines; glyphs are separated by the black outline).  None when not credible."""
    fr = char_fractions(line)
    a0, b0 = fr[c0][0], fr[c1 - 1][1]  # type: ignore[index]
    sc = max(1.0, 64.0 / max(quad_height(quad), 1.0))
    patch, _, (Wp, Hp, ox, oy, wq, hq), inside = rectify(img, quad, 0.3, 0.1, sc)  # margins so the outline is inside the patch
    mask, _ = ink_mask(patch, sc, quad_height(quad))
    cols = mask.sum(axis=0) > 0
    runs, s_ = [], None
    for i, b in enumerate(cols):
        if b and s_ is None:
            s_ = i
        if not b and s_ is not None:
            runs.append((s_, i))
            s_ = None
    if s_ is not None:
        runs.append((s_, len(cols)))
    if len(runs) < 3 or Wp <= 0:
        return None
    starts = (np.array([r[0] for r in runs], float) - ox) / wq
    ends = (np.array([r[1] for r in runs], float) - ox) / wq
    tol = 0.55 * (fr[c0][1] - fr[c0][0])  # type: ignore[index]
    i0, i1 = int(np.argmin(np.abs(starts - a0))), int(np.argmin(np.abs(ends - b0)))
    if abs(starts[i0] - a0) > tol or abs(ends[i1] - b0) > tol or ends[i1] <= starts[i0]:
        return None
    return float(starts[i0]), float(ends[i1])


def substring_spans(q_host: QDef, li: int, obs: LineObs, tid: int, target: str, img: np.ndarray, calib: tuple[float, float] | None = None) -> list[tuple[Span, int]]:
    """Spans of ``target`` occurring inside line ``li`` of the host subtitle (design: a query matches any substring of a line)."""
    line = q_host.lines[li]
    out: list[tuple[Span, int]] = []
    k = line.find(target)
    while k >= 0 and target != line:
        quad = np.asarray(obs.quad, np.float64)
        w_vis = float(np.linalg.norm(quad[1] - quad[0]))
        cut = obs.full_w > w_vis + 1e-6
        full = line_span(q_host, li, obs, tid)
        offs = sum(len(l) + 1 for l in q_host.lines[:li])
        cqs = [full.char_quads[offs + i] for i in range(k, k + len(target))]
        inked = [i for i, ch in enumerate(target) if not ch.isspace()]
        vis = [i for i in inked if cqs[i] is not None]
        if vis:
            fr = char_fractions(line)
            a, b = calib if calib is not None else (fr[k][0], fr[k + len(target) - 1][1])  # type: ignore[index]
            if not cut and calib is None:
                ed = column_edges(img, quad, line, k, k + len(target))
                if ed is not None:
                    a, b = ed
            vis0 = 0.0 if not cut else (full.char_quads[offs + k] is not None and 0.0 or 0.0)
            sq = sub_quad(quad if not cut else _full_quad(quad, obs), a, b)
            if cut:
                # clip to the visible part (only the visible characters count)
                pts = np.concatenate([cqs[i] for i in vis])  # type: ignore[arg-type]
                x_lo, x_hi = float(pts[:, 0].min()), float(pts[:, 0].max())
                sq = np.array([[max(sq[0, 0], x_lo), sq[0, 1]], [min(sq[1, 0], x_hi), sq[1, 1]], [min(sq[2, 0], x_hi), sq[2, 1]], [max(sq[3, 0], x_lo), sq[3, 1]]])
            sub_fr = char_fractions(target)
            cq = [None if f is None else sub_quad(sq, f[0], f[1]).astype(np.float32) for f in sub_fr]
            if cut:
                cq = [None if c is None or cqs[i] is None else c for i, c in enumerate(cq)]
            out.append((Span(quad=sq.astype(np.float32), char_quads=cq, track_id=tid + 500, coverage=len(vis) / max(len(inked), 1)), k))
        k = line.find(target, k + 1)
    return out


_CAL: dict = {}


def calib_cache(clip, lab, hi, li, target):
    key = (clip, hi, li, target)
    if key not in _CAL:
        _CAL[key] = calibrate(clip, lab, hi, li, target)
        log.info('substring calibration %s: %s', key, _CAL[key])
    return _CAL[key]


def build(clips: list[str]) -> list[EvalItem]:
    items: list[EvalItem] = []
    for ci, clip in enumerate(clips):
        lab = load_labels(clip)
        meta = {m["frame"]: m["t"] for m in json.loads((WORK / clip / "frames.json").read_text())}
        for f in sorted(lab.frames):
            queries: list[QueryTarget] = []
            tags: set[str] = set()
            img = None
            tq: list[QueryTarget] = []
            for qi, (q, fq) in enumerate(zip(lab.queries, lab.frames[f])):
                tid = (ci + 1) * 100 + qi
                if fq.state == "absent" or len(fq.lines) != len(q.lines):
                    tq.append(QueryTarget(q.text, [], [], "other_image"))
                    continue
                spans = [line_span(q, li, ob, tid) for li, ob in enumerate(fq.lines)]
                if fq.state == "pos":
                    tq.append(QueryTarget(q.text, spans, []))
                    tags.update(q.tags)
                else:
                    tq.append(QueryTarget(q.text, [], spans))
            # a query is also positive where it is a substring of another subtitle's line (design section 1)
            for qi, (q, fq) in enumerate(zip(lab.queries, lab.frames[f])):
                for hi, (hq, hfq) in enumerate(zip(lab.queries, lab.frames[f])):
                    if hi == qi or hfq.state == "absent" or len(hfq.lines) != len(hq.lines) or len(q.lines) != 1:
                        continue
                    for li, ob in enumerate(hfq.lines):
                        if q.text in hq.lines[li] and q.text != hq.lines[li]:
                            if img is None:
                                img = cv2.imread(str(OUT / "frames" / clip / f"{f:06d}.png"), cv2.IMREAD_COLOR)
                            for sp, _k in substring_spans(hq, li, ob, (ci + 1) * 100 + hi, q.text, img, calib_cache(clip, lab, hi, li, q.text)):
                                if hfq.state == "pos" and sp.coverage >= 0.6 and ob.full_w == 0:
                                    tq[qi].spans.append(sp)
                                    tq[qi].neg_kind = None
                                elif hfq.state != "pos" or sp.coverage >= 0.3:
                                    tq[qi].ignore_spans.append(sp)
            queries = tq
            items.append(EvalItem(
                image=f"frames/{clip}/{f:06d}.png", queries=queries, clip=clip, frame=f, t=float(meta[f]),
                meta={"set": "ksp_subs", "clip_name": clip, "desc": CLIPS[clip].desc, "motion": sorted(tags),
                      "src_video": "yt_J6ZHrNRN6UQ"}))
    return items


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    items = build(CLIP_ORDER)
    path = write_index(OUT, items)
    path.replace(OUT / "index.fill_only.jsonl")  # fill-only quads; `python -m tools.label_sub.outline` writes the final index.jsonl
    log.info("%d items -> index.fill_only.jsonl", len(items))


if __name__ == "__main__":
    main()
