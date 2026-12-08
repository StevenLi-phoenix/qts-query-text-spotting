"""Fill-quad index -> outline-quad index: grow every quad of the outlined subtitles by the black outline width.

``python -m tools.label_sub.outline [--src index.fill_only.jsonl] [--report /tmp/yolo-ocr-ksp/outline_report.json]``

Why: the project's box convention (``qts/synth/render.py``) is *glyph fill + stroke*, shadow / glow excluded.  The labeller
(``ink.py``) snaps to the white fill only, so the black outline (about 0.07-0.1 x line height per side) was outside the
quads.  This step keeps ``build_index`` untouched (it writes ``index.fill_only.jsonl``) and post-processes it:

1. **Outline width per track** (``OUTLINE_TRACKS``, hand-decided from the 4x crops; the other tracks are plain, no outline):
   on every frame the width is *measured* along horizontal / vertical scan lines of the frame image: a falling edge
   through 50 % of the fill level, then the dark band (< 25 % of the fill level), ended by a plateau that is not fill-like
   (so the gap between two glyphs and counters are skipped).  The 25th percentile of the band widths of a frame (slanted
   and curved edges only make bands wider) is ``w_frame``.  Only frames with an (almost) opaque fill (95th percentile of
   min-channel >= 235), >= 60 bands and a line height >= 18 px are credible.
2. **Per track ratio** ``r = median(w_frame / line height)`` over the credible frames; every frame of the track (opaque,
   fading, cut) then gets ``w = r * h`` with ``h`` the (smooth) fill-quad height, so no per-frame noise enters the labels
   and the fade frames, where the dark band cannot be measured, are handled identically.
3. **Expansion**: each quad is moved outward by ``w`` on all four sides along its own axes (the substring track of "Bill"
   inside "Bill's Mun Rocket" uses the host's ratio), every ``char_quad`` likewise (the synthetic labels grow each
   character box by the stroke radius too), then clamped to the image (the outline of a half-cut-off line is invisible beyond the frame border).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from qts.io import EvalItem, write_index
from tools.label_sub.common import H, OUT, W, quad_height

log = logging.getLogger("label_sub.outline")

# Tracks with a black outline (see the crops in the README); all other tracks (ksp_b bottom subtitles, ksp_c, "Damn it")
# are plain light text without outline and keep their quads.
OUTLINE_TRACKS = {100, 101, 102, 103, 201, 202, 400}
MIN_BANDS, MIN_H, MIN_FILL = 60, 18.0, 235.0
# The rigid / static caps lines of ksp_b ("EVE", "GILLY") had a fill quad 3-6 px too small on some sides (snap error of the
# old labels): their fill edges are re-measured from the image (see ``edge_fix``).  Audit of the other outline tracks: edges within ~1 px.
EDGE_FIX_TRACKS = {201, 202}


def _bands(v: np.ndarray, fill: float, hmax: float) -> list[float]:
    """Widths of the dark bands that follow a falling fill edge in the 1-D max-channel profile ``v`` and end on a non-fill plateau."""
    hi, lo = 0.5 * fill, 0.25 * fill
    out: list[float] = []
    n, i = len(v), 0
    while i < n - 1:
        if v[i] >= hi and v[i + 1] < hi:
            x0 = i + (v[i] - hi) / (v[i] - v[i + 1] + 1e-9)
            j = i + 1
            while j < n and v[j] >= lo:
                j += 1
            if j >= n:
                break
            if j - i > 3:  # slow ramp: not an outline edge
                i = j
                continue
            while j < n and v[j] < lo:
                j += 1
            if j >= n or j - i > hmax:
                i += 1
                continue
            x1 = j - 1 + (lo - v[j - 1]) / (v[j] - v[j - 1] + 1e-9)
            tail = v[j : min(n, j + 3)]
            if len(tail) and tail.max() < 0.88 * fill:
                out.append(x1 - x0)
            i = j
        else:
            i += 1
    return out


def measure_frame(img: np.ndarray, quad: np.ndarray) -> tuple[float, int, float] | None:
    """(w_frame in px, number of bands, fill level) around a fill quad, or None when there is no fill."""
    q = np.asarray(quad, np.float64)
    h = quad_height(q)
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    m = int(round(0.3 * h)) + 4
    X0, Y0, X1, Y1 = max(0, int(x0) - m), max(0, int(y0) - m), min(W, int(x1) + m), min(H, int(y1) + m)
    inner = img[max(int(y0), 0) : int(y1) + 1, max(int(x0), 0) : int(x1) + 1]
    if inner.size == 0:
        return None
    fill = float(np.percentile(inner.min(axis=2), 95))
    if fill < 100:
        return None
    g = img[Y0:Y1, X0:X1].max(axis=2).astype(np.float32)
    hmax = 0.25 * h
    ws: list[float] = []
    for r in range(g.shape[0]):
        ws += _bands(g[r], fill, hmax) + _bands(g[r][::-1], fill, hmax)
    for c in range(g.shape[1]):
        ws += _bands(g[:, c], fill, hmax) + _bands(g[::-1, c], fill, hmax)
    if not ws:
        return None
    return float(np.percentile(ws, 25)), len(ws), fill


def grow_quad(q: np.ndarray, w: float) -> np.ndarray:
    """Move the 4 edges of the quad (tl,tr,br,bl) outward by ``w`` px along its own axes, clamp to the image."""
    q = np.asarray(q, np.float64).reshape(4, 2)
    u = (q[1] - q[0] + q[2] - q[3]) / 2
    v = (q[3] - q[0] + q[2] - q[1]) / 2
    u /= max(np.linalg.norm(u), 1e-9)
    v /= max(np.linalg.norm(v), 1e-9)
    out = np.array([q[0] - w * (u + v), q[1] + w * (u - v), q[2] + w * (u + v), q[3] - w * (u - v)])
    out[:, 0] = np.clip(out[:, 0], 0.0, W)
    out[:, 1] = np.clip(out[:, 1], 0.0, H)
    return out


SIDES = ("L", "T", "R", "B")


def edge_pos(img: np.ndarray, quad: np.ndarray, side: str) -> float | None:
    """Sub-pixel position (pixel-grid coordinate) of the white fill's extreme edge on ``side`` (L/T/R/B) near an axis-aligned
    quad edge; white = min channel above 50 % of the fill level with low saturation (the blue scenery behind ksp_b is excluded).
    None when the edge is cut by the frame border or no white pixel is found."""
    q = np.asarray(quad, np.float64)
    (x0, y0), (x1, y1) = q.min(0), q.max(0)
    if (side == "L" and x0 <= 2.0) or (side == "R" and x1 >= W - 2.0) or (side == "T" and y0 <= 2.0) or (side == "B" and y1 >= H - 2.0):
        return None
    ya, yb, xa, xb = max(0, int(round(y0))), min(H, int(round(y1))), max(0, int(x0)), min(W, int(x1) + 1)
    fill = float(np.percentile(img[ya:yb, xa:xb].min(axis=2), 95))
    if fill < MIN_FILL:
        return None
    r = 14
    if side in "LR":
        c0, c1 = (max(0, int(x0) - r), int(x0) + r) if side == "L" else (int(x1) - r, min(W, int(x1) + r))
        P = img[ya:yb, c0:c1].astype(np.float32)
    else:
        c0, c1 = (max(0, int(y0) - r), int(y0) + r) if side == "T" else (int(y1) - r, min(H, int(y1) + r))
        P = img[c0:c1, xa:xb].astype(np.float32).transpose(1, 0, 2)  # lines along the scan direction
    mn, mx = P.min(axis=2), P.max(axis=2)
    white = (mn > 0.5 * fill) & ((mx - mn) < 40)
    if side in "RB":
        white, mn = white[:, ::-1], mn[:, ::-1]
    ts: list[float] = []
    for k in range(white.shape[0]):
        idx = np.flatnonzero(white[k])
        idx = idx[(idx + 4 <= white.shape[1])]
        idx = [j for j in idx if white[k, j : j + 4].all()]  # a stem, not a speck / star
        if len(idx) == 0:
            continue
        i = int(idx[0])
        if i == 0:
            continue  # white at the window border: scenery / another glyph, not this edge
        a, b = mn[k, i - 1], mn[k, i]
        t = i - 1 + float(np.clip((0.5 * fill - a) / max(b - a, 1e-6), 0.0, 1.0))  # crossing between pixel centres (scan index space)
        ts.append(t)
    if not ts:
        return None
    # extreme over the scan lines; for L/R (rows of a tall glyph) the minimum, for T/B (columns, specks possible) the 5th percentile
    best = float(min(ts)) if side in "LR" else float(np.percentile(ts, 5))
    if side == "L":
        return c0 + best + 0.5
    if side == "T":
        return c0 + best + 0.5
    # scan was reversed: index t counts from the far end, pixel-grid coordinate = c1 - (t + 0.5)
    return c1 - best - 0.5


def edge_fix(items: list[EvalItem]) -> dict[int, dict[str, float]]:
    """Per track in ``EDGE_FIX_TRACKS`` and side: median (quad edge - measured fill edge) over the opaque uncut frames.
    Each frame's quad edge is then moved onto the measured position (rigid shift per track and side; the edge is left
    alone where the frame border cuts it) and the char quads are stretched onto the new quad."""
    d: dict[int, dict[str, list[float]]] = {t: {k: [] for k in SIDES} for t in EDGE_FIX_TRACKS}
    for it in items:
        img = None
        for q in it.queries:
            for s in q.spans:
                if s.track_id in EDGE_FIX_TRACKS:
                    if img is None:
                        img = cv2.imread(str(OUT / it.image), cv2.IMREAD_COLOR)
                    Q = np.asarray(s.quad, np.float64)
                    cur = {"L": Q[:, 0].min(), "T": Q[:, 1].min(), "R": Q[:, 0].max(), "B": Q[:, 1].max()}
                    for k in SIDES:
                        e = edge_pos(img, Q, k)
                        if e is not None and abs(cur[k] - e) < 12:
                            d[s.track_id][k].append(float(cur[k] - e))
    fix: dict[int, dict[str, float]] = {}
    for t, sd in d.items():
        fix[t] = {k: float(np.median(v)) if len(v) >= 5 else 0.0 for k, v in sd.items()}
        log.info("edge fix track %d (quad edge - measured, px, + = quad inside the fill): %s  n=%s", t,
                 {k: round(v, 2) for k, v in fix[t].items()}, {k: len(sd[k]) for k in SIDES})
    for it in items:
        for q in it.queries:
            for s in q.spans + q.ignore_spans:
                f = fix.get(s.track_id)
                if f is None:
                    continue
                Q = np.asarray(s.quad, np.float64).copy()
                L0, R0, T0, B0 = Q[:, 0].min(), Q[:, 0].max(), Q[:, 1].min(), Q[:, 1].max()
                L1 = max(L0 - f["L"], 0.0) if L0 > 2.0 else L0
                R1 = min(R0 - f["R"], float(W)) if R0 < W - 2.0 else R0
                T1 = T0 - f["T"] if T0 > 2.0 else T0
                B1 = B0 - f["B"] if B0 < H - 2.0 else B0
                new = np.array([[L1, T1], [R1, T1], [R1, B1], [L1, B1]])
                s.char_quads = [None if c is None else _remap_box(c, (L0, T0, R0, B0), (L1, T1, R1, B1)) for c in s.char_quads]
                s.quad = new.astype(np.float32)
    return fix


def _remap_box(c: np.ndarray, old: tuple, new: tuple) -> np.ndarray:
    c = np.asarray(c, np.float64).copy()
    for ax, (o0, o1, n0, n1) in enumerate(((old[0], old[2], new[0], new[2]), (old[1], old[3], new[1], new[3]))):
        c[:, ax] = n0 + (c[:, ax] - o0) * (n1 - n0) / max(o1 - o0, 1e-6)
    return c.astype(np.float32)


def host_track(tid: int) -> int:
    return tid - 500 if tid >= 500 else tid  # substring spans carry host track id + 500


def track_ratios(items: list[EvalItem]) -> tuple[dict[int, float], dict]:
    """Per outline track: median w/h over the credible frames (host tracks only; substring spans reuse the host)."""
    obs: dict[int, list[tuple[int, float, float, int]]] = {}
    for it in items:
        img = None
        for q in it.queries:
            for s in q.spans + q.ignore_spans:
                tid = s.track_id
                if tid not in OUTLINE_TRACKS:
                    continue
                h = quad_height(np.asarray(s.quad))
                if h < MIN_H:
                    continue
                if img is None:
                    img = cv2.imread(str(OUT / it.image), cv2.IMREAD_COLOR)
                r = measure_frame(img, s.quad)
                if r is None:
                    continue
                w, n, fill = r
                if n >= MIN_BANDS and fill >= MIN_FILL:
                    obs.setdefault(tid, []).append((it.frame, h, w, n))
    ratios, rep = {}, {}
    for tid, v in sorted(obs.items()):
        rs = np.array([w / h for _, h, w, _ in v])
        ratios[tid] = float(np.median(rs))
        rep[tid] = {"credible_frames": len(v), "ratio_median": ratios[tid], "ratio_p10": float(np.percentile(rs, 10)),
                    "ratio_p90": float(np.percentile(rs, 90)), "h_range": [min(h for _, h, _, _ in v), max(h for _, h, _, _ in v)],
                    "w_px_median": float(np.median([w for _, _, w, _ in v]))}
        log.info("track %d: %d credible frames, w/h median %.4f (p10 %.4f p90 %.4f), w %.2f px", tid, len(v), ratios[tid],
                 rep[tid]["ratio_p10"], rep[tid]["ratio_p90"], rep[tid]["w_px_median"])
    missing = OUTLINE_TRACKS - set(ratios)
    if missing:
        raise RuntimeError(f"no credible outline measurement for tracks {sorted(missing)}")
    return ratios, rep


def apply(items: list[EvalItem], ratios: dict[int, float]) -> int:
    n = 0
    for it in items:
        for q in it.queries:
            for s in q.spans + q.ignore_spans:
                r = ratios.get(host_track(s.track_id))
                if r is None:
                    continue
                w = r * quad_height(np.asarray(s.quad))
                s.quad = grow_quad(s.quad, w).astype(np.float32)
                s.char_quads = [None if c is None else grow_quad(c, w).astype(np.float32) for c in s.char_quads]
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(OUT / "index.fill_only.jsonl"))
    ap.add_argument("--report", default="/tmp/yolo-ocr-ksp/outline_report.json")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    items = [EvalItem.from_dict(json.loads(l)) for l in Path(a.src).read_text(encoding="utf-8").splitlines() if l.strip()]
    fix = edge_fix(items)
    ratios, rep = track_ratios(items)
    n = apply(items, ratios)
    write_index(OUT, items)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(json.dumps({"edge_fix_px": {str(k): v for k, v in fix.items()}, "ratios": {str(k): v for k, v in ratios.items()}, "tracks": {str(k): v for k, v in rep.items()}}, indent=1))
    log.info("grew %d spans of %d items; report %s", n, len(items), a.report)


if __name__ == "__main__":
    main()
