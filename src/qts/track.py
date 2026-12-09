"""Cross-frame association (tracking-by-detection) and track post-processing for QTS / any detector.

Layers (all pure numpy, no dependency on the QTS model, so any prediction JSONL can be fed in):

1. ``QueryTracker``      online tracker for the detections of ONE query string: two-pass (high / low score,
                         ByteTrack style) Hungarian association on a cost built from the quad predicted by an
                         alpha-beta corner filter, convex-quad IoU, size / aspect consistency. Several
                         occurrences of a query in a frame are separate tracks; shot cuts end every track; a lost
                         track coasts ``max_gap`` frames. An external per-detection offset (from a future temporal
                         head, ``TrackDet.offset``) is used as an additional association cue.
2. ``postprocess``       tracks -> ``Trace`` (one quad per frame): isolated low-confidence suppression, gap
                         interpolation (only short gaps inside a track, never between tracks), local-quadratic
                         time smoothing with adaptive bandwidth (no lag on fast motion), head / tail extension, and
                         a safety margin. Every step is a field of ``PostConfig`` and can be switched off.
3. file level            ``track_file`` reads a prediction JSONL (``qts.io`` format, optional ``frame`` / ``pts`` /
                         ``cut`` per line), tracks per (clip, query), writes a prediction JSONL with ``track_id``
                         that ``python -m qts.eval score`` can score (IDF1, jitter).

CLI::

    python -m qts.track --pred dets.jsonl --out tracked.jsonl [--index data/val/synth_heldout] \
        [--no-post] [--set tracker.max_gap=8 --set post.margin_h=0.1]

Time handling: association works in frame units; interpolation / smoothing / extrapolation use ``t`` (seconds,
so variable frame rate is respected). A ``Clock`` lists every frame of the video (``observed`` = the detector
ran on it) so frames the detector skipped (``--stride``) are interpolated, not counted as misses.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import math
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from qts.io import EvalItem, detection_from_dict, detection_to_dict, read_index
from qts.types import Detection

log = logging.getLogger(__name__)

REF_H = 720.0  # frame height the absolute-pixel constants (PostConfig.margin_px) are tuned for
KIND_DET, KIND_INTERP, KIND_EXTEND, KIND_HOLE = 0, 1, 2, -1
BIG = 1e6


# --------------------------------------------------------------------------------------- geometry
def quad_area(q: np.ndarray) -> float:
    x, y = q[:, 0], q[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def quad_hw(q: np.ndarray) -> tuple[float, float]:
    """(height, width) of a quad in reading order: mean left/right edge, mean top/bottom edge."""
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    return float(h), float(w)


def _ccw(q: np.ndarray) -> np.ndarray:
    x, y = q[:, 0], q[:, 1]
    s = np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
    return q if s >= 0 else q[::-1]


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex quads (cv2 convex intersection; degenerate input gives 0)."""
    if (a[:, 0].max() < b[:, 0].min() or b[:, 0].max() < a[:, 0].min()
            or a[:, 1].max() < b[:, 1].min() or b[:, 1].max() < a[:, 1].min()):
        return 0.0
    aa, ab = quad_area(a), quad_area(b)
    if aa < 1e-6 or ab < 1e-6:
        return 0.0
    try:
        inter, _ = cv2.intersectConvexConvex(_ccw(a).astype(np.float32), _ccw(b).astype(np.float32))
    except cv2.error:
        return 0.0
    inter = float(inter)
    return inter / max(aa + ab - inter, 1e-9)


def quad_to_params(q: np.ndarray) -> np.ndarray:
    """Quad -> (cx, cy, theta, log h, shape[8]); shape is the quad in a frame rotated by -theta, scaled by 1/h."""
    q = np.asarray(q, dtype=np.float64)
    c = q.mean(axis=0)
    u = 0.5 * ((q[1] - q[0]) + (q[2] - q[3]))
    v = 0.5 * ((q[3] - q[0]) + (q[2] - q[1]))
    h = max(float(np.linalg.norm(v)), 1e-3)
    th = math.atan2(u[1], u[0])
    ca, sa = math.cos(th), math.sin(th)
    rel = (q - c) @ np.array([[ca, -sa], [sa, ca]]) / h  # rotate by -theta
    return np.concatenate([c, [th, math.log(h)], rel.reshape(-1)])


def params_to_quad(p: np.ndarray) -> np.ndarray:
    c, th, h = p[0:2], p[2], math.exp(p[3])
    ca, sa = math.cos(th), math.sin(th)
    rel = p[4:12].reshape(4, 2) * h
    return (rel @ np.array([[ca, sa], [-sa, ca]]) + c).astype(np.float32)


def expand_quad(q: np.ndarray, mx: float, my: float) -> np.ndarray:
    """Push the quad outward: ``mx`` px at both ends along the reading direction, ``my`` px above and below."""
    q = np.asarray(q, dtype=np.float64)
    u = 0.5 * ((q[1] - q[0]) + (q[2] - q[3]))
    v = 0.5 * ((q[3] - q[0]) + (q[2] - q[1]))
    un = u / max(np.linalg.norm(u), 1e-6)
    vn = v / max(np.linalg.norm(v), 1e-6)
    out = q.copy()
    sx = np.array([-1, 1, 1, -1.0])
    sy = np.array([-1, -1, 1, 1.0])
    out += sx[:, None] * un[None] * mx + sy[:, None] * vn[None] * my
    return out.astype(np.float32)


# --------------------------------------------------------------------------------------- tracker
@dataclass
class TrackerConfig:
    """Association parameters (frame units).

    Defaults were tuned on the synthetic trajectories of ``tests/video/bench_track.py`` (see the report).
    """

    high_score: float = 0.4  # detections >= this start tracks and are matched first (final weights: real hard instances sit at 0.4-0.5, scenery false hits start at 0.3)
    low_score: float = 0.15  # detections in [low, high) may only extend existing tracks (2nd pass)
    gate_dist: float = 1.5  # max mean corner distance (predicted track quad vs det) / sqrt(w*h)
    gate_dist_low: float = 0.5  # same gate for the low-score pass
    size_gate: float = 2.5  # max ratio of heights (and of aspect ratios, squared)
    max_gap: int = 10  # observed frames a lost track survives before it ends
    coast_cap: int = 6  # velocity is extrapolated for at most this many frames of a gap
    gate_growth: float = 0.35  # the gate widens by this fraction per frame the track has been unmatched (acceleration)
    alpha: float = 0.8  # corner position gain of the alpha-beta filter
    beta: float = 0.5  # corner velocity gain
    w_iou: float = 1.0
    w_size: float = 0.5
    cut_thr: float = 1.0  # a frame whose ``cut`` score >= this ends every track (video.py writes the score)
    cut_keep_iou: float = 0.0  # >0: after a cut a track whose last quad has IoU >= this with a detection continues (static HUD)
    # Several queries in one run: two detections of DIFFERENT queries on the same text (quad IoU >= xq_iou) are one
    # occurrence read two ways (a near-miss subtitle scores 0.5-0.9 on the neighbour's text, the real string ~0.97):
    # the lower score is dropped when the higher one wins by at least xq_margin (0.05 keeps both when they are within noise
    # of each other, e.g. two queries that really are on the same line). xq_iou <= 0 switches it off.
    xq_iou: float = 0.5
    xq_margin: float = 0.05


@dataclass
class TrackDet:
    quad: np.ndarray
    score: float
    # Optional displacement of this quad w.r.t. the previous frame, (4, 2) or (2,): "where was this thing one frame
    # ago" = quad - offset. Filled by a temporal head later; None for a single-frame detector.
    offset: np.ndarray | None = None


@dataclass
class Obs:
    frame: int  # clock index
    t: float
    quad: np.ndarray
    score: float


@dataclass
class Track:
    id: int
    query: str
    obs: list[Obs] = field(default_factory=list)
    # online state
    x: np.ndarray | None = None
    v: np.ndarray | None = None
    last_frame: int = -1
    misses: int = 0
    end_reason: str = ""

    @property
    def last_quad(self) -> np.ndarray:
        return self.obs[-1].quad


class QueryTracker:
    """Online tracker for one query string. ``update`` once per observed frame in increasing frame order."""

    def __init__(self, cfg: TrackerConfig, query: str = "", id_start: int = 0, ids: Callable[[], int] | None = None) -> None:
        self.cfg = cfg
        self.query = query
        self._next = id_start
        self._ids = ids
        self.active: list[Track] = []
        self.done: list[Track] = []

    def _new_id(self) -> int:
        if self._ids is not None:
            return self._ids()
        self._next += 1
        return self._next - 1

    def _predict(self, tr: Track, frame: int) -> np.ndarray:
        dt = min(frame - tr.last_frame, self.cfg.coast_cap) if self.cfg.coast_cap > 0 else frame - tr.last_frame
        return tr.x + tr.v * dt

    def _cost(self, pred: np.ndarray, tr: Track, d: TrackDet, frame: int, gate: float) -> float:
        cfg = self.cfg
        hq, wq = quad_hw(pred)
        hd, wd = quad_hw(d.quad)
        if hq < 1e-3 or hd < 1e-3:
            return BIG
        lh = abs(math.log(hq / hd))
        la = abs(math.log((wq / hq + 1e-6) / (wd / hd + 1e-6)))
        if lh > math.log(cfg.size_gate) or la > 2 * math.log(cfg.size_gate):
            return BIG

        def one(p: np.ndarray) -> float:
            s = math.sqrt(max(quad_hw(p)[0] * quad_hw(p)[1], 1.0))
            dist = float(np.linalg.norm(p - d.quad, axis=1).mean()) / s
            if dist > gate:
                return BIG
            return dist + cfg.w_iou * (1.0 - quad_iou(p, d.quad))

        c = one(pred)
        if d.offset is not None and frame - tr.last_frame == 1:  # the head says where the thing was one frame ago
            prev = d.quad - np.asarray(d.offset, dtype=np.float32).reshape(-1, 2)
            c = min(c, self._cost_prev(prev, tr, d, gate))
        if c >= BIG:
            return BIG
        return c + cfg.w_size * (lh + la)

    def _cost_prev(self, prev_of_det: np.ndarray, tr: Track, d: TrackDet, gate: float) -> float:
        """Cost of "det was at ``prev_of_det`` one frame ago" against the track's last observed quad."""
        s = math.sqrt(max(quad_hw(tr.x)[0] * quad_hw(tr.x)[1], 1.0))
        dist = float(np.linalg.norm(prev_of_det - tr.x, axis=1).mean()) / s
        if dist > gate:
            return BIG
        return dist + self.cfg.w_iou * (1.0 - quad_iou(prev_of_det, tr.x))

    def _assign(self, tracks: list[Track], dets: list[tuple[int, TrackDet]], frame: int, gate: float) -> list[tuple[int, int]]:
        if not tracks or not dets:
            return []
        cost = np.full((len(tracks), len(dets)), BIG)
        for i, tr in enumerate(tracks):
            pred = self._predict(tr, frame)
            g = gate * (1.0 + self.cfg.gate_growth * (min(frame - tr.last_frame, 10) - 1))
            for j, (_, d) in enumerate(dets):
                cost[i, j] = self._cost(pred, tr, d, frame, g)
        r, c = linear_sum_assignment(cost)
        return [(int(i), int(j)) for i, j in zip(r, c) if cost[i, j] < BIG]

    def _update_state(self, tr: Track, frame: int, z: np.ndarray) -> None:
        cfg = self.cfg
        if tr.x is None:
            tr.x, tr.v = z.astype(np.float64).copy(), np.zeros_like(z, dtype=np.float64)
        else:
            dt = max(frame - tr.last_frame, 1)
            pred = tr.x + tr.v * min(dt, cfg.coast_cap)
            if len(tr.obs) == 1:  # second observation: take the raw velocity
                tr.v = (z - tr.x) / dt
                tr.x = z.astype(np.float64).copy()
            else:
                r = z - pred
                tr.x = pred + cfg.alpha * r
                tr.v = tr.v + cfg.beta * r / min(dt, cfg.coast_cap)
        tr.last_frame = frame

    def update(self, frame: int, t: float, dets: Sequence[TrackDet], cut: bool = False) -> list[int]:
        """Associate this frame's detections; returns the track id per input detection (-1 = low-score, not started)."""
        cfg = self.cfg
        ids = [-1] * len(dets)
        if cut and self.active:
            keep: list[Track] = []
            if cfg.cut_keep_iou > 0:  # static overlays survive the cut
                for tr in self.active:
                    if any(quad_iou(tr.last_quad, d.quad) >= cfg.cut_keep_iou for d in dets):
                        keep.append(tr)
                        continue
                    tr.end_reason = "cut"
                    self.done.append(tr)
            else:
                for tr in self.active:
                    tr.end_reason = "cut"
                    self.done.append(tr)
            self.active = keep
        high = [(j, d) for j, d in enumerate(dets) if d.score >= cfg.high_score]
        low = [(j, d) for j, d in enumerate(dets) if cfg.low_score <= d.score < cfg.high_score]
        unmatched_tracks = list(range(len(self.active)))
        used_det: set[int] = set()

        def apply(pairs: list[tuple[int, int]], tracks_idx: list[int], pool: list[tuple[int, TrackDet]]) -> None:
            for ti, dj in pairs:
                tr = self.active[tracks_idx[ti]]
                j, d = pool[dj]
                tr.obs.append(Obs(frame, t, np.asarray(d.quad, dtype=np.float32), float(d.score)))
                self._update_state(tr, frame, np.asarray(d.quad, dtype=np.float64))
                tr.misses = 0
                ids[j] = tr.id
                used_det.add(j)

        tr_pool = [self.active[i] for i in unmatched_tracks]
        pairs = self._assign(tr_pool, high, frame, cfg.gate_dist)
        apply(pairs, unmatched_tracks, high)
        matched_t = {unmatched_tracks[i] for i, _ in pairs}
        rest_t = [i for i in unmatched_tracks if i not in matched_t]
        rest_low = low  # low-score detections only continue tracks
        pairs2 = self._assign([self.active[i] for i in rest_t], rest_low, frame, cfg.gate_dist_low)
        apply(pairs2, rest_t, rest_low)
        matched_t |= {rest_t[i] for i, _ in pairs2}
        for i in range(len(self.active)):  # lost tracks
            if i not in matched_t:
                self.active[i].misses += 1
        for j, d in high:  # births
            if j not in used_det:
                tr = Track(id=self._new_id(), query=self.query)
                tr.obs.append(Obs(frame, t, np.asarray(d.quad, dtype=np.float32), float(d.score)))
                self._update_state(tr, frame, np.asarray(d.quad, dtype=np.float64))
                ids[j] = tr.id
                self.active.append(tr)
        alive: list[Track] = []
        for tr in self.active:
            if tr.misses > cfg.max_gap:
                tr.end_reason = "lost"
                self.done.append(tr)
            else:
                alive.append(tr)
        self.active = alive
        return ids

    def finish(self) -> list[Track]:
        for tr in self.active:
            tr.end_reason = tr.end_reason or "eof"
            self.done.append(tr)
        self.active = []
        return sorted(self.done, key=lambda t: t.id)


# --------------------------------------------------------------------------------------- clock / traces
@dataclass
class Clock:
    """The frames of a video (or the frames present in a prediction file)."""

    t: np.ndarray  # (F,) seconds (or frame numbers when the source has no times), increasing
    observed: np.ndarray  # (F,) bool: the detector ran on this frame
    cut: np.ndarray  # (F,) bool: first frame of a new shot

    @property
    def n(self) -> int:
        return len(self.t)

    @staticmethod
    def uniform(n: int, fps: float = 30.0) -> "Clock":
        return Clock(np.arange(n) / fps, np.ones(n, bool), np.zeros(n, bool))

    def dt(self) -> float:
        return float(np.median(np.diff(self.t))) if self.n > 1 else 1.0


@dataclass
class Trace:
    """Per-frame quads of one track after post-processing; frames ``[start, start + len)`` of the clock."""

    id: int
    query: str
    start: int
    quads: np.ndarray  # (N, 4, 2) float32
    score: np.ndarray  # (N,)
    kind: np.ndarray  # (N,) int8: 0 detected, 1 interpolated, 2 extended, -1 hole (no quad)
    mquads: np.ndarray | None = None  # (N, 4, 2) quads with the safety margin (masking); ``quads`` stay margin-free

    @property
    def end(self) -> int:
        return self.start + len(self.kind)

    def at(self, frame: int) -> tuple[np.ndarray, float, int] | None:
        i = frame - self.start
        if i < 0 or i >= len(self.kind) or self.kind[i] == KIND_HOLE:
            return None
        return self.quads[i], float(self.score[i]), int(self.kind[i])


def arbitrate_queries(per_q: dict[str, list[TrackDet]], iou: float, margin: float) -> dict[str, list[TrackDet]]:
    """Cross-query arbitration (see ``TrackerConfig.xq_*``): drop a detection when a detection of another query with a score higher by
    >= ``margin`` sits on the same text (quad IoU >= ``iou``)."""
    if iou <= 0 or len(per_q) < 2:
        return per_q
    flat = [(q, i, d) for q, ds in per_q.items() for i, d in enumerate(ds)]
    dead: set[tuple[str, int]] = set()
    for qa, ia, da in flat:
        for qb, _ib, db in flat:
            if qa == qb or db.score - da.score < margin:
                continue
            if quad_iou(da.quad, db.quad) >= iou:
                dead.add((qa, ia))
                break
    if not dead:
        return per_q
    return {q: [d for i, d in enumerate(ds) if (q, i) not in dead] for q, ds in per_q.items()}


def run_tracker(
    frames: Sequence[tuple[int, float, bool, dict[str, list[TrackDet]]]], cfg: TrackerConfig
) -> dict[str, list[Track]]:
    """``frames``: (clock index, t, cut, {query: dets}) in order. Returns the tracks per query (ids unique over queries)."""
    counter = iter(range(10**9))
    trackers: dict[str, QueryTracker] = {}
    for idx, t, cut, per_q in frames:
        per_q = arbitrate_queries(per_q, cfg.xq_iou, cfg.xq_margin)
        for q in set(per_q) | set(trackers):  # trackers of queries absent from this frame still age
            trk = trackers.get(q)
            if trk is None:
                trk = trackers[q] = QueryTracker(cfg, q, ids=lambda: next(counter))
            trk.update(idx, t, per_q.get(q, []), cut=cut)
    return {q: trk.finish() for q, trk in trackers.items()}


# --------------------------------------------------------------------------------------- post-processing
@dataclass
class PostConfig:
    """Track post-processing. Each step can be disabled with its flag; values are in frames / text heights.

    Defaults were chosen with ``tests/video/bench_track.py`` (numbers in the report of the task).
    """

    suppress: bool = True  # drop low-confidence isolated detections / tracks
    iso_score: float = 0.6  # a detection below this ...
    iso_window: int = 2  # ... with no other detection of its track within this many observed frames is dropped
    min_track_len: int = 2  # tracks shorter than this are dropped unless some detection >= keep_score
    keep_score: float = 0.8

    fill: bool = True  # interpolate gaps inside a track
    max_fill_gap: int = 10  # gaps with more missed observed frames than this are left as holes
    fill_min_edge_score: float = 0.25  # fade-outs (low score at the edge of the gap) are not bridged
    interp: str = "param"  # "linear" (corner-wise) | "param" (centre Hermite + angle/scale/shape, correct for rotation)

    smooth: bool = True
    smooth_h_max: float = 7.0  # local-quadratic bandwidth (frames) on quiet segments
    smooth_h_min: float = 2.0  # bandwidth where the heavy smoother cannot follow (fast changes)
    smooth_noise_h: float = 0.08  # residual (corner distance / text height) the heavy smoother may leave before switching
    interp_weight: float = 0.5  # weight of interpolated samples in the smoothing fit

    head_extend: int = 2  # frames the track is extended before its first detection
    tail_extend: int = 2  # ... and after its last (3+ adds < 0.2 pt coverage for 20% more stray frames)
    extend_decay: float = 0.8  # per-frame decay of the extrapolated velocity

    margin_h: float = 0.05  # safety margin above/below, fraction of text height (large subtitles: box error grows with the text)
    margin_w: float = 0.05  # at both ends along reading direction, fraction of text height
    margin_px: float = 1.5  # absolute extra margin in px (small text: box error is ~1-2 px whatever the size), for a 720-row frame: scaled by frame height / REF_H
    margin_motion: float = 0.5  # extra margin = this * per-frame displacement (motion blur, timing error), per side ...
    margin_motion_cap: float = 0.3  # ... but at most this fraction of the text height


def scale_post_config(cfg: PostConfig, frame_h: float) -> PostConfig:
    """``margin_px`` is tuned for 720-row frames: keep it the same fraction of the frame at any height."""
    if not cfg.margin_px or frame_h <= 0:
        return cfg
    return dataclasses.replace(cfg, margin_px=cfg.margin_px * frame_h / REF_H)


def _local_poly(t: np.ndarray, y: np.ndarray, wt: np.ndarray, hw: np.ndarray) -> np.ndarray:
    """Weighted local quadratic regression evaluated at every sample; ``hw``: half-width in time per sample."""
    n = len(t)
    out = y.copy()
    for i in range(n):
        lo = np.searchsorted(t, t[i] - hw[i], side="left")
        hi = np.searchsorted(t, t[i] + hw[i], side="right")
        if hi - lo < 3:
            continue
        u = (t[lo:hi] - t[i]) / hw[i]
        k = np.clip(1 - np.abs(u) ** 3, 0, None) ** 3 * wt[lo:hi]
        if (k > 1e-6).sum() < 3:
            continue
        a = np.stack([np.ones_like(u), u, u * u], axis=1)
        aw = a * k[:, None]
        m = a.T @ aw + 1e-9 * np.eye(3)
        beta = np.linalg.solve(m, aw.T @ y[lo:hi])
        out[i] = beta[0]
    return out


def smooth_quads(t: np.ndarray, quads: np.ndarray, w: np.ndarray, cfg: PostConfig, dt: float) -> np.ndarray:
    """Time smoothing of one continuous run of quads: weighted local quadratic fit (symmetric window, no lag on
    constant-acceleration motion) with a heavy bandwidth that falls back to a light one where the heavy fit leaves
    a residual larger than the expected noise (abrupt motion changes)."""
    n = len(t)
    if n < 4:
        return quads
    y = quads.reshape(n, 8).astype(np.float64)
    hts = np.array([quad_hw(q)[0] for q in quads])
    hmax = np.full(n, cfg.smooth_h_max * dt)
    heavy = _local_poly(t, y, w, hmax)
    res = np.linalg.norm((heavy - y).reshape(n, 4, 2), axis=2).mean(axis=1) / np.maximum(hts, 1.0)
    k = np.ones(5) / 5.0
    res_s = np.convolve(np.pad(res, 2, mode="edge"), k, mode="valid")
    thr = cfg.smooth_noise_h
    blend = np.clip((res_s - thr) / thr, 0.0, 1.0)
    if blend.max() <= 0:
        return heavy.reshape(n, 4, 2).astype(np.float32)
    light = _local_poly(t, y, w, np.full(n, cfg.smooth_h_min * dt))
    out = (1 - blend)[:, None] * heavy + blend[:, None] * light
    return out.reshape(n, 4, 2).astype(np.float32)


def _interp_segment(a: Obs, b: Obs, ts: np.ndarray, mode: str, prev: Obs | None, nxt: Obs | None) -> np.ndarray:
    """Quads at times ``ts`` strictly between observations a and b."""
    s = ((ts - a.t) / max(b.t - a.t, 1e-9))[:, None]
    if mode == "linear":
        qa, qb = a.quad.astype(np.float64), b.quad.astype(np.float64)
        return ((1 - s)[:, :, None] * qa + s[:, :, None] * qb).astype(np.float32)
    pa, pb = quad_to_params(a.quad), quad_to_params(b.quad)
    dth = (pb[2] - pa[2] + math.pi) % (2 * math.pi) - math.pi
    pb = pb.copy()
    pb[2] = pa[2] + dth
    out = np.empty((len(ts), 4, 2), np.float32)
    # centre: cubic Hermite with Catmull-Rom tangents from the neighbouring observations (accelerating motion)
    dtab = max(b.t - a.t, 1e-9)
    ca, cb = a.quad.mean(axis=0).astype(np.float64), b.quad.mean(axis=0).astype(np.float64)
    ma = (cb - ca) / dtab
    mb = ma
    if prev is not None and a.t > prev.t:
        ma = ((cb - prev.quad.mean(axis=0)) / (b.t - prev.t)).astype(np.float64)
    if nxt is not None and nxt.t > b.t:
        mb = ((nxt.quad.mean(axis=0) - ca) / (nxt.t - a.t)).astype(np.float64)
    # keep the tangents from overshooting: limit their length to 2x the chord speed
    chord = np.linalg.norm(cb - ca) / dtab
    for m in (ma, mb):
        nm = np.linalg.norm(m)
        if nm > 2 * chord and nm > 0:
            m *= 2 * chord / nm
    for i, si in enumerate(s[:, 0]):
        p = (1 - si) * pa + si * pb
        h00, h10, h01, h11 = 2 * si**3 - 3 * si**2 + 1, si**3 - 2 * si**2 + si, -2 * si**3 + 3 * si**2, si**3 - si**2
        p[0:2] = h00 * ca + h10 * dtab * ma + h01 * cb + h11 * dtab * mb
        out[i] = params_to_quad(p)
    return out


def _suppress(tr: Track, obs: list[Obs], cfg: PostConfig) -> list[Obs]:
    if not cfg.suppress or not obs:
        return obs
    keep: list[Obs] = []
    for i, o in enumerate(obs):
        if o.score >= cfg.iso_score:
            keep.append(o)
            continue
        near = any(
            abs(obs[j].frame - o.frame) <= cfg.iso_window for j in range(max(0, i - 2), min(len(obs), i + 3)) if j != i
        )
        if near:
            keep.append(o)
    if len(keep) < cfg.min_track_len and max((o.score for o in keep), default=0.0) < cfg.keep_score:
        return []
    return keep


def postprocess_track(tr: Track, clock: Clock, cfg: PostConfig) -> list[Trace]:
    """One tracker track -> traces (normally one; several if a gap is left open)."""
    obs = _suppress(tr, list(tr.obs), cfg)
    if not obs:
        return []
    f0, f1 = obs[0].frame, obs[-1].frame
    n = f1 - f0 + 1
    quads = np.zeros((n, 4, 2), np.float32)
    score = np.zeros(n, np.float32)
    kind = np.full(n, KIND_HOLE, np.int8)
    for o in obs:
        quads[o.frame - f0], score[o.frame - f0], kind[o.frame - f0] = o.quad, o.score, KIND_DET
    obs_cum = np.concatenate([[0], np.cumsum(clock.observed.astype(np.int64))])
    for k in range(len(obs) - 1):
        a, b = obs[k], obs[k + 1]
        if b.frame - a.frame <= 1:
            continue
        missed = int(obs_cum[b.frame] - obs_cum[a.frame + 1])  # observed frames strictly between
        cut_between = bool(clock.cut[a.frame + 1 : b.frame + 1].any())
        ok = (
            cfg.fill
            and missed <= cfg.max_fill_gap
            and not cut_between
            and min(a.score, b.score) >= cfg.fill_min_edge_score
        )
        if not ok:
            continue
        idxs = np.arange(a.frame + 1, b.frame)
        q = _interp_segment(a, b, clock.t[idxs], cfg.interp, obs[k - 1] if k > 0 else None, obs[k + 2] if k + 2 < len(obs) else None)
        quads[idxs - f0] = q
        sc = min(a.score, b.score)
        score[idxs - f0] = sc
        kind[idxs - f0] = KIND_INTERP
    dt = clock.dt()
    traces: list[Trace] = []
    valid = kind != KIND_HOLE
    # contiguous runs
    runs: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and valid[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    for ri, (i, j) in enumerate(runs):
        seg_q, seg_s, seg_k = quads[i : j + 1].copy(), score[i : j + 1].copy(), kind[i : j + 1].copy()
        t = clock.t[f0 + i : f0 + j + 1]
        if cfg.smooth and len(seg_q) >= 4:
            w = np.where(seg_k == KIND_DET, 1.0, cfg.interp_weight)
            seg_q = smooth_quads(t, seg_q, w, cfg, dt)
        # extension
        prev_end = f0 + runs[ri - 1][1] if ri > 0 else -1
        next_start = f0 + runs[ri + 1][0] if ri + 1 < len(runs) else clock.n
        head = tail = 0
        first, last = f0 + i, f0 + j
        lo_lim = max(prev_end + 1, 0)
        if cfg.head_extend > 0:
            head = 0
            for k in range(1, cfg.head_extend + 1):
                fk = first - k
                if fk < lo_lim or clock.cut[fk + 1]:  # the cut flag of the frame after marks the boundary
                    break
                head += 1
        if cfg.tail_extend > 0:
            for k in range(1, cfg.tail_extend + 1):
                fk = last + k
                if fk >= min(next_start, clock.n) or clock.cut[fk]:
                    break
                tail += 1
        seg_q, seg_s, seg_k = _extend(seg_q, seg_s, seg_k, t, clock, first, head, tail, cfg)
        traces.append(Trace(tr.id, tr.query, first - head, seg_q, seg_s, seg_k))
    if cfg.margin_h or cfg.margin_w or cfg.margin_px or cfg.margin_motion:
        traces = [_apply_margin(tc, clock, cfg) for tc in traces]
    return traces


def _extend(
    q: np.ndarray, s: np.ndarray, k: np.ndarray, t: np.ndarray, clock: Clock, first: int, head: int, tail: int, cfg: PostConfig
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if head == 0 and tail == 0:
        return q, s, k
    m = min(len(q), 4)
    last = first + len(q) - 1

    def vel(qs: np.ndarray, ts: np.ndarray) -> np.ndarray:
        if len(qs) < 2:
            return np.zeros((4, 2))
        a = np.polyfit(ts - ts.mean(), qs.reshape(len(qs), 8), 1)[0]
        return a.reshape(4, 2)

    pre: list[np.ndarray] = []
    post: list[np.ndarray] = []
    if head:
        v = vel(q[:m], t[:m])
        cur, tcur = q[0].astype(np.float64), t[0]
        for kk in range(1, head + 1):
            fk = first - kk
            dtt = tcur - clock.t[fk]
            v = v * cfg.extend_decay
            cur = cur - v * dtt
            tcur = clock.t[fk]
            pre.append(cur.astype(np.float32))
    if tail:
        v = vel(q[-m:], t[-m:])
        cur, tcur = q[-1].astype(np.float64), t[-1]
        for kk in range(1, tail + 1):
            fk = last + kk
            dtt = clock.t[fk] - tcur
            v = v * cfg.extend_decay
            cur = cur + v * dtt
            tcur = clock.t[fk]
            post.append(cur.astype(np.float32))
    qs = np.concatenate([np.array(pre[::-1]).reshape(-1, 4, 2), q, np.array(post).reshape(-1, 4, 2)])
    ss = np.concatenate([np.full(len(pre), s[0]), s, np.full(len(post), s[-1])]).astype(np.float32)
    ks = np.concatenate([np.full(len(pre), KIND_EXTEND), k, np.full(len(post), KIND_EXTEND)]).astype(np.int8)
    return qs, ss, ks


def _apply_margin(tc: Trace, clock: Clock, cfg: PostConfig) -> Trace:
    n = len(tc.kind)
    out = tc.quads.copy()
    centres = tc.quads.mean(axis=1)
    for i in range(n):
        h, _ = quad_hw(tc.quads[i])
        sp = 0.0
        if cfg.margin_motion > 0 and n > 1:
            j0, j1 = max(i - 1, 0), min(i + 1, n - 1)
            dtf = max(j1 - j0, 1)
            sp = float(np.linalg.norm(centres[j1] - centres[j0]) / dtf)
        extra = cfg.margin_px + min(cfg.margin_motion * sp, cfg.margin_motion_cap * h)
        out[i] = expand_quad(tc.quads[i], cfg.margin_w * h + extra, cfg.margin_h * h + extra)
    return dataclasses.replace(tc, mquads=out)


def postprocess(
    tracks: dict[str, list[Track]] | list[Track], clock: Clock, cfg: PostConfig | None = None
) -> list[Trace]:
    cfg = cfg or PostConfig()
    flat = [t for v in tracks.values() for t in v] if isinstance(tracks, dict) else list(tracks)
    out: list[Trace] = []
    for tr in flat:
        out.extend(postprocess_track(tr, clock, cfg))
    log.info("postprocess: %d tracks -> %d traces, %d quads", len(flat), len(out), sum(len(t.kind) for t in out))
    return out


def traces_to_frames(
    traces: Sequence[Trace], n_frames: int, margin: bool = True
) -> list[list[tuple[Trace, np.ndarray, float, int]]]:
    """Per-frame lists of (trace, quad, score, kind) for rendering / writing; ``margin``: use the safety-margin quads."""
    per: list[list[tuple[Trace, np.ndarray, float, int]]] = [[] for _ in range(n_frames)]
    for tc in traces:
        for i in range(len(tc.kind)):
            f = tc.start + i
            if 0 <= f < n_frames and tc.kind[i] != KIND_HOLE:
                per[f].append((tc, tc.mquads[i] if margin and tc.mquads is not None else tc.quads[i], float(tc.score[i]), int(tc.kind[i])))
    return per


# --------------------------------------------------------------------------------------- file level
@dataclass
class FrameRec:
    """One frame of a sequence as read from a prediction JSONL."""

    image: str
    t: float
    cut: float = 0.0
    order: int = 0
    size: tuple[int, int] | None = None  # (width, height) of the frame the quads are in (``size`` key of qts.video), if known
    t_src: str = "pts"  # where ``t`` came from: pts | index.t (seconds) | frame | index.frame | filename (frame numbers)
    dets: dict[str, list[Detection]] = field(default_factory=dict)  # query -> detections


@dataclass
class Sequence_:
    name: str
    frames: list[FrameRec]

    @property
    def t_in_frames(self) -> bool:
        """True when the times are frame numbers (no pts in the file), not seconds."""
        return any(r.t_src in ("frame", "index.frame", "filename") for r in self.frames)


_DIGITS = re.compile(r"(\d+)(?!.*\d)")


def read_sequences(pred_path: Path, index_root: Path | None = None) -> list[Sequence_]:
    """Group a prediction JSONL into sequences (clips) of time-ordered frames.

    Frame order / time of a line: its own ``pts`` (seconds) or ``frame``; else the eval-set index entry of its
    image (``t`` >= 0, else ``frame``); else the trailing number of the image file name. Sequences are the ``clip``
    of the index (or one single sequence)."""
    idx: dict[str, EvalItem] = {}
    if index_root is not None:
        root = index_root if index_root.is_dir() else index_root.parent
        idx = {it.image: it for it in read_index(root)}
    by_img: dict[str, FrameRec] = {}
    clip_of: dict[str, str] = {}
    src: dict[str, str] = {}  # time sources used (for the log)
    with pred_path.open(encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            d = json.loads(ln)
            img = d["image"]
            if img not in by_img:
                it = idx.get(img)
                if "pts" in d:
                    t, how = float(d["pts"]), "pts"
                elif it is not None and it.t >= 0:
                    t, how = float(it.t), "index.t"
                elif "frame" in d:
                    t, how = float(d["frame"]), "frame"
                elif it is not None and it.frame >= 0:
                    t, how = float(it.frame), "index.frame"
                else:
                    m = _DIGITS.search(Path(img).stem)
                    t, how = (float(m.group(1)) if m else float(len(by_img))), "filename"
                sz = d.get("size")
                by_img[img] = FrameRec(image=img, t=t, cut=float(d.get("cut", 0.0)), order=len(by_img), t_src=how, size=(int(sz[0]), int(sz[1])) if sz else None)
                clip_of[img] = it.clip if it is not None and it.clip else d.get("clip", "")
                src[how] = how
            by_img[img].dets[d["query"]] = [detection_from_dict(x) for x in d.get("dets", [])]
    groups: dict[str, list[FrameRec]] = defaultdict(list)
    for img, rec in by_img.items():
        groups[clip_of[img]].append(rec)
    seqs = []
    for name, recs in groups.items():
        recs.sort(key=lambda r: (r.t, r.order))
        seqs.append(Sequence_(name or pred_path.stem, recs))
    log.info("read %s: %d lines -> %d frames in %d sequences (time source: %s)", pred_path, len(by_img), len(by_img), len(seqs), ",".join(sorted(src)))
    return seqs


def sequence_clock(seq: Sequence_, cut_thr: float = 1.0) -> Clock:
    t = np.array([r.t for r in seq.frames], dtype=np.float64)
    return Clock(t, np.ones(len(t), bool), np.array([r.cut >= cut_thr for r in seq.frames]))


def track_sequence(
    seq: Sequence_, tcfg: TrackerConfig, pcfg: PostConfig | None, clock: Clock | None = None
) -> tuple[list[Trace], dict[str, list[Track]], Clock]:
    clock = clock or sequence_clock(seq, tcfg.cut_thr)
    if pcfg is not None:
        hs = [r.size[1] for r in seq.frames if r.size]
        if hs:
            pcfg = scale_post_config(pcfg, float(np.median(hs)))
            log.info("sequence %s: frame height %d -> margin_px %.2f px", seq.name, int(np.median(hs)), pcfg.margin_px)
    frames = []
    for i, r in enumerate(seq.frames):
        per_q = {q: [TrackDet(np.asarray(d.quad, np.float32), d.score) for d in ds] for q, ds in r.dets.items()}
        frames.append((i, float(clock.t[i]), bool(clock.cut[i]), per_q))
    tracks = run_tracker(frames, tcfg)
    if pcfg is None:
        pcfg_raw = PostConfig(suppress=False, fill=False, smooth=False, head_extend=0, tail_extend=0, margin_h=0, margin_w=0, margin_px=0, margin_motion=0)
        traces = postprocess(tracks, clock, pcfg_raw)
    else:
        traces = postprocess(tracks, clock, pcfg)
    return traces, tracks, clock


def write_tracked(seqs_traces: list[tuple[Sequence_, list[Trace]]], out_path: Path, margin: bool = False) -> int:
    """Write a prediction JSONL with ``track_id`` (one line per (image, query))."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out_path.open("w", encoding="utf-8") as f:
        for seq, traces in seqs_traces:
            per = traces_to_frames(traces, len(seq.frames), margin)
            for i, r in enumerate(seq.frames):
                for q in r.dets:
                    dets = [
                        Detection(quad=qd, score=sc, track_id=tc.id)
                        for tc, qd, sc, _k in per[i]
                        if tc.query == q
                    ]
                    f.write(json.dumps({"image": r.image, "query": q, "dets": [detection_to_dict(d) for d in dets]}, ensure_ascii=False) + "\n")
                    n += 1
    return n


def _set_dotted(objs: dict[str, Any], spec: str) -> None:
    key, _, val = spec.partition("=")
    grp, _, name = key.partition(".")
    obj = objs[grp]
    cur = getattr(obj, name)
    if isinstance(cur, bool):
        v: Any = val.lower() in ("1", "true", "yes", "on")
    elif isinstance(cur, int):
        v = int(val)
    elif isinstance(cur, float):
        v = float(val)
    else:
        v = val
    setattr(obj, name, v)


def configs_from_args(sets: Sequence[str]) -> tuple[TrackerConfig, PostConfig]:
    tcfg, pcfg = TrackerConfig(), PostConfig()
    for s in sets:
        _set_dotted({"tracker": tcfg, "post": pcfg}, s)
    return tcfg, pcfg


def track_file(
    pred: Path, out: Path, index_root: Path | None = None, tcfg: TrackerConfig | None = None, pcfg: PostConfig | None = None
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tcfg = tcfg or TrackerConfig()
    seqs = read_sequences(pred, index_root)
    res: list[tuple[Sequence_, list[Trace]]] = []
    n_tracks = 0
    for seq in seqs:
        traces, tracks, _ = track_sequence(seq, tcfg, pcfg)
        res.append((seq, traces))
        n_tracks += len(traces)
    n = write_tracked(res, out)
    info = {"sequences": len(seqs), "lines": n, "traces": n_tracks, "seconds": round(time.perf_counter() - t0, 2)}
    log.info("tracked %s -> %s: %s", pred, out, info)
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True, help="prediction JSONL of any detector")
    ap.add_argument("--out", required=True, help="tracked prediction JSONL (with track_id)")
    ap.add_argument("--index", default=None, help="eval-set root or index.jsonl giving clip / frame / t of the images")
    ap.add_argument("--no-post", action="store_true", help="tracking only (ids), no interpolation / smoothing / margin")
    ap.add_argument("--set", action="append", default=[], metavar="GROUP.FIELD=VALUE", help="override tracker.* / post.* fields")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    tcfg, pcfg = configs_from_args(a.set)
    track_file(Path(a.pred), Path(a.out), Path(a.index) if a.index else None, tcfg, None if a.no_post else pcfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
