"""Parameterised ground-truth trajectories + injected detector noise + metrics, for validating track.py / apply.py.

A scenario is a ``Scenario``: per-frame ground truth ``{gt_id: quad}`` (a target that is present but occluded is still in
the ground truth, since a mask must cover it) plus the per-frame clock (with shot cuts). ``corrupt`` turns it into
detector output (misses in bursts, corner jitter, false positives, score model). ``evaluate`` scores the tracker's output.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon

from qts.track import Clock, TrackDet, quad_hw


def make_quad(cx: float, cy: float, h: float, aspect: float = 8.0, theta: float = 0.0, persp: float = 0.0) -> np.ndarray:
    w = h * aspect
    hl, hr = h * (1 - persp), h * (1 + persp)
    q = np.array([[-w / 2, -hl / 2], [w / 2, -hr / 2], [w / 2, hr / 2], [-w / 2, hl / 2]], dtype=np.float64)
    ca, sa = math.cos(theta), math.sin(theta)
    return (q @ np.array([[ca, sa], [-sa, ca]]) + [cx, cy]).astype(np.float32)


@dataclass
class Scenario:
    name: str
    gt: list[dict[int, np.ndarray]]  # per frame: gt id -> quad
    clock: Clock
    # frames in which the detector is forced to miss everything / a specific target (occlusion)
    blind: dict[int, set[int]] = field(default_factory=dict)  # gt id -> frames that are occluded
    ids_must_split: bool = False

    @property
    def n(self) -> int:
        return len(self.gt)


def _ease(u: np.ndarray, kind: str) -> np.ndarray:
    return {"linear": u, "in": u**3, "out": 1 - (1 - u) ** 3, "inout": 3 * u**2 - 2 * u**3}[kind]


def _clock(n: int, fps: float = 30.0, vfr: bool = False, cuts: tuple[int, ...] = (), seed: int = 0) -> Clock:
    t = np.arange(n) / fps
    if vfr:
        rng = np.random.default_rng(seed)
        t = np.cumsum(np.r_[0, rng.uniform(0.7, 1.3, n - 1) / fps])
    cut = np.zeros(n, bool)
    for c in cuts:
        cut[c] = True
    return Clock(t, np.ones(n, bool), cut)


def sc_linear(n: int = 150, vfr: bool = False) -> Scenario:
    clock = _clock(n, vfr=vfr)
    gt = []
    for i in range(n):
        u = clock.t[i] / clock.t[-1]  # motion is a function of time, so VFR sampling does not change the path
        gt.append({0: make_quad(200 + 800 * u, 300 + 60 * u, 30, 8, 0.05 * u)})
    return Scenario("linear", gt, clock)


def sc_throw(n: int = 120, vfr: bool = False) -> Scenario:
    """Subtitle flung in: cubic ease-in from the corner, 1.5 turns of rotation, scale 0.5 -> 1.5; ~80 px/frame at the end."""
    T = 40 / 30.0
    clock = _clock(n, vfr=vfr)
    gt = []
    for i in range(n):
        u = _ease(np.array(min(clock.t[i] / T, 1.0)), "in")
        gt.append({0: make_quad(100 + 1000 * u, 600 - 500 * u, 24 + 24 * u, 6, 3 * math.pi * float(u), 0.1 * float(u))})
    return Scenario("throw", gt, clock)


def sc_whip(n: int = 100) -> Scenario:
    """Abrupt motion: static, then 12 frames at constant 50 px/frame with a 45 degree snap rotation, then a hard stop
    (velocity discontinuities: a smoother that follows poorly lags or rounds the corners)."""
    gt = []
    for i in range(n):
        k = min(max(i - 30, 0), 12)
        gt.append({0: make_quad(200 + 50 * k, 300 + 20 * k, 30, 8, (math.pi / 4) * k / 12)})
    return Scenario("whip", gt, _clock(n))


def sc_rotate_scale(n: int = 90) -> Scenario:
    gt = []
    for i in range(n):
        u = i / (n - 1)
        gt.append({0: make_quad(640, 360, 40 - 32 * u, 6, 2 * math.pi * u)})
    return Scenario("rotate_scale", gt, _clock(n))


def sc_cross(n: int = 80) -> Scenario:
    gt = []
    for i in range(n):
        u = i / (n - 1)
        gt.append(
            {
                0: make_quad(150 + 900 * u, 250 + 200 * u, 30, 8),
                1: make_quad(1050 - 900 * u, 250 + 200 * (1 - u) + 0 * u, 30, 8),
            }
        )
    return Scenario("cross", gt, _clock(n))


def sc_cross_fast(n: int = 60) -> Scenario:
    gt = []
    for i in range(n):
        u = i / (n - 1)
        gt.append({0: make_quad(100 + 1080 * u, 300 + 40 * u, 28, 7, 0.0), 1: make_quad(1180 - 1080 * u, 340 - 40 * u, 28, 7, 0.0)})
    return Scenario("cross_fast", gt, _clock(n))


def sc_occlusion(n: int = 150) -> Scenario:
    s = sc_linear(n)
    s.name = "occlusion"
    s.blind = {0: set(range(30, 34)) | set(range(70, 78)) | set(range(110, 113))}
    return s


def sc_vanish(n: int = 150) -> Scenario:
    """Present 0-59, really gone 60-89 (30 frames), a new instance (new gt id) 90-149 at the same place."""
    gt: list[dict[int, np.ndarray]] = []
    for i in range(n):
        q = make_quad(300 + 3 * i, 400, 30, 8)
        if i < 60:
            gt.append({0: q})
        elif i < 90:
            gt.append({})
        else:
            gt.append({1: make_quad(300 + 3 * 90 + 0 * i, 400, 30, 8)})
    return Scenario("vanish", gt, _clock(n), ids_must_split=True)


def sc_cut(n: int = 140) -> Scenario:
    gt = []
    for i in range(n):
        if i < 70:
            gt.append({0: make_quad(300 + 4 * i, 300, 30, 8)})
        else:
            gt.append({1: make_quad(300 + 4 * 70 + 2 * (i - 70), 330, 30, 8)})  # right after the cut: ~ same place, new shot
    return Scenario("cut", gt, _clock(n, cuts=(70,)), ids_must_split=True)


def all_scenarios(vfr: bool = False) -> list[Scenario]:
    return [sc_linear(vfr=vfr), sc_throw(vfr=vfr), sc_whip(), sc_rotate_scale(), sc_cross(), sc_cross_fast(), sc_occlusion(), sc_vanish(), sc_cut()]


# ------------------------------------------------------------------------------------------ detector noise
@dataclass
class NoiseCfg:
    p_miss: float = 0.04  # probability that a miss burst starts at a frame (per target)
    burst: tuple[int, int] = (1, 5)  # burst length range (frames)
    sigma_h: float = 0.06  # corner jitter std, in text heights
    fp_rate: float = 0.08  # false-positive quads per frame (isolated, 1-2 frames)
    score_true: tuple[float, float] = (0.6, 0.98)
    score_fp: tuple[float, float] = (0.15, 0.55)
    edge_miss: int = 2  # up to this many frames missed at the start / end of each ground-truth presence run (fades, blur)
    seed: int = 0


def corrupt(sc: Scenario, nz: NoiseCfg) -> list[list[TrackDet]]:
    """Per frame: simulated detector output (no track ids)."""
    rng = np.random.default_rng(nz.seed)
    missing: dict[int, set[int]] = defaultdict(set)
    ids = {g for fr in sc.gt for g in fr}
    for g in ids:
        i = 0
        while i < sc.n:
            if rng.random() < nz.p_miss:
                L = int(rng.integers(nz.burst[0], nz.burst[1] + 1))
                missing[g].update(range(i, i + L))
                i += L
            i += 1
    for g, fs in sc.blind.items():
        missing[g] |= fs
    if nz.edge_miss > 0:
        for g in ids:
            fr = [i for i in range(sc.n) if g in sc.gt[i]]
            a, b = fr[0], fr[-1]
            missing[g].update(range(a, a + int(rng.integers(0, nz.edge_miss + 1))))
            missing[g].update(range(b - int(rng.integers(0, nz.edge_miss + 1)) + 1, b + 1))
    out: list[list[TrackDet]] = []
    fp_left: list[tuple[np.ndarray, int]] = []
    for i, fr in enumerate(sc.gt):
        dets: list[TrackDet] = []
        for g, q in fr.items():
            if i in missing[g]:
                continue
            h, _ = quad_hw(q)
            qn = q + rng.normal(0, nz.sigma_h * h, size=q.shape).astype(np.float32)
            dets.append(TrackDet(qn, float(rng.uniform(*nz.score_true))))
        if rng.random() < nz.fp_rate:
            q = make_quad(rng.uniform(100, 1180), rng.uniform(50, 670), rng.uniform(14, 40), rng.uniform(4, 10), rng.uniform(-0.3, 0.3))
            fp_left.append((q, int(rng.integers(1, 3))))
        nxt = []
        for q, left in fp_left:
            dets.append(TrackDet(q + rng.normal(0, 1.0, q.shape).astype(np.float32), float(rng.uniform(*nz.score_fp))))
            if left > 1:
                nxt.append((q, left - 1))
        fp_left = nxt
        out.append(dets)
    return out


# ------------------------------------------------------------------------------------------ metrics
def _poly(q: np.ndarray) -> shapely.Geometry:
    p = Polygon(np.asarray(q, np.float64))
    return p if p.is_valid else p.buffer(0)


@dataclass
class Metrics:
    idf1: float
    idsw: int
    n_pred_tracks: int
    n_gt_tracks: int
    coverage: float  # mean fraction of GT area covered (union of all output quads)
    full_cover: float  # fraction of GT instances covered >= 99%
    corner_err: float  # mean corner distance / h on frames where a quad of the matched track exists (no margin)
    corner_p90: float
    lag: float  # frames; positive = output trails the truth
    fp_frames: int  # output quads that overlap no ground truth (IoU<0.1 with every GT of the frame)
    over: float  # mean (output area outside GT) / GT area for covered instances
    jitter: float  # official qts.eval jitter mean (corner displacement residual / h)


def evaluate(sc: Scenario, out: list[list[tuple[int, np.ndarray, float]]]) -> Metrics:
    """``out[i]``: (track id, quad, score) the pipeline outputs on frame i."""
    from qts.eval.cases import build_cases
    from qts.eval.metrics import ScoreConfig, score_cases
    from qts.eval.predictions import PredLine
    from qts.io import EvalItem
    from qts.types import Detection, QueryTarget, Span

    items, lines = [], {}
    for i in range(sc.n):
        img = f"f{i:05d}"
        spans = [Span(quad=q, char_quads=[], track_id=g) for g, q in sc.gt[i].items()]
        items.append(EvalItem(image=img, queries=[QueryTarget("q", spans)], clip="c", frame=i))
        lines[(img, "q")] = PredLine(img, "q", [Detection(q, s, tid) for tid, q, s in out[i]])
    cfg = ScoreConfig(iou_thrs=(0.5,), tau=0.2)
    cases, stats = build_cases(items, lines, cfg.iou_thrs)
    rep = score_cases(cases, cfg, stats, list(lines.values()))
    tr = rep["ops"]["fixed"]["tracking"] if "ops" in rep and "fixed" in rep["ops"] else {}
    idf1 = tr.get("idf1") if tr else None
    idsw = tr.get("idsw", 0) if tr else 0
    npt = tr.get("n_pred_tracks", 0) if tr else 0
    ngt = tr.get("n_gt_tracks", 0) if tr else 0
    jit = (tr.get("jitter") or {}).get("mean") if tr else None

    fulls, overs, errs, fps = 0, [], [], 0
    n_inst = 0
    cover_list = []
    for i in range(sc.n):
        outp = [_poly(q) for _, q, _ in out[i]]
        union = shapely.union_all(outp) if outp else None
        for g, q in sc.gt[i].items():
            n_inst += 1
            gp = _poly(q)
            if union is None or union.is_empty:
                c = 0.0
                ov = 0.0
            else:
                inter = gp.intersection(union).area
                c = inter / gp.area
                ov = max(union.intersection(gp.buffer(3 * quad_hw(q)[0])).area - inter, 0.0) / gp.area
            cover_list.append(c)
            if c >= 0.99:
                fulls += 1
            overs.append(ov)
        for _, q, _ in out[i]:
            if not sc.gt[i] or max(_poly(q).intersection(_poly(gq)).area / max(_poly(q).union(_poly(gq)).area, 1e-9) for gq in sc.gt[i].values()) < 0.1:
                fps += 1
    # corner error + lag: match each output quad to the GT with highest IoU
    pairs: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for i in range(sc.n):
        for _, q, _ in out[i]:
            best, bg = 0.0, None
            for g, gq in sc.gt[i].items():
                a, b = _poly(q), _poly(gq)
                iou = a.intersection(b).area / max(a.union(b).area, 1e-9)
                if iou > best:
                    best, bg = iou, g
            if bg is not None and best > 0.3:
                pairs.append((i, bg, q, sc.gt[i][bg]))
                errs.append(float(np.linalg.norm(q - sc.gt[i][bg], axis=1).mean() / quad_hw(sc.gt[i][bg])[0]))
    # lag: best integer/fractional shift of the output against the GT of the same id
    lag = _lag(sc, out)
    e = np.array(errs) if errs else np.array([np.nan])
    return Metrics(
        idf1=float(idf1) if idf1 is not None else float("nan"),
        idsw=int(idsw),
        n_pred_tracks=int(npt),
        n_gt_tracks=int(ngt),
        coverage=float(np.mean(cover_list)) if cover_list else float("nan"),
        full_cover=fulls / max(n_inst, 1),
        corner_err=float(np.nanmean(e)),
        corner_p90=float(np.nanpercentile(e, 90)),
        lag=lag,
        fp_frames=fps,
        over=float(np.mean(overs)) if overs else float("nan"),
        jitter=float(jit) if jit is not None else float("nan"),
    )


def _lag(sc: Scenario, out: list[list[tuple[int, np.ndarray, float]]]) -> float:
    """Shift k (frames, fractional) minimising the corner distance between output(t) and GT(t-k); >0 = trailing."""
    gid = sorted({g for fr in sc.gt for g in fr})
    if not gid:
        return float("nan")
    errs = {}
    for k in (-3, -2, -1, 0, 1, 2, 3):
        tot, cnt = 0.0, 0
        for i in range(sc.n):
            j = i - k
            if j < 0 or j >= sc.n:
                continue
            for _, q, _ in out[i]:
                best = None
                for g, gq in sc.gt[j].items():
                    d = float(np.linalg.norm(q - gq, axis=1).mean() / quad_hw(gq)[0])
                    if best is None or d < best:
                        best = d
                if best is not None and best < 1.0:
                    tot += best
                    cnt += 1
        errs[k] = tot / cnt if cnt > 20 else float("inf")
    ks = sorted(errs)
    kb = min(ks, key=lambda k: errs[k])
    if kb in (ks[0], ks[-1]) or not np.isfinite(errs[kb - 1]) or not np.isfinite(errs[kb + 1]):
        return float(kb)
    a, b, c = errs[kb - 1], errs[kb], errs[kb + 1]
    den = a - 2 * b + c
    return float(kb + (0.5 * (a - c) / den if den > 1e-12 else 0.0))
