"""Decoding outside the network graph (numpy / cv2 only): match map + geometry -> quadrilaterals.

Per query: threshold the match probability, take connected components (no NMS), and for each component

1. every cell votes for the four corners (tl, tr, br, bl in reading order) and for the nearest points on
   the top and bottom edge lines;
2. each corner is taken from the cells closest to it (far cells regress it poorly, near cells well);
3. the top / bottom edges are refined by a line fit through all edge votes of the component, and the
   corners are projected onto those lines. The two lines are fitted independently, so the result is a
   general quadrilateral (any rotation including upside-down, perspective with unequal end heights).

Reading direction comes from the corner identities themselves: the network regresses "tl" towards the
start of the string, which it reads off the alignment index ramp.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from qts.model.config import STRIDE
from qts.types import Detection

GEO_UNIT = 4.0


@dataclass
class DecodeConfig:
    bin_thr: float = 0.3  # match probability that joins a component
    min_score: float = 0.3  # mean probability a component needs to be reported
    # how a component is scored: "mean" = mean probability of all its cells (cells just above ``bin_thr`` at the
    # rim pull it down, the more the thinner the component); "core" = mean of the best ``score_core`` share of
    # its cells (the kernel the match map is trained on is the middle half of the line)
    score_mode: str = "core"
    score_core: float = 0.5
    min_cells: int = 1
    max_components: int = 64  # only the largest components are decoded (bounds the cost on noisy maps)
    near_frac: float = 0.25  # share of a component's cells (the closest ones) that vote for a corner
    # ... but only cells that see the corner from at most this many text heights away (0 = no limit): on a long
    # line a quarter of the cells reaches 10 heights and more, where the regression is trained with a low weight
    near_heights: float = 3.0
    near_min: int = 8  # votes kept whatever the distance
    vote_trim: float = 0.3  # votes farther than this many text heights from the median vote are dropped (0 = off)
    line_fit_min_cells: int = 6
    line_fit_min_aspect: float = 2.5  # fit edge lines only when the span is this many heights long


def _slog_inv(x: np.ndarray) -> np.ndarray:
    return np.sign(x) * GEO_UNIT * np.expm1(np.minimum(np.abs(x), 7.5))


def _fit_line(pts: np.ndarray, wts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted total-least-squares line: returns (point on the line, unit direction)."""
    c = (pts * wts[:, None]).sum(0) / wts.sum()
    d = pts - c
    cov = (d * wts[:, None]).T @ d
    vals, vecs = np.linalg.eigh(cov)
    return c, vecs[:, int(np.argmax(vals))]


def _project(p: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    return c + np.dot(p - c, d) * d


def decode_query(prob: np.ndarray, geo: np.ndarray, cfg: DecodeConfig | None = None) -> list[Detection]:
    """prob (h, w) match probabilities, geo (12, h, w) signed-log offsets -> detections, best first."""
    cfg = cfg or DecodeConfig()
    mask = (prob > cfg.bin_thr).astype(np.uint8)
    if not mask.any():
        return []
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    dets: list[Detection] = []
    comps = np.nonzero(stats[1:, cv2.CC_STAT_AREA] >= cfg.min_cells)[0] + 1
    if len(comps) > cfg.max_components:
        keep = np.argsort(-stats[comps, cv2.CC_STAT_AREA], kind="stable")[: cfg.max_components]
        comps = comps[keep]
    for comp in comps:
        x0, y0, bw, bh = stats[comp][:4]
        ys, xs = np.nonzero(labels[y0 : y0 + bh, x0 : x0 + bw] == comp)
        ys, xs = ys + y0, xs + x0
        p = prob[ys, xs].astype(np.float64)
        if cfg.score_mode == "core":
            n_core = max(1, int(np.ceil(cfg.score_core * len(p))))
            score = float(np.partition(p, len(p) - n_core)[len(p) - n_core :].mean())
        elif cfg.score_mode == "mean":
            score = float(p.mean())
        else:
            raise ValueError(f"unknown score_mode {cfg.score_mode!r}")
        if score < cfg.min_score:
            continue
        centres = np.stack([xs + 0.5, ys + 0.5], 1) * STRIDE  # (M, 2) pixels
        off = _slog_inv(geo[:, ys, xs].T.astype(np.float64)).reshape(-1, 6, 2)  # (M, 6, 2)
        votes = centres[:, None, :] + off
        m = len(xs)
        take = max(1, int(np.ceil(cfg.near_frac * m)))
        height = float(np.median(np.linalg.norm(off[:, 4] - off[:, 5], axis=1)))
        corners = np.zeros((4, 2))
        for c in range(4):
            dist = np.linalg.norm(off[:, c], axis=1)
            order = np.argsort(dist)
            k = take
            if cfg.near_heights > 0:
                within = int(np.searchsorted(dist[order], cfg.near_heights * max(height, float(STRIDE))))
                k = min(take, max(within, min(cfg.near_min, m)))
            near = order[:k]
            v, wts = votes[near, c], p[near]
            if cfg.vote_trim > 0 and k >= 3:
                ok = np.linalg.norm(v - np.median(v, axis=0), axis=1) <= cfg.vote_trim * max(height, float(STRIDE))
                if ok.any():
                    v, wts = v[ok], wts[ok]
            corners[c] = (v * wts[:, None]).sum(0) / wts.sum()
        length = 0.5 * (np.linalg.norm(corners[1] - corners[0]) + np.linalg.norm(corners[2] - corners[3]))
        for edge, (a, b) in ((4, (0, 1)), (5, (3, 2))):
            pts = votes[:, edge]
            if m >= cfg.line_fit_min_cells and length > cfg.line_fit_min_aspect * max(height, 1.0):
                c0, d = _fit_line(pts, p)
            else:  # short span: keep the corner-to-corner direction, take the offset from the edge votes
                c0 = (pts * p[:, None]).sum(0) / p.sum()
                d = corners[b] - corners[a]
                norm = np.linalg.norm(d)
                if norm < 1e-6:
                    continue
                d = d / norm
            corners[a] = _project(corners[a], c0, d)
            corners[b] = _project(corners[b], c0, d)
        dets.append(Detection(quad=corners.astype(np.float32), score=score))
    dets.sort(key=lambda d: -d.score)
    return dets


def decode_batch(
    match_logit: np.ndarray, geo: np.ndarray, cfg: DecodeConfig | None = None
) -> list[list[Detection]]:
    """match_logit (K, h, w), geo (K, 12, h, w) for the K queries of one image."""
    prob = 1.0 / (1.0 + np.exp(-match_logit.astype(np.float32)))
    return [decode_query(prob[k], geo[k], cfg) for k in range(prob.shape[0])]



# ------------------------------------------------------------------------------------------------ multi-scale merge
@dataclass
class MergeConfig:
    """Cross-scale merge of the detections of one query (see ``merge_scales``)."""

    cluster_iou: float = 0.3  # detections of different scales whose quads overlap at least this (IoU) are one instance ...
    cluster_iom: float = 0.6  # ... or when this share of the smaller quad lies inside the other (fragments of one instance)
    sweet_lo: float = 10.0  # text height (px, measured in the scaled image) where detection is most reliable ...
    sweet_hi: float = 64.0  # ... up to here; outside the zone the priority decays by ``octave_decay`` per octave
    octave_decay: float = 0.5
    geo_target_h: float = 80.0  # geometry source: the member whose text height (in its own scale) is closest to this (log)
    geo_max_dist: float = 0.6  # a geometry candidate's corners (in reading order) must be this close to the anchor's (x height)
    geo_mode: str = "wmean"  # "nearest" = one member's quad | "wmean" = weighted mean of the agreeing members' corners
    geo_sigma: float = 0.5  # wmean: weight of a member = exp(-0.5 * (log2(h / geo_target_h) / sigma) ** 2)
    geo_min_score: float = 0.3  # ... and have at least this score
    agree_bonus: float = 0.05  # added to the score per extra scale that confirms the instance (cross-scale agreement)
    score_mode: str = "wmax"  # merged score: "wmax" = max over members of score * weight | "max" = raw max | "anchor"


def _quad_area(q: np.ndarray) -> float:
    return float(cv2.contourArea(np.asarray(q, np.float32)))


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two convex quads (any orientation)."""
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a32, b32)
    union = _quad_area(a32) + _quad_area(b32) - float(inter)
    return float(inter) / union if union > 1e-9 else 0.0


def quad_overlap(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(IoU, intersection / smaller area) of two convex quads."""
    a32, b32 = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter = float(cv2.intersectConvexConvex(a32, b32)[0])
    aa, ab = _quad_area(a32), _quad_area(b32)
    union = aa + ab - inter
    return (inter / union if union > 1e-9 else 0.0), (inter / min(aa, ab) if min(aa, ab) > 1e-9 else 0.0)


def _corner_dist(ref: np.ndarray, q: np.ndarray) -> float:
    """Mean distance of corresponding corners / height of ``ref`` (large when the reading order is flipped)."""
    ref, q = np.asarray(ref, np.float64), np.asarray(q, np.float64)
    return float(np.linalg.norm(ref - q, axis=1).mean()) / max(_quad_height(ref), 1e-3)


def _quad_height(q: np.ndarray) -> float:
    q = np.asarray(q, np.float64)
    return 0.5 * (float(np.linalg.norm(q[3] - q[0])) + float(np.linalg.norm(q[2] - q[1])))


def sweet_weight(h: float, cfg: MergeConfig) -> float:
    """Priority weight of a detection whose text is ``h`` px tall in the image it was found in (1 inside the sweet zone)."""
    h = max(h, 1e-3)
    if h < cfg.sweet_lo:
        octaves = float(np.log2(cfg.sweet_lo / h))
    elif h > cfg.sweet_hi:
        octaves = float(np.log2(h / cfg.sweet_hi))
    else:
        return 1.0
    return float(cfg.octave_decay**octaves)


def merge_scales(per_scale: Sequence[tuple[float, Sequence[Detection]]], cfg: MergeConfig | None = None) -> list[Detection]:
    """Merge the detections of one query found at several input scales (quads already in original coordinates).

    1. every detection gets a priority ``score * sweet_weight(height * scale)``: the scale at which the instance is
       inside the sweet zone of the network wins the detection;
    2. detections are clustered greedily in priority order: one that overlaps the anchor (first member) of an existing
       cluster (IoU >= ``cluster_iou``, or >= ``cluster_iom`` of the smaller quad inside the other: the fragments a
       big word breaks into at a too-fine scale) joins it, otherwise it starts a new cluster -> one box per instance;
    3. the merged geometry is the mean of the corners of the members that agree with the anchor (corners within
       ``geo_max_dist`` heights, same reading order), weighted by how close their text height in their own scale is to
       ``geo_target_h`` (the regressed corners are most precise on large text, long before detection gets worse);
    4. the merged score is the maximum over the members of ``score * weight``: a detection from a scale at which the
       text is far outside the sweet zone only survives when its raw score is high, which keeps the scores of
       different scales comparable (and removes the false alarms of the fine scale on big text).
    Returns the merged detections, best score first."""
    cfg = cfg or MergeConfig()
    pool: list[tuple[float, float, float, Detection]] = []  # (priority, scale, h_in_scale, det)
    for s, dets in per_scale:
        for d in dets:
            h = _quad_height(d.quad) * s
            pool.append((d.score * sweet_weight(h, cfg), s, h, d))
    pool.sort(key=lambda t: -t[0])
    clusters: list[list[tuple[float, float, float, Detection]]] = []
    for item in pool:
        for cl in clusters:
            iou, iom = quad_overlap(cl[0][3].quad, item[3].quad)
            if iou >= cfg.cluster_iou or iom >= cfg.cluster_iom:
                cl.append(item)
                break
        else:
            clusters.append([item])
    out: list[Detection] = []
    for cl in clusters:
        anchor = cl[0]
        cands = [it for it in cl[1:] if it[3].score >= cfg.geo_min_score and _corner_dist(anchor[3].quad, it[3].quad) <= cfg.geo_max_dist]
        cands.append(anchor)
        geo = min(cands, key=lambda it: abs(np.log(max(it[2], 1e-3) / cfg.geo_target_h)))
        quad = geo[3].quad
        w = np.zeros(0)
        if cfg.geo_mode == "wmean" and len(cands) > 1:
            w = np.array([np.exp(-0.5 * (np.log2(max(it[2], 1e-3) / cfg.geo_target_h) / cfg.geo_sigma) ** 2) for it in cands])
        if w.size and w.sum() > 1e-12:
            quad = (np.stack([np.asarray(it[3].quad, np.float64) for it in cands]) * w[:, None, None]).sum(0) / w.sum()
        if cfg.score_mode == "wmax":
            score = max(it[0] for it in cl)
        elif cfg.score_mode == "max":
            score = max(it[3].score for it in cl)
        else:
            score = anchor[3].score
        n_scales = len({it[1] for it in cl})
        score = min(1.0, score + cfg.agree_bonus * (n_scales - 1))
        out.append(Detection(quad=np.asarray(quad, np.float32).copy(), score=float(score)))
    out.sort(key=lambda d: -d.score)
    return out
