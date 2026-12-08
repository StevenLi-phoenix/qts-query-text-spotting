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
    min_cells: int = 1
    max_components: int = 64  # only the largest components are decoded (bounds the cost on noisy maps)
    near_frac: float = 0.25  # share of a component's cells (the closest ones) that vote for a corner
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
        score = float(p.mean())
        if score < cfg.min_score:
            continue
        centres = np.stack([xs + 0.5, ys + 0.5], 1) * STRIDE  # (M, 2) pixels
        off = _slog_inv(geo[:, ys, xs].T.astype(np.float64)).reshape(-1, 6, 2)  # (M, 6, 2)
        votes = centres[:, None, :] + off
        m = len(xs)
        take = max(1, int(np.ceil(cfg.near_frac * m)))
        corners = np.zeros((4, 2))
        for c in range(4):
            dist = np.linalg.norm(off[:, c], axis=1)
            near = np.argsort(dist)[:take]
            wts = p[near]
            corners[c] = (votes[near, c] * wts[:, None]).sum(0) / wts.sum()
        height = float(np.median(np.linalg.norm(off[:, 4] - off[:, 5], axis=1)))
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
