"""Polygon helpers for the scorer: general (possibly perspective-distorted) convex quads.

All areas / IoUs go through shapely so a quad is treated as the general quadrilateral it is, not as
a rotated rectangle. Degenerate or self-intersecting input is repaired (``make_valid``) or turned
into an empty polygon so that one broken prediction can never crash a whole evaluation.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np
import shapely
from shapely.geometry import Polygon

log = logging.getLogger(__name__)

EMPTY = Polygon()


def _polygonal(geom: shapely.Geometry) -> shapely.Geometry:
    """Keep only the polygonal part of a (possibly collection) geometry."""
    if geom.is_empty or geom.geom_type in ("Polygon", "MultiPolygon"):
        return geom
    parts = [p for p in shapely.get_parts(geom) if p.geom_type in ("Polygon", "MultiPolygon") and p.area > 0]
    if not parts:
        return EMPTY
    return shapely.union_all(parts)


def quad_poly(quad: np.ndarray | Sequence[Sequence[float]]) -> shapely.Geometry:
    """4x2 corner array -> polygon (empty polygon for non-finite / degenerate input)."""
    q = np.asarray(quad, dtype=np.float64).reshape(-1, 2)
    if q.shape[0] < 3 or not np.isfinite(q).all():
        return EMPTY
    p = Polygon(q)
    if not p.is_valid:
        p = _polygonal(shapely.make_valid(p))
    if p.is_empty or p.area <= 1e-9:
        return EMPTY
    return p


def areas(polys: Sequence[shapely.Geometry]) -> np.ndarray:
    if len(polys) == 0:
        return np.zeros(0)
    return shapely.area(np.asarray(polys, dtype=object))


def intersection_areas(a: Sequence[shapely.Geometry], b: Sequence[shapely.Geometry]) -> np.ndarray:
    """(len(a), len(b)) matrix of intersection areas."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    aa = np.asarray(a, dtype=object)[:, None]
    bb = np.asarray(b, dtype=object)[None, :]
    return shapely.area(shapely.intersection(aa, bb))


def iou_matrix(a: Sequence[shapely.Geometry], b: Sequence[shapely.Geometry]) -> np.ndarray:
    """(len(a), len(b)) matrix of polygon IoUs."""
    inter = intersection_areas(a, b)
    if inter.size == 0:
        return inter
    union = areas(a)[:, None] + areas(b)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 1e-9, inter / union, 0.0)
    return out


def quad_height(quad: np.ndarray) -> float:
    """Text height of a quad in reading order: mean length of the left and right edges."""
    q = np.asarray(quad, dtype=np.float64).reshape(4, 2)
    return float(0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])))


def corner_errors(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Mean corner distance / GT height, in reading-order correspondence and with 180-degree flip allowed.

    Returns ``(err, err_flip)``; ``err_flip = min(err, err of the correspondence rotated by two corners)``.
    Returns NaNs when the GT height is degenerate.
    """
    p = np.asarray(pred, dtype=np.float64).reshape(4, 2)
    g = np.asarray(gt, dtype=np.float64).reshape(4, 2)
    h = quad_height(g)
    if not np.isfinite(h) or h < 1e-6:
        return float("nan"), float("nan")
    e = float(np.linalg.norm(p - g, axis=1).mean() / h)
    e_rot = float(np.linalg.norm(p - np.roll(g, 2, axis=0), axis=1).mean() / h)
    return e, min(e, e_rot)
