"""One (image, query) pair = one ``Case``: ground truth, ignore regions, sorted predictions and matching.

Matching is greedy in descending score order (COCO style): each prediction takes the still-unmatched
GT with the highest IoU >= threshold; otherwise a prediction that overlaps an ignore span (IoU >=
threshold) or lies mostly (>= 50 % of its area) inside an ``EvalItem.ignore`` region is *ignored*
(neither right nor wrong); anything else is a false positive. Because the pass runs in score order,
the TP/FP flag of a prediction does not depend on the score threshold that is applied afterwards.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import shapely

from qts.eval.geometry import areas, corner_errors, grow_quad, intersection_areas, iou_matrix, quad_height, quad_poly
from qts.eval.predictions import PredLine
from qts.io import EvalItem
from qts.types import QueryTarget, is_fuzzy_variant

log = logging.getLogger(__name__)

FP, TP, IGN = 0, 1, 2
REGION_IGNORE_FRAC = 0.5


class Case:
    def __init__(
        self,
        item_idx: int,
        item: EvalItem,
        q: QueryTarget,
        line: PredLine | None,
        iou_thrs: Sequence[float],
        max_dets: int = 50,
    ) -> None:
        self.item_idx = item_idx
        self.image = item.image
        self.query = q.text
        self.clip = item.clip
        self.frame = item.frame
        self.meta: dict[str, Any] = item.meta
        self.neg_kind = q.neg_kind
        self.present = len(q.spans) > 0
        self.ambiguous = (not self.present) and len(q.ignore_spans) > 0
        self.has_line = line is not None
        self.ms = None if line is None else line.ms

        # ground truth
        self.gt_quads = [np.asarray(s.quad, dtype=np.float64).reshape(4, 2) for s in q.spans]
        self.gt_polys = [quad_poly(x) for x in self.gt_quads]
        self.gt_area = areas(self.gt_polys)
        self.gt_h = np.array([quad_height(x) for x in self.gt_quads], dtype=np.float64)
        self.gt_track = np.array([s.track_id for s in q.spans], dtype=np.int64)
        self.gt_kind = [_span_kind(item, s) for s in q.spans]
        self.ign_span_polys = [quad_poly(s.quad) for s in q.ignore_spans]
        self.ign_region_polys = [quad_poly(r) for r in item.ignore]

        # predictions, sorted by score (stable, so ties keep file order -> deterministic)
        dets = [] if line is None else list(line.dets)
        self.n_dropped = max(0, len(dets) - max_dets)
        order = sorted(range(len(dets)), key=lambda i: (-float(dets[i].score), i))[:max_dets]
        dets = [dets[i] for i in order]
        self.scores = np.array([float(d.score) for d in dets], dtype=np.float64)
        self.pred_quads = [np.asarray(d.quad, dtype=np.float64).reshape(4, 2) for d in dets]
        self.pred_polys = [quad_poly(x) for x in self.pred_quads]
        self.pred_track = np.array([int(d.track_id) for d in dets], dtype=np.int64)
        self.pred_h = np.array([quad_height(x) for x in self.pred_quads], dtype=np.float64)

        self.iou_g = iou_matrix(self.pred_polys, self.gt_polys)
        self.status: dict[float, np.ndarray] = {}
        self.match_gt: dict[float, np.ndarray] = {}
        for thr in iou_thrs:
            self._match(thr)

        self._allowed: shapely.Geometry | None = None
        self._grown: dict[float, list[shapely.Geometry]] = {}
        self._match_extras(iou_thrs[0])

    # ------------------------------------------------------------------ matching
    def _match(self, thr: float) -> None:
        n_p, n_g = len(self.pred_polys), len(self.gt_polys)
        status = np.full(n_p, FP, dtype=np.int8)
        match = np.full(n_p, -1, dtype=np.int64)
        if n_p:
            iou_i = iou_matrix(self.pred_polys, self.ign_span_polys)
            region_frac = np.zeros((n_p, len(self.ign_region_polys)))
            if self.ign_region_polys:
                pa = areas(self.pred_polys)
                inter = intersection_areas(self.pred_polys, self.ign_region_polys)
                with np.errstate(divide="ignore", invalid="ignore"):
                    region_frac = np.where(pa[:, None] > 1e-9, inter / pa[:, None], 0.0)
            taken = np.zeros(n_g, dtype=bool)
            eps = 1e-9
            for p in range(n_p):
                best, best_iou = -1, thr - eps
                for g in range(n_g):
                    if not taken[g] and self.iou_g[p, g] > best_iou:
                        best, best_iou = g, self.iou_g[p, g]
                if best >= 0:
                    taken[best] = True
                    status[p], match[p] = TP, best
                elif (iou_i.shape[1] and iou_i[p].max() >= thr - eps) or (
                    region_frac.shape[1] and region_frac[p].max() >= REGION_IGNORE_FRAC - eps
                ):
                    status[p] = IGN
        self.status[thr] = status
        self.match_gt[thr] = match

    def _match_extras(self, primary: float) -> None:
        """Per-prediction corner errors of the TP matches and per-GT score of the matching prediction."""
        n_p, n_g = self.n_pred, len(self.gt_polys)
        self.corner_e = np.full(n_p, np.nan)
        self.corner_f = np.full(n_p, np.nan)
        self.gt_match_score = np.full(n_g, -1.0)
        self.gt_corner_e = np.full(n_g, np.nan)
        st, mg = self.status[primary], self.match_gt[primary]
        for p in range(n_p):
            if st[p] == TP:
                g = int(mg[p])
                e, ef = corner_errors(self.pred_quads[p], self.gt_quads[g])
                self.corner_e[p], self.corner_f[p] = e, ef
                self.gt_match_score[g] = self.scores[p]
                self.gt_corner_e[g] = e

    # ------------------------------------------------------------------ geometry of top-m unions
    @property
    def n_pred(self) -> int:
        return len(self.scores)

    def _allowed_region(self) -> shapely.Geometry:
        if self._allowed is None:
            parts = [
                p for p in (self.gt_polys + self.ign_span_polys + self.ign_region_polys) if not p.is_empty
            ]
            self._allowed = shapely.union_all(parts) if parts else shapely.Polygon()
        return self._allowed

    def cover_polys(self, margin_px: float = 0.0) -> list[shapely.Geometry]:
        """Prediction polygons used for coverage / spill: every box grown outwards by ``margin_px`` first (0 = as is).

        Matching, IoU, corner error and jitter always use the bare boxes."""
        if margin_px <= 0:
            return self.pred_polys
        if margin_px not in self._grown:
            self._grown[margin_px] = [quad_poly(grow_quad(q, margin_px)) for q in self.pred_quads]
        return self._grown[margin_px]

    def state_arrays(self, margin_px: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Union of the top-m predictions (each grown by ``margin_px``) for m = 0..n against the GT.

        Returns ``(gcov, area, out)``: ``gcov[m, g]`` = share of GT ``g`` covered, ``area[m]`` = union
        area, ``out[m]`` = part of the union outside every GT / ignore span / ignore region.
        """
        n, n_g = self.n_pred, len(self.gt_polys)
        gcov, area, out = np.zeros((n + 1, n_g)), np.zeros(n + 1), np.zeros(n + 1)
        if n == 0:
            return gcov, area, out
        allowed = self._allowed_region()
        gt_arr = np.asarray(self.gt_polys, dtype=object) if n_g else None
        ok_gt = self.gt_area > 1e-9
        union: shapely.Geometry | None = None
        polys = self.cover_polys(margin_px)
        for m in range(1, n + 1):
            p = polys[m - 1]
            if not p.is_empty:
                union = p if union is None else shapely.union(union, p)
            if union is None:
                continue
            area[m] = float(union.area)
            if gt_arr is not None:
                inter = shapely.area(shapely.intersection(union, gt_arr))
                gcov[m] = np.where(ok_gt, np.minimum(1.0, inter / np.maximum(self.gt_area, 1e-9)), 0.0)
            inside = 0.0 if allowed.is_empty else float(shapely.intersection(union, allowed).area)
            out[m] = max(area[m] - inside, 0.0)
        return gcov, area, out

    # ------------------------------------------------------------------ query level
    def query_score(self, primary_thr: float) -> float:
        """Highest score among non-ignored predictions (0 when there is none)."""
        if not self.n_pred:
            return 0.0
        keep = self.status[primary_thr] != IGN
        return float(self.scores[keep].max()) if keep.any() else 0.0


def _span_kind(item: EvalItem, span: Any) -> str:
    """Instance kind of a GT span: from the full transcription when there is one, else meta['kind']."""
    if item.label is not None and 0 <= span.instance_index < len(item.label.instances):
        return str(item.label.instances[span.instance_index].kind)
    k = item.meta.get("kind") if item.meta else None
    return str(k) if k is not None else "unknown"


@dataclass
class BuildStats:
    n_items: int = 0
    n_cases: int = 0
    n_missing_lines: int = 0
    n_extra_lines: int = 0
    n_filtered_queries: int = 0
    n_fuzzy_queries: int = 0  # one-edit variants left out of the score (``fuzzy_min_len``)
    n_dropped_dets: int = 0
    notes: list[str] = field(default_factory=list)


def build_cases(
    items: Sequence[EvalItem],
    preds: dict[tuple[str, str], PredLine],
    iou_thrs: Sequence[float],
    only_queries: Sequence[str] | None = None,
    only_predicted_queries: bool = False,
    max_dets: int = 50,
    fuzzy_min_len: int = 0,
) -> tuple[list[Case], BuildStats]:
    stats = BuildStats(n_items=len(items))
    wanted: set[str] | None = set(only_queries) if only_queries else None
    if only_predicted_queries:
        pq = {q for (_, q) in preds}
        wanted = pq if wanted is None else (wanted & pq)
    cases: list[Case] = []
    used: set[tuple[str, str]] = set()
    for idx, it in enumerate(items):
        for q in it.queries:
            if wanted is not None and q.text not in wanted:
                stats.n_filtered_queries += 1
                continue
            if not q.spans and is_fuzzy_variant(q.text, q.neg_kind, fuzzy_min_len):
                # a one-edit variant of an on-screen string: reporting it is the wanted behaviour, not an error,
                # and the set has no box for it, so it is neither a positive nor a negative here
                stats.n_fuzzy_queries += 1
                continue
            key = (it.image, q.text)
            line = preds.get(key)
            if line is None:
                stats.n_missing_lines += 1
            else:
                used.add(key)
            cases.append(Case(idx, it, q, line, iou_thrs, max_dets))
            stats.n_dropped_dets += cases[-1].n_dropped
    stats.n_extra_lines = (
        len(set(preds) - used)
        if wanted is None
        else sum(1 for k in preds if k not in used and k[1] in wanted)
    )
    stats.n_cases = len(cases)
    if stats.n_missing_lines:
        log.warning(
            "%d (image, query) pairs have no prediction line: scored as 'no detection'", stats.n_missing_lines
        )
    if stats.n_dropped_dets:
        log.warning(
            "kept the %d highest-scoring detections per (image, query): dropped %d lower-scoring ones",
            max_dets,
            stats.n_dropped_dets,
        )
    if stats.n_extra_lines:
        log.warning(
            "%d prediction lines do not match any (image, query) of the eval set: ignored",
            stats.n_extra_lines,
        )
    return cases, stats
