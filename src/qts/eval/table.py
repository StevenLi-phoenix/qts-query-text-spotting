"""Flat numpy view over all cases so that every metric (and every slice) is a masked vector operation.

Built once per evaluation; slices are boolean masks over cases. This is what makes 2000 frames x 8
queries cheap: the polygon work (matching, union areas) is done once per case, everything else is
array arithmetic.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

import numpy as np

from qts.eval.cases import IGN, TP, Case

log = logging.getLogger(__name__)
EPS = 1e-9


class CaseTable:
    def __init__(
        self, cases: Sequence[Case], iou_thrs: Sequence[float], cover_thr: float, margin_px: float = 0.0
    ) -> None:
        """``margin_px``: every prediction box is grown outwards by this many px before coverage / spill are
        computed (matching, corner error, jitter keep the bare boxes); 0 = bare boxes, results unchanged."""
        self.margin_px = float(margin_px)
        self.cases = list(cases)
        self.iou_thrs = tuple(iou_thrs)
        self.primary = self.iou_thrs[0]
        self.cover_thr = cover_thr
        n = len(self.cases)
        self.n = n
        self.present = np.array([c.present for c in self.cases], dtype=bool)
        self.ambiguous = np.array([c.ambiguous for c in self.cases], dtype=bool)
        self.n_pred = np.array([c.n_pred for c in self.cases], dtype=np.int64)
        self.n_gt = np.array([len(c.gt_polys) for c in self.cases], dtype=np.int64)
        self.neg_kind = np.array(
            ["(positive)" if c.present else (c.neg_kind or "unspecified") for c in self.cases], dtype=object
        )
        self.pred_off = np.r_[0, np.cumsum(self.n_pred)].astype(np.int64)
        self.flat_case = np.repeat(np.arange(n), self.n_pred)

        def cat(get, dtype) -> np.ndarray:
            parts = [get(c) for c in self.cases if c.n_pred]
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype=dtype)

        self.scores = cat(lambda c: c.scores, np.float64)
        self.pred_h = cat(lambda c: c.pred_h, np.float64)
        self.corner_e = cat(lambda c: c.corner_e, np.float64)
        self.corner_f = cat(lambda c: c.corner_f, np.float64)
        self.status = {t: cat(lambda c, t=t: c.status[t], np.int8) for t in self.iou_thrs}

        # query-level score = highest non-ignored prediction score (0 when none)
        q = np.zeros(n)
        for i, c in enumerate(self.cases):
            if c.n_pred:
                q[i] = c.query_score(self.primary)
        self.qscore = q

        # union tables: index toff[i] + m  (m = number of kept predictions of case i)
        self.toff = np.r_[0, np.cumsum(self.n_pred + 1)][:-1].astype(np.int64)
        total = int((self.n_pred + 1).sum())
        self.t_cov = np.zeros(total)
        self.t_ge = np.zeros(total)
        self.t_area = np.zeros(total)
        self.t_out = np.zeros(total)
        self.t_ratio = np.zeros(total)
        self.t_has = np.zeros(total)
        # GT-level tables: index goff[j] + m for GT j of case gt_case[j]
        self.gt_case = np.repeat(np.arange(n), self.n_gt)
        self.gt_h = (
            np.concatenate([c.gt_h for c in self.cases if len(c.gt_polys)])
            if self.n_gt.sum()
            else np.zeros(0)
        )
        self.gt_kind = np.array([k for c in self.cases for k in c.gt_kind], dtype=object)
        self.gt_match_score = (
            np.concatenate([c.gt_match_score for c in self.cases if len(c.gt_polys)])
            if self.n_gt.sum()
            else np.zeros(0)
        )
        self.gt_corner_e = (
            np.concatenate([c.gt_corner_e for c in self.cases if len(c.gt_polys)])
            if self.n_gt.sum()
            else np.zeros(0)
        )
        gsize = np.repeat(self.n_pred + 1, self.n_gt)
        self.goff = np.r_[0, np.cumsum(gsize)][:-1].astype(np.int64)
        self.t_gcov = np.zeros(int(gsize.sum()))
        j = 0
        for i, c in enumerate(self.cases):
            n_g = len(c.gt_polys)
            if not c.n_pred and not n_g:
                continue
            gcov, area, out = c.state_arrays(self.margin_px)
            lo, hi = self.toff[i], self.toff[i] + c.n_pred + 1
            self.t_cov[lo:hi] = gcov.sum(axis=1)
            self.t_ge[lo:hi] = (gcov >= cover_thr - EPS).sum(axis=1)
            self.t_area[lo:hi] = area
            self.t_out[lo:hi] = out
            has = area > EPS
            self.t_has[lo:hi] = has
            self.t_ratio[lo:hi] = np.where(has, out / np.maximum(area, EPS), 0.0)
            for g in range(n_g):
                self.t_gcov[self.goff[j + g] : self.goff[j + g] + c.n_pred + 1] = gcov[:, g]
            j += n_g

    # ------------------------------------------------------------------ helpers
    def all(self) -> np.ndarray:
        return np.ones(self.n, dtype=bool)

    def positives(self, mask: np.ndarray) -> np.ndarray:
        return mask & self.present

    def m_at(self, tau: float) -> np.ndarray:
        """Per case: number of predictions with score >= tau."""
        ge = (self.scores >= tau).astype(np.int64)
        cs = np.r_[0, np.cumsum(ge)]
        return cs[self.pred_off[1:]] - cs[self.pred_off[:-1]]

    def pred_mask(self, mask: np.ndarray) -> np.ndarray:
        return mask[self.flat_case]

    # ------------------------------------------------------------------ instance level
    def instances(self, mask: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray, int]:
        """Scores / TP flags of the non-ignored predictions of the selected cases and their GT count."""
        sel = self.pred_mask(mask) & (self.status[thr] != IGN)
        return self.scores[sel], self.status[thr][sel] == TP, int(self.n_gt[mask].sum())

    # ------------------------------------------------------------------ coverage / spill
    def sweep(self, mask: np.ndarray, taus: np.ndarray) -> dict[str, np.ndarray]:
        n_t = len(taus)
        keys = ("cov_sum", "cov_ge", "area", "out", "area_pos", "out_pos", "ratio_sum", "ratio_n")
        res = {k: np.zeros(n_t) for k in keys}
        res["n_gt"] = np.full(n_t, float(self.n_gt[mask].sum()))
        pos = mask & self.present
        for j, t in enumerate(taus):
            idx = self.toff + self.m_at(float(t))
            res["cov_sum"][j] = self.t_cov[idx[mask]].sum()
            res["cov_ge"][j] = self.t_ge[idx[mask]].sum()
            res["area"][j] = self.t_area[idx[mask]].sum()
            res["out"][j] = self.t_out[idx[mask]].sum()
            res["area_pos"][j] = self.t_area[idx[pos]].sum()
            res["out_pos"][j] = self.t_out[idx[pos]].sum()
            res["ratio_sum"][j] = self.t_ratio[idx[mask]].sum()
            res["ratio_n"][j] = self.t_has[idx[mask]].sum()
        return res

    def gt_cov_at(self, tau: float) -> np.ndarray:
        """Per GT span: coverage by the union of the predictions with score >= tau."""
        if not len(self.gt_case):
            return np.zeros(0)
        m = self.m_at(tau)[self.gt_case]
        return self.t_gcov[self.goff + m]
