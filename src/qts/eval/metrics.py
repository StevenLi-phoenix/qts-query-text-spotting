"""Scorer: eval set + prediction JSONL -> machine-readable report (``schema: qts-eval/2``).

Metric definitions (see also ``docs`` in ``qts.eval.report`` / the CLI ``--help``):

* **case** = one (image, query) pair. Predictions with ``score >= tau`` are "kept".
* **instance level** (all queries pooled, micro): greedy IoU matching (``cases.py``), reported at
  IoU >= 0.5 and >= 0.7. P / R / F1 at a threshold; AP = all-point interpolated area under the PR curve over
  the score-sorted predictions (ignored predictions removed, ties handled per distinct score).
  ``instance_pos`` restricts the same numbers to positive queries.
* **coverage** per GT span = area(GT & union of the kept predictions of that query) / area(GT);
  mean over GT spans and the share of GT with coverage >= ``cover_thr``.
  With ``margin_px`` > 0 every kept box is grown outwards by that many px first (``geometry.grow_quad``); this
  is the deployed mask (``qts.track`` safety margin) and changes coverage / spill only.
* **spill** = share of the kept predictions' union area that lies outside every GT span / ignore span /
  ignore region of that query (micro over all cases; ``ratio_pos`` over positive queries only).
* **corner error** of matched predictions (IoU >= 0.5): mean distance of corresponding corners (reading
  order) / GT text height, per box; mean and P90 over boxes. ``flip`` allows the 180-degree-rotated
  correspondence (min of the two) and ``flip_frac`` is the share of boxes where that is strictly better.
* **jitter**: see ``tracking.jitter``.
* **query level**: a case is positive when it has GT spans; its score is the highest non-ignored
  prediction score (0 without prediction); negatives that only have ignore spans are left out.
* **operating points**: ``fixed`` (``--thr``), ``best_f1`` (instance F1 at IoU 0.5 maximal, highest such
  score on ties) and ``mask`` (highest grid threshold at which >= ``mask_frac`` of the GT spans reach
  coverage >= ``cover_thr``).
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from qts.eval.cases import FP, TP, BuildStats, Case, build_cases
from qts.eval.predictions import PredLine, read_predictions
from qts.eval.table import CaseTable
from qts.eval.tracking import idf1, jitter, summarize
from qts.io import EvalItem, read_index

log = logging.getLogger(__name__)
SCHEMA = "qts-eval/2"
EPS = 1e-9


@dataclass
class ScoreConfig:
    iou_thrs: tuple[float, ...] = (0.5, 0.7)
    tau: float = 0.5  # fixed operating threshold
    cover_thr: float = 0.9
    mask_frac: float = 0.99
    height_bins: tuple[float, ...] = (8.0, 12.0, 16.0, 20.0, 28.0, 40.0)
    group_by: tuple[str, ...] = ()  # "meta:<key>" | "height" | "kind"
    only_queries: tuple[str, ...] = ()
    only_predicted_queries: bool = False
    grid_points: int = 101
    curve_points: int = 21
    max_dets: int = 50
    tracking: bool = True
    jitter_gap: int = 1  # largest frame distance of a jitter pair (1 = strictly consecutive frames)
    limit: int | None = None  # only the first N items of the index (a prediction made with ``--limit N``)
    # fuzzy matching: negative queries that are a one-edit variant (qts.types.FUZZY_KINDS) with at least this many
    # inked characters are left out (reporting them is wanted, see docs/DESIGN.md section 1); 0 = they are negatives
    fuzzy_min_len: int = 0
    # deployment margin: every kept detection is grown outwards by this many px before coverage / spill are computed
    # (qts.track PostConfig.margin_px, 1 px at 720p); matching / IoU / corner error / jitter stay on the bare boxes
    margin_px: float = 0.0
    # more margins whose coverage / spill at the fixed threshold are listed under ``report["margins"]``
    extra_margins: tuple[float, ...] = ()
    name: str = ""

    @property
    def primary(self) -> float:
        return self.iou_thrs[0]


def iou_key(thr: float) -> str:
    return f"iou{int(round(thr * 100))}"


# ---------------------------------------------------------------------------------------- PR curves
@dataclass
class PRCurve:
    tau: np.ndarray  # distinct scores, descending
    tp: np.ndarray
    fp: np.ndarray
    n_gt: int
    sorted_scores: np.ndarray = field(default_factory=lambda: np.zeros(0))
    ctp: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cfp: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def counts_at(self, tau: float) -> tuple[int, int]:
        k = int(np.searchsorted(-self.sorted_scores, -tau, side="right"))
        if k == 0:
            return 0, 0
        return int(self.ctp[k - 1]), int(self.cfp[k - 1])

    @property
    def precision(self) -> np.ndarray:
        d = self.tp + self.fp
        return np.where(d > 0, self.tp / np.maximum(d, 1), 1.0)

    @property
    def recall(self) -> np.ndarray:
        return self.tp / self.n_gt if self.n_gt else np.zeros_like(self.tp, dtype=float)

    def ap(self) -> float | None:
        if self.n_gt == 0:
            return None
        if len(self.tau) == 0:
            return 0.0
        r = np.r_[0.0, self.recall]
        p = np.r_[self.precision[0], self.precision]
        env = np.maximum.accumulate(p[::-1])[::-1]
        return float(np.sum((r[1:] - r[:-1]) * env[1:]))

    def best_f1(self) -> tuple[float | None, float | None]:
        """(tau, f1) maximising F1; the highest score wins ties."""
        if len(self.tau) == 0 or self.n_gt == 0:
            return None, None
        f1 = 2 * self.tp / np.maximum(2 * self.tp + self.fp + (self.n_gt - self.tp), 1)
        k = int(np.argmax(f1))
        if f1[k] <= 0:
            return None, 0.0
        return float(self.tau[k]), float(f1[k])


def pr_curve(scores: np.ndarray, is_tp: np.ndarray, n_gt: int) -> PRCurve:
    if len(scores) == 0:
        return PRCurve(np.zeros(0), np.zeros(0), np.zeros(0), n_gt)
    order = np.lexsort((np.arange(len(scores)), -scores))
    s, t = scores[order], is_tp[order].astype(bool)
    ctp, cfp = np.cumsum(t), np.cumsum(~t)
    last = np.r_[s[1:] != s[:-1], True]
    return PRCurve(s[last], ctp[last].astype(float), cfp[last].astype(float), n_gt, s, ctp, cfp)


def prf(tp: float, fp: float, n_gt: int, n_pred_kept: int | None = None) -> dict[str, Any]:
    fn = n_gt - tp
    p = tp / (tp + fp) if (tp + fp) > 0 else None
    r = tp / n_gt if n_gt > 0 else None
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "n_gt": int(n_gt),
        "precision": p,
        "recall": r,
        "f1": f1,
    }


# ---------------------------------------------------------------------------------------- coverage / spill
def cover_block(sw: dict[str, np.ndarray], j: int, cover_thr: float) -> tuple[dict, dict]:
    n_gt = float(sw["n_gt"][j])
    cov = {
        "n_gt": int(n_gt),
        "thr": cover_thr,
        "mean": (sw["cov_sum"][j] / n_gt) if n_gt else None,
        "frac_ge": (sw["cov_ge"][j] / n_gt) if n_gt else None,
    }
    a, o = float(sw["area"][j]), float(sw["out"][j])
    ap_, op_ = float(sw["area_pos"][j]), float(sw["out_pos"][j])
    spill = {
        "ratio": (o / a) if a > EPS else None,
        "ratio_pos": (op_ / ap_) if ap_ > EPS else None,
        "case_mean": (sw["ratio_sum"][j] / sw["ratio_n"][j]) if sw["ratio_n"][j] > 0 else None,
        "pred_area": a,
        "out_area": o,
    }
    return cov, spill


# ---------------------------------------------------------------------------------------- corner error
def corner_block(tb: CaseTable, mask: np.ndarray, tau: float) -> dict[str, Any]:
    sel = tb.pred_mask(mask) & (tb.status[tb.primary] == TP) & (tb.scores >= tau)
    e, ef = tb.corner_e[sel], tb.corner_f[sel]
    out: dict[str, Any] = {"strict": summarize(e, "corner"), "flip": summarize(ef, "corner_flip")}
    ok = np.isfinite(e) & np.isfinite(ef)
    out["flip_frac"] = float((ef[ok] < e[ok] - 1e-9).mean()) if ok.any() else None
    return out


# ---------------------------------------------------------------------------------------- query level
def query_block(tb: CaseTable, mask: np.ndarray, tau: float) -> dict[str, Any]:
    use = mask & ~tb.ambiguous
    if not use.any():
        return {"n_cases": 0}
    sc, pos = tb.qscore[use], tb.present[use]
    hit = sc >= tau if tau > 0 else np.ones(len(sc), dtype=bool)
    tp, fp = int((hit & pos).sum()), int((hit & ~pos).sum())
    fn, tn = int((~hit & pos).sum()), int((~hit & ~pos).sum())
    out: dict[str, Any] = {
        "n_cases": int(use.sum()),
        "n_pos": int(pos.sum()),
        "n_neg": int((~pos).sum()),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "fpr": fp / (fp + tn) if fp + tn else None,
    }
    kinds = tb.neg_kind[use]
    by: dict[str, dict[str, Any]] = {}
    for k in sorted({str(x) for x in kinds[~pos]}):
        sel = (kinds == k) & ~pos
        n, nfp = int(sel.sum()), int((hit & sel).sum())
        by[k] = {"n": n, "fp": nfp, "fpr": nfp / n}
    out["neg_by_kind"] = by
    return out


def query_curve(tb: CaseTable, mask: np.ndarray) -> PRCurve:
    use = mask & ~tb.ambiguous
    pos = tb.present[use]
    return pr_curve(tb.qscore[use], pos, int(pos.sum()))


# ---------------------------------------------------------------------------------------- one operating point
def op_block(tb: CaseTable, mask: np.ndarray, tau: float, cfg: ScoreConfig) -> dict[str, Any]:
    out: dict[str, Any] = {"tau": tau, "instance": {}, "instance_pos": {}}
    for thr in cfg.iou_thrs:
        for key, m in (("instance", mask), ("instance_pos", mask & tb.present)):
            sc, tp, n_gt = tb.instances(m, thr)
            kept = sc >= tau
            out[key][iou_key(thr)] = prf(int((tp & kept).sum()), int((~tp & kept).sum()), n_gt)
    sw = tb.sweep(mask, np.array([tau]))
    out["coverage"], out["spill"] = cover_block(sw, 0, cfg.cover_thr)
    out["corner_err"] = corner_block(tb, mask, tau)
    out["query"] = query_block(tb, mask, tau)
    if cfg.tracking:
        sub = [tb.cases[i] for i in np.flatnonzero(mask) if tb.cases[i].clip]
        out["tracking"] = idf1(sub, tau, cfg.primary)
        out["tracking"]["jitter"] = jitter(sub, tau, cfg.primary, cfg.jitter_gap)
    return out


# ---------------------------------------------------------------------------------------- GT-attribute slices
def _height_labels(h: np.ndarray, bins: Sequence[float]) -> np.ndarray:
    edges = [0.0, *bins, float("inf")]
    names = [
        f"[{lo:g},{hi:g})" if np.isfinite(hi) else f"[{lo:g},inf)" for lo, hi in zip(edges[:-1], edges[1:])
    ]
    idx = np.clip(np.digitize(h, edges[1:-1]), 0, len(names) - 1)
    lab = np.array(names, dtype=object)[idx]
    lab[~np.isfinite(h)] = "[nan]"
    return lab


def gt_slices(
    tb: CaseTable, mask: np.ndarray, taus: dict[str, float | None], cfg: ScoreConfig, key: str
) -> dict[str, Any]:
    """Slices by a GT attribute (``height`` bins or instance ``kind``): GT-centric numbers per op."""
    out: dict[str, Any] = {}
    gmask = mask[tb.gt_case] if len(tb.gt_case) else np.zeros(0, dtype=bool)
    labels = _height_labels(tb.gt_h, cfg.height_bins) if key == "height" else tb.gt_kind
    for opname, tau in taus.items():
        if tau is None:
            continue
        cov = tb.gt_cov_at(tau)
        hit = tb.gt_match_score >= tau
        fp_sel = tb.pred_mask(mask) & (tb.status[tb.primary] == FP) & (tb.scores >= tau)
        fp_lab = _height_labels(tb.pred_h[fp_sel], cfg.height_bins) if key == "height" else None
        res: dict[str, Any] = {}
        for name in sorted({str(x) for x in labels[gmask]}):
            sel = gmask & (labels == name)
            n = int(sel.sum())
            tp = int(hit[sel].sum())
            row: dict[str, Any] = {
                "n_gt": n,
                "recall": tp / n if n else None,
                "cov_mean": float(cov[sel].mean()) if n else None,
                "cov_frac_ge": float((cov[sel] >= cfg.cover_thr - EPS).mean()) if n else None,
                "corner_err_mean": (
                    float(np.nanmean(tb.gt_corner_e[sel & hit])) if (sel & hit).any() else None
                ),
            }
            if fp_lab is not None:
                nfp = int((fp_lab == name).sum())
                row["fp"] = nfp
                row["precision"] = tp / (tp + nfp) if tp + nfp else None
            res[name] = row
        if fp_lab is not None:  # heights that only occur among false positives
            for name in sorted({str(x) for x in fp_lab} - set(res)):
                res[name] = {
                    "n_gt": 0,
                    "recall": None,
                    "cov_mean": None,
                    "cov_frac_ge": None,
                    "corner_err_mean": None,
                    "fp": int((fp_lab == name).sum()),
                    "precision": 0.0,
                }
        out[opname] = dict(sorted(res.items()))
    return out


# ---------------------------------------------------------------------------------------- a full block of metrics
def curve_block(tb: CaseTable, mask: np.ndarray, cfg: ScoreConfig) -> dict[str, Any]:
    """Threshold-independent numbers: AP, best-F1 per IoU, query AP."""
    out: dict[str, Any] = {}
    for suffix, m in (("", mask), ("_pos", mask & tb.present)):
        for thr in cfg.iou_thrs:
            sc, tp, n_gt = tb.instances(m, thr)
            cv = pr_curve(sc, tp, n_gt)
            t, f1 = cv.best_f1()
            out[iou_key(thr) + suffix] = {"ap": cv.ap(), "best_f1": f1, "best_f1_tau": t}
    q = query_curve(tb, mask)
    t, f1 = q.best_f1()
    out["query"] = {"ap": q.ap(), "best_f1": f1, "best_f1_tau": t}
    return out


def score_grid(tb: CaseTable, n: int) -> np.ndarray:
    sc = tb.scores if len(tb.scores) else np.zeros(1)
    lo, hi = min(0.0, float(sc.min())), max(1.0, float(sc.max()))
    return np.round(np.linspace(lo, hi, n), 6)


def pick_ops(tb: CaseTable, cfg: ScoreConfig) -> tuple[dict[str, float | None], dict[str, Any]]:
    """Global operating thresholds: fixed / best_f1 / mask, and the coverage-vs-threshold sweep."""
    mask = tb.all()
    sc, tp, n_gt = tb.instances(mask, cfg.primary)
    best_tau, _ = pr_curve(sc, tp, n_gt).best_f1()
    grid = score_grid(tb, cfg.grid_points)
    sw = tb.sweep(mask, grid)
    n_g = float(sw["n_gt"][0])
    mask_tau: float | None = None
    max_frac: float | None = None
    if n_g > 0:
        frac = sw["cov_ge"] / n_g
        max_frac = float(frac.max())
        ok = np.where(frac >= cfg.mask_frac - EPS)[0]
        if len(ok):
            mask_tau = float(grid[ok.max()])
    taus = {"fixed": cfg.tau, "best_f1": best_tau, "mask": mask_tau}
    return taus, {"grid": grid, "sweep": sw, "mask_max_frac": max_frac}


def metrics_block(
    tb: CaseTable, mask: np.ndarray, taus: dict[str, float | None], cfg: ScoreConfig
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n_cases": int(mask.sum()),
        "n_pos_cases": int((mask & tb.present).sum()),
        "n_gt": int(tb.n_gt[mask].sum()),
        "ap": curve_block(tb, mask, cfg),
        "ops": {},
    }
    for name, tau in taus.items():
        out["ops"][name] = op_block(tb, mask, tau, cfg) if tau is not None else None
    return out


def curve_points(tb: CaseTable, grid: np.ndarray, sw: dict[str, np.ndarray], cfg: ScoreConfig) -> list[dict]:
    """Coarse threshold sweep for plotting: instance P/R/F1 (primary IoU), coverage, spill."""
    idx = np.unique(np.round(np.linspace(0, len(grid) - 1, cfg.curve_points)).astype(int))
    sc, tp, n_gt = tb.instances(tb.all(), cfg.primary)
    cv = pr_curve(sc, tp, n_gt)
    rows = []
    for j in idx:
        tau = float(grid[j])
        t, f1 = cv.counts_at(tau)
        cov, spill = cover_block(sw, int(j), cfg.cover_thr)
        pr = prf(t, f1, n_gt)
        rows.append(
            {
                "tau": tau,
                "precision": pr["precision"],
                "recall": pr["recall"],
                "f1": pr["f1"],
                "cov_mean": cov["mean"],
                "cov_frac_ge": cov["frac_ge"],
                "spill": spill["ratio"],
            }
        )
    return rows


def margin_key(m: float) -> str:
    return f"{m:g}"


def margins_block(cases: list[Case], tb: CaseTable, cfg: ScoreConfig) -> dict[str, Any]:
    """Coverage / spill at the fixed threshold with the boxes grown by each of ``cfg.extra_margins`` px."""
    out: dict[str, Any] = {}
    for m in dict.fromkeys(cfg.extra_margins):
        t = tb if m == tb.margin_px else CaseTable(cases, cfg.iou_thrs, cfg.cover_thr, m)
        cov, spill = cover_block(t.sweep(t.all(), np.array([cfg.tau])), 0, cfg.cover_thr)
        out[margin_key(m)] = {"margin_px": m, "coverage": cov, "spill": spill}
    return out


# ---------------------------------------------------------------------------------------- speed
def speed_block(lines: Sequence[PredLine], images: set[str]) -> dict[str, Any]:
    per_img: dict[str, float] = {}
    n_line_ms = 0
    for ln in lines:
        if ln.ms is None or ln.image not in images:
            continue
        per_img[ln.image] = per_img.get(ln.image, 0.0) + float(ln.ms)
        n_line_ms += 1
    if not per_img:
        return {"n_frames": 0, "ms_per_frame_mean": None, "ms_per_frame_p50": None, "ms_per_frame_p95": None}
    v = np.array(list(per_img.values()))
    return {
        "n_frames": len(v),
        "ms_per_frame_mean": float(v.mean()),
        "ms_per_frame_p50": float(np.percentile(v, 50)),
        "ms_per_frame_p95": float(np.percentile(v, 95)),
        "ms_per_line_mean": float(v.sum() / max(n_line_ms, 1)),
    }


# ---------------------------------------------------------------------------------------- slices by meta etc.
def case_group_labels(tb: CaseTable, spec: str) -> list[list[str]]:
    """Group labels of every case; list-valued meta entries (tags) put a case into several groups."""
    if spec.startswith("meta:"):
        k = spec[5:]
        out: list[list[str]] = []
        for c in tb.cases:
            v = c.meta.get(k, "(none)") if c.meta else "(none)"
            out.append([str(x) for x in v] if isinstance(v, (list, tuple)) and v else [str(v)])
        return out
    if spec == "neg_kind":
        return [[str(x)] for x in tb.neg_kind]
    raise ValueError(f"unsupported grouping {spec!r} (use meta:<key>, neg_kind, height or kind)")


def slices_block(tb: CaseTable, taus: dict[str, float | None], cfg: ScoreConfig) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for spec in cfg.group_by:
        if spec in ("height", "kind"):
            out[spec] = gt_slices(tb, tb.all(), taus, cfg, spec)
        else:
            labels = case_group_labels(tb, spec)
            names = sorted({g for gs in labels for g in gs})
            out[spec] = {
                g: metrics_block(tb, np.array([g in gs for gs in labels], dtype=bool), taus, cfg)
                for g in names
            }
    return out


# ---------------------------------------------------------------------------------------- entry points
def score_cases(
    cases: list[Case], cfg: ScoreConfig, stats: BuildStats | None = None, lines: Sequence[PredLine] = ()
) -> dict[str, Any]:
    t0 = time.time()
    tb = CaseTable(cases, cfg.iou_thrs, cfg.cover_thr, cfg.margin_px)
    log.info("case table built in %.1fs", time.time() - t0)
    taus, info = pick_ops(tb, cfg)
    report: dict[str, Any] = {
        "schema": SCHEMA,
        "name": cfg.name,
        "params": {
            "iou_thrs": list(cfg.iou_thrs),
            "tau": cfg.tau,
            "cover_thr": cfg.cover_thr,
            "mask_frac": cfg.mask_frac,
            "height_bins": list(cfg.height_bins),
            "group_by": list(cfg.group_by),
            "max_dets": cfg.max_dets,
            "limit": cfg.limit,
            "fuzzy_min_len": cfg.fuzzy_min_len,
            "margin_px": cfg.margin_px,
            "extra_margins": list(cfg.extra_margins),
        },
        "counts": {
            "n_items": stats.n_items if stats else None,
            "n_cases": len(cases),
            "n_missing_lines": stats.n_missing_lines if stats else None,
            "n_fuzzy_queries": stats.n_fuzzy_queries if stats else None,
            "n_extra_lines": stats.n_extra_lines if stats else None,
            "n_dropped_dets": stats.n_dropped_dets if stats else None,
            "n_ambiguous_cases": int(tb.ambiguous.sum()),
        },
        "mask_max_frac": info["mask_max_frac"],
    }
    report.update(metrics_block(tb, tb.all(), taus, cfg))
    report["margins"] = margins_block(cases, tb, cfg)
    report["curve"] = curve_points(tb, info["grid"], info["sweep"], cfg)
    report["slices"] = slices_block(tb, taus, cfg)
    report["speed"] = speed_block(list(lines), {c.image for c in cases})
    report["score_seconds"] = round(time.time() - t0, 2)
    return report


def score(eval_root: Path, pred_path: Path, cfg: ScoreConfig | None = None) -> dict[str, Any]:
    """Score ``pred_path`` against the eval set at ``eval_root``."""
    cfg = cfg or ScoreConfig()
    t0 = time.time()
    items: list[EvalItem] = list(read_index(eval_root))
    if cfg.limit is not None:
        items = items[: cfg.limit]
    preds = read_predictions(pred_path)
    cases, stats = build_cases(
        items, preds, cfg.iou_thrs, cfg.only_queries or None, cfg.only_predicted_queries, cfg.max_dets, cfg.fuzzy_min_len
    )
    log.info("built %d cases from %d items in %.1fs", len(cases), len(items), time.time() - t0)
    report = score_cases(cases, cfg, stats, list(preds.values()))
    report["eval_root"] = str(eval_root)
    report["pred"] = str(pred_path)
    if not cfg.name:
        report["name"] = pred_path.stem
    log.info("scored in %.1fs", time.time() - t0)
    return report
