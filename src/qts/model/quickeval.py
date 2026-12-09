"""Small built-in scorer for training-time monitoring and the wiring (over-fitting) check.

The authoritative numbers come from ``qts.eval``; this module only needs shapely and gives the handful of
figures the training loop watches: instance P / R / F1 at a polygon IoU threshold, corner error of the
matched boxes in text heights, and how many near-miss negative queries fire.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from qts.io import detection_from_dict, read_index
from qts.types import Detection, QueryTarget, is_fuzzy_variant

log = logging.getLogger(__name__)

NEAR_MISS = ("substitute", "confusable", "swap", "insert", "delete")


def _poly(quad: np.ndarray) -> Polygon:
    p = Polygon(np.asarray(quad, dtype=np.float64))
    return p if p.is_valid else p.buffer(0)


def quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = _poly(a), _poly(b)
    if pa.is_empty or pb.is_empty:
        return 0.0
    inter = pa.intersection(pb).area
    union = pa.area + pb.area - inter
    return float(inter / union) if union > 0 else 0.0


def corner_error(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean distance of corresponding corners (reading order) divided by the text height of the GT."""
    gt = np.asarray(gt, np.float64)
    height = 0.5 * (np.linalg.norm(gt[3] - gt[0]) + np.linalg.norm(gt[2] - gt[1]))
    return float(np.linalg.norm(np.asarray(pred, np.float64) - gt, axis=1).mean() / max(height, 1e-6))


def match_query(dets: list[Detection], qt: QueryTarget, iou_thr: float) -> dict[str, Any]:
    """Greedy one-to-one matching, best score first. Detections sitting on an ignore span are dropped."""
    kept = []
    for d in dets:
        on_ignore = False
        pd = _poly(d.quad)
        for sp in qt.ignore_spans:
            if pd.area > 0 and pd.intersection(_poly(sp.quad)).area / pd.area > 0.5:
                on_ignore = True
                break
        if not on_ignore:
            kept.append(d)
    kept.sort(key=lambda d: -d.score)
    used: set[int] = set()
    tp, errs, ious = 0, [], []
    for d in kept:
        best, best_j = 0.0, -1
        for j, sp in enumerate(qt.spans):
            if j in used:
                continue
            v = quad_iou(d.quad, sp.quad)
            if v > best:
                best, best_j = v, j
        if best_j >= 0 and best >= iou_thr:
            used.add(best_j)
            tp += 1
            ious.append(best)
            errs.append(corner_error(d.quad, qt.spans[best_j].quad))
    return {"tp": tp, "fp": len(kept) - tp, "fn": len(qt.spans) - tp, "corner_err": errs, "iou": ious}


def quick_eval(
    root: Path, pred_path: Path, iou_thr: float = 0.5, score_thr: float = 0.5, limit: int | None = None, fuzzy_min_len: int = 0
) -> dict[str, float]:
    """Score a prediction JSONL against an eval-set directory at one score threshold.

    ``limit``: only the first ``limit`` items of the index are scored (the predictions were made with the same
    limit); without it every item of the index counts, and items without a prediction line count as missed.
    ``fuzzy_min_len`` > 0: negative queries that are a one-edit variant of that length or more are left out of
    precision / recall (fuzzy matching reports them on purpose); how many of them fired is returned as
    ``fuzzy_fired`` / ``fuzzy_queries``."""
    preds: dict[tuple[str, str], list[Detection]] = {}
    ms: dict[str, float] = {}
    with Path(pred_path).open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            preds[(d["image"], d["query"])] = [detection_from_dict(x) for x in d.get("dets", [])]
            ms[d["image"]] = ms.get(d["image"], 0.0) + float(d.get("ms") or 0.0)
    tp = fp = fn = 0
    errs: list[float] = []
    ious: list[float] = []
    near_total = near_fired = neg_total = neg_fired = pos_total = pos_fired = 0
    missing = fuzzy_total = fuzzy_fired = 0
    for n_item, item in enumerate(read_index(Path(root))):
        if limit is not None and n_item >= limit:
            break
        for qt in item.queries:
            key = (item.image, qt.text)
            if key not in preds:
                missing += 1
            dets = [d for d in preds.get(key, []) if d.score >= score_thr]
            if not qt.spans and is_fuzzy_variant(qt.text, qt.neg_kind, fuzzy_min_len):
                fuzzy_total += 1
                fuzzy_fired += int(len(dets) > 0)
                continue
            r = match_query(dets, qt, iou_thr)
            tp, fp, fn = tp + r["tp"], fp + r["fp"], fn + r["fn"]
            errs += r["corner_err"]
            ious += r["iou"]
            if not qt.spans and not qt.ignore_spans:
                neg_total += 1
                neg_fired += int(r["fp"] > 0)
                if qt.neg_kind in NEAR_MISS:
                    near_total += 1
                    near_fired += int(r["fp"] > 0)
            elif qt.spans:
                pos_total += 1
                pos_fired += int(r["tp"] > 0)
    if missing:
        log.warning("%d (image, query) pairs of %s have no prediction line", missing, root)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "precision": prec,
        "recall": rec,
        "fuzzy_queries": float(fuzzy_total),
        "fuzzy_fired": float(fuzzy_fired),
        "f1": 2 * prec * rec / max(prec + rec, 1e-9),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "corner_err_mean": float(np.mean(errs)) if errs else float("nan"),
        "corner_err_p90": float(np.percentile(errs, 90)) if errs else float("nan"),
        "iou_mean": float(np.mean(ious)) if ious else float("nan"),
        "near_miss_queries": float(near_total),
        "near_miss_fired": float(near_fired),
        "neg_queries": float(neg_total),
        "neg_fired": float(neg_fired),
        "pos_queries": float(pos_total),
        "pos_query_recall": pos_fired / max(pos_total, 1),
        "ms_per_frame": float(np.mean(list(ms.values()))) if ms else float("nan"),
    }
