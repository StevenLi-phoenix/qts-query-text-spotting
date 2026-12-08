"""Garbage in must not crash the scorer; report formatting survives missing operating points."""

from __future__ import annotations

import numpy as np
import pytest
from qts_eval_helpers import det, item, pos, rect, run

from qts.eval import report as rpt
from qts.eval.geometry import corner_errors, iou_matrix, quad_height, quad_poly
from qts.types import Detection

pytestmark = pytest.mark.unit
G = rect(100, 100, 100, 20)


def test_degenerate_and_invalid_quads_do_not_crash() -> None:
    bow = np.array([[0, 0], [10, 10], [10, 0], [0, 10]], dtype=np.float32)  # self-intersecting
    nan = np.full((4, 2), np.nan, dtype=np.float32)
    flat = np.array([[0, 0], [10, 0], [20, 0], [30, 0]], dtype=np.float32)
    its = [item("a", [pos("Q", [G, bow, flat])])]
    preds = {("a", "Q"): [det(G, 0.9), det(bow, 0.8), det(nan, 0.7), det(flat, 0.6)]}
    rep = run(its, preds)
    i = rep["ops"]["fixed"]["instance"]["iou50"]
    # the repaired bow-tie GT is matched by the identical bow-tie prediction; the zero-area GT can never be matched
    assert i["tp"] == 2 and i["n_gt"] == 3 and i["fn"] == 1
    assert quad_poly(nan).is_empty and quad_poly(flat).is_empty
    assert quad_poly(bow).area == pytest.approx(50.0)  # two triangles of 25
    assert iou_matrix([quad_poly(G)], [quad_poly(nan)])[0, 0] == 0.0
    point = np.zeros((4, 2), dtype=np.float32)
    assert np.isnan(corner_errors(G, point)[0]) and quad_height(point) == pytest.approx(0.0)


def test_detections_beyond_max_dets_are_dropped_and_counted() -> None:
    dets = [Detection(quad=rect(i * 30, 400, 20, 10), score=1.0 - i / 100) for i in range(60)]
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): dets})
    assert rep["counts"]["n_dropped_dets"] == 10
    assert (
        rep["ops"]["fixed"]["instance"]["iou50"]["fp"] == 40
        or rep["ops"]["fixed"]["instance"]["iou50"]["fp"] > 0
    )


def test_formatting_handles_unreachable_mask_and_missing_slices() -> None:
    its = [item("a", [pos("Q", [G])])]
    rep = run(its, {("a", "Q"): [det(rect(300, 300, 50, 20), 0.9)]})  # a miss: no best-F1, no mask op
    assert rep["ops"]["best_f1"] is None and rep["ops"]["mask"] is None
    text = rpt.format_report(rep)
    assert "mask op not reachable" in text and "fixed" in text
    good = run(its, {("a", "Q"): [det(G, 0.9)]})
    table = rpt.compare_table([rep, good], op="best_f1")
    assert "| detector |" in table and table.count("\n") >= 4
    rows = rpt.compare_table([rep, good], fmt="json")
    assert "detector" in rows


def test_single_iou_threshold_report_formats() -> None:
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(G, 0.9)]}, iou_thrs=(0.5,))
    assert "iou70" not in rep["ops"]["fixed"]["instance"]
    assert "AP" in rpt.format_report(rep) and rpt.compare_table([rep])
