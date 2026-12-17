"""Hand-computed numbers pin every metric of the scorer."""

from __future__ import annotations

import numpy as np
import pytest
from qts_eval_helpers import det, item, neg, pos, rect, rot, run

from qts.types import Detection

pytestmark = pytest.mark.unit

G = rect(100, 100, 100, 20)  # 100 x 20 reference box


def op(rep: dict, name: str = "fixed") -> dict:
    return rep["ops"][name]


def inst(rep: dict, iou: str = "iou50", name: str = "fixed") -> dict:
    return rep["ops"][name]["instance"][iou]


def test_perfect_hit() -> None:
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(G, 0.9)]})
    for k in ("iou50", "iou70"):
        assert (inst(rep, k)["tp"], inst(rep, k)["fp"], inst(rep, k)["fn"]) == (1, 0, 0)
        assert inst(rep, k)["f1"] == pytest.approx(1.0)
        assert rep["ap"][k]["ap"] == pytest.approx(1.0)
    assert op(rep)["coverage"]["mean"] == pytest.approx(1.0)
    assert op(rep)["coverage"]["frac_ge"] == pytest.approx(1.0)
    assert op(rep)["spill"]["ratio"] == pytest.approx(0.0)
    assert op(rep)["corner_err"]["strict"]["mean"] == pytest.approx(0.0)


def test_offset_iou_coverage_spill_corner() -> None:
    # shift 25 px: inter 75*20=1500, union 2500 -> IoU 0.6 (hit at .5, miss at .7)
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(rect(125, 100, 100, 20))]})
    assert (inst(rep)["tp"], inst(rep)["fp"]) == (1, 0)
    assert (inst(rep, "iou70")["tp"], inst(rep, "iou70")["fp"], inst(rep, "iou70")["fn"]) == (0, 1, 1)
    assert op(rep)["coverage"]["mean"] == pytest.approx(0.75)
    assert op(rep)["coverage"]["frac_ge"] == pytest.approx(0.0)
    assert op(rep)["spill"]["ratio"] == pytest.approx(0.25)
    # four corners all 25 px off, text height 20 -> 1.25 of a text height
    assert op(rep)["corner_err"]["strict"]["mean"] == pytest.approx(1.25)
    assert op(rep)["corner_err"]["strict"]["p90"] == pytest.approx(1.25)
    # shift 40: IoU 1200/2800 = 0.43 -> miss at both thresholds, nothing matched -> no corner stats
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(rect(140, 100, 100, 20))]})
    assert (inst(rep)["tp"], inst(rep)["fp"], inst(rep)["fn"]) == (0, 1, 1)
    assert op(rep)["coverage"]["mean"] == pytest.approx(0.6)
    assert op(rep)["spill"]["ratio"] == pytest.approx(0.4)
    assert op(rep)["corner_err"]["strict"]["n"] == 0


def test_extra_and_missing_detections_ap_and_best_f1() -> None:
    g1, g2, far = rect(100, 100, 100, 20), rect(100, 200, 100, 20), rect(500, 500, 100, 20)
    rep = run([item("a", [pos("Q", [g1, g2])])], {("a", "Q"): [det(g1, 0.9), det(far, 0.8), det(g2, 0.7)]})
    # PR points (R, P): (.5, 1) (.5, .5) (1, 2/3) -> AP = .5*1 + .5*(2/3)
    assert rep["ap"]["iou50"]["ap"] == pytest.approx(0.5 + 0.5 * 2 / 3)
    assert (inst(rep)["tp"], inst(rep)["fp"], inst(rep)["fn"]) == (2, 1, 0)
    assert inst(rep)["precision"] == pytest.approx(2 / 3)
    assert inst(rep)["recall"] == pytest.approx(1.0)
    # F1 by threshold: .9 -> 2/3, .8 -> .5, .7 -> .8
    assert rep["ap"]["iou50"]["best_f1_tau"] == pytest.approx(0.7)
    assert rep["ap"]["iou50"]["best_f1"] == pytest.approx(0.8)
    assert op(rep, "best_f1")["tau"] == pytest.approx(0.7)
    # a detector that only finds one of two GT
    rep = run([item("a", [pos("Q", [g1, g2])])], {("a", "Q"): [det(g1, 0.9)]})
    assert inst(rep)["recall"] == pytest.approx(0.5)
    assert op(rep)["coverage"]["mean"] == pytest.approx(0.5)
    assert op(rep)["coverage"]["frac_ge"] == pytest.approx(0.5)
    # duplicate on an already matched GT is a false positive
    rep = run([item("a", [pos("Q", [g1])])], {("a", "Q"): [det(g1, 0.9), det(g1, 0.8)]})
    assert (inst(rep)["tp"], inst(rep)["fp"]) == (1, 1)


def test_ignore_spans_and_regions_are_neither_right_nor_wrong() -> None:
    ign = rect(300, 100, 100, 20)
    region = rect(0, 400, 200, 100)
    inside = rect(10, 410, 80, 20)  # 100 % inside the ignore region
    half = rect(150, 410, 100, 20)  # 50 px of 100 inside -> still ignored (>= 50 %)
    mostly_out = rect(170, 410, 100, 20)  # 30 % inside -> false positive
    it = item("a", [pos("Q", [G], ignore=[ign])], ignore=[region])
    rep = run(
        [it],
        {("a", "Q"): [det(G, 0.9), det(ign, 0.8), det(inside, 0.7), det(half, 0.6), det(mostly_out, 0.5)]},
    )
    assert (inst(rep)["tp"], inst(rep)["fp"], inst(rep)["fn"], inst(rep)["n_gt"]) == (1, 1, 0, 1)
    # the ignore span itself is not in the recall denominator: missing it costs nothing
    rep = run([it], {("a", "Q"): [det(G, 0.9)]})
    assert inst(rep)["recall"] == pytest.approx(1.0)
    # a negative query that only has ignore spans is ambiguous: left out of the query-level numbers
    it2 = item("b", [neg("N", "substitute", ignore=[ign]), neg("M", "swap")])
    rep = run([it2], {("b", "N"): [det(ign, 0.9)]})
    assert op(rep)["query"]["n_cases"] == 1
    assert rep["counts"]["n_ambiguous_cases"] == 1
    assert inst(rep)["fp"] == 0


def test_negative_queries_by_kind_and_query_ap() -> None:
    it = item("a", [pos("Q", [G]), neg("N1", "substitute"), neg("N2", "swap"), neg("N3", "swap")])
    preds = {
        ("a", "Q"): [det(G, 0.9)],
        ("a", "N1"): [det(rect(500, 500, 50, 20), 0.8)],
        ("a", "N3"): [det(rect(500, 500, 50, 20), 0.3)],
    }
    rep = run([it], preds)
    q = op(rep)["query"]
    assert (q["tp"], q["fp"], q["fn"], q["tn"]) == (1, 1, 0, 2)
    assert q["neg_by_kind"]["substitute"] == {"n": 1, "fp": 1, "fpr": 1.0}
    assert q["neg_by_kind"]["swap"]["n"] == 2 and q["neg_by_kind"]["swap"]["fpr"] == 0.0  # N3 is below tau
    assert inst(rep)["fp"] == 1  # N1's box is also an instance-level false positive
    assert rep["ap"]["query"]["ap"] == pytest.approx(1.0)  # positive ranks first
    # positive ranked below a negative: AP = 1/2
    preds[("a", "Q")] = [det(G, 0.6)]
    rep = run([it], preds)
    assert rep["ap"]["query"]["ap"] == pytest.approx(0.5)


def test_rotated_boxes_use_true_polygon_iou() -> None:
    gt = rot(rect(100, 100, 100, 20), 30)
    rep = run([item("a", [pos("Q", [gt])])], {("a", "Q"): [det(gt, 0.9)]})
    assert inst(rep, "iou70")["tp"] == 1 and op(rep)["spill"]["ratio"] == pytest.approx(0.0, abs=1e-6)
    # a square against itself turned by 45 degrees: octagon, IoU = (2(sqrt2-1)) / (2 - 2(sqrt2-1)) = 0.7071
    sq = rect(50, 50, 10, 10)
    rep = run([item("a", [pos("Q", [sq])])], {("a", "Q"): [det(rot(sq, 45), 0.9)]})
    assert inst(rep, "iou70")["tp"] == 1  # 0.7071 >= 0.7
    rep = run([item("a", [pos("Q", [sq])])], {("a", "Q"): [det(rot(sq, 45), 0.9)]}, iou_thrs=(0.5, 0.72))
    assert inst(rep, "iou72")["tp"] == 0
    # corner distance = 2 r sin(22.5 deg) with r = 5 sqrt2, over the text height 10
    assert op(rep)["corner_err"]["strict"]["mean"] == pytest.approx(
        2 * 5 * np.sqrt(2) * np.sin(np.deg2rad(22.5)) / 10, abs=1e-3
    )


def test_general_perspective_quad() -> None:
    trap = np.array([[0, 0], [100, 0], [90, 20], [10, 20]], dtype=np.float32)  # area 1800
    rep = run([item("a", [pos("Q", [trap])])], {("a", "Q"): [det(trap, 0.9)]})
    assert inst(rep, "iou70")["tp"] == 1
    # bounding rectangle (area 2000) around the trapezoid: IoU 0.9, coverage 1, spill 0.1
    rep = run([item("a", [pos("Q", [trap])])], {("a", "Q"): [det(rect(0, 0, 100, 20), 0.9)]})
    assert inst(rep, "iou70")["tp"] == 1
    assert op(rep)["coverage"]["mean"] == pytest.approx(1.0)
    assert op(rep)["spill"]["ratio"] == pytest.approx(0.1)
    # corners (0,20) / (100,20) are 10 px off the trapezoid's; height = edge length sqrt(10^2 + 20^2)
    assert op(rep)["corner_err"]["strict"]["mean"] == pytest.approx(5.0 / np.hypot(10, 20), abs=1e-4)


def test_flipped_reading_direction_is_separated_from_position_error() -> None:
    flipped = np.roll(G, 2, axis=0)  # same polygon, corners listed starting from the bottom-right
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(flipped, 0.9)]})
    assert inst(rep, "iou70")["tp"] == 1
    ce = op(rep)["corner_err"]
    assert ce["strict"]["mean"] == pytest.approx(np.hypot(100, 20) / 20, abs=1e-3)
    assert ce["flip"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert ce["flip_frac"] == pytest.approx(1.0)
    # a plain 25 px shift stays 1.25 in both variants and is not a flip
    rep = run([item("a", [pos("Q", [G])])], {("a", "Q"): [det(rect(125, 100, 100, 20), 0.9)]})
    ce = op(rep)["corner_err"]
    assert ce["flip"]["mean"] == pytest.approx(1.25) and ce["flip_frac"] == pytest.approx(0.0)


def test_cross_line_query_has_independent_spans() -> None:
    l1, l2 = rect(100, 100, 80, 20), rect(100, 130, 60, 20)
    it = item("a", [pos("a long query", [l1, l2], tracks=[1, 2])])
    rep = run([it], {("a", "a long query"): [det(l1, 0.9), det(l2, 0.8)]})
    assert (inst(rep)["tp"], inst(rep)["fp"], inst(rep)["fn"], inst(rep)["n_gt"]) == (2, 0, 0, 2)
    rep = run([it], {("a", "a long query"): [det(l1, 0.9)]})
    assert (inst(rep)["tp"], inst(rep)["fn"]) == (1, 1)
    assert op(rep)["coverage"]["mean"] == pytest.approx(0.5)


def _clip(
    n: int,
    gt_x: list[float],
    pred_x: list[float | None],
    pred_tid: list[int],
    first_frame: int = 0,
    step: int = 1,
) -> tuple[list, dict]:
    items, preds = [], {}
    for i in range(n):
        name = f"f{i}"
        items.append(
            item(
                name,
                [pos("Q", [rect(gt_x[i], 100, 100, 20)], tracks=[1])],
                clip="c",
                frame=first_frame + i * step,
            )
        )
        if pred_x[i] is not None:
            preds[(name, "Q")] = [
                Detection(quad=rect(pred_x[i], 100, 100, 20), score=0.9, track_id=pred_tid[i])
            ]
    return items, preds


def test_idf1_perfect_switch_and_untracked() -> None:
    xs = [100.0] * 4
    items, preds = _clip(4, xs, xs, [7, 7, 7, 7])
    t = op(run(items, preds))["tracking"]
    assert t["idf1"] == pytest.approx(1.0) and t["idsw"] == 0
    items, preds = _clip(4, xs, xs, [7, 7, 8, 8])  # id changes half way
    t = op(run(items, preds))["tracking"]
    assert (t["idtp"], t["idfp"], t["idfn"]) == (2, 2, 2)
    assert t["idf1"] == pytest.approx(0.5) and t["idsw"] == 1
    items, preds = _clip(4, xs, xs, [-1, -1, -1, -1])  # detector without track ids
    t = op(run(items, preds))["tracking"]
    assert (t["idtp"], t["idfp"], t["idfn"]) == (1, 3, 3)
    assert t["idf1"] == pytest.approx(0.25)
    # a frame without any prediction costs a false negative
    items, preds = _clip(4, xs, [100.0, None, 100.0, 100.0], [7, 7, 7, 7])
    t = op(run(items, preds))["tracking"]
    assert (t["idtp"], t["idfp"], t["idfn"]) == (3, 0, 1)
    # frames without tracked GT: tracking is not computed
    rep = run([item("a", [pos("Q", [G])], clip="c", frame=0)], {("a", "Q"): [det(G)]})
    assert op(rep)["tracking"]["idf1"] is None


def test_idf1_duplicate_detections_with_one_track_id_count_once() -> None:
    xs = [100.0] * 2
    items, _ = _clip(2, xs, xs, [7, 7])
    preds = {
        (f"f{i}", "Q"): [
            Detection(quad=rect(100, 100, 100, 20), score=0.9, track_id=7),
            Detection(quad=rect(101, 100, 100, 20), score=0.8, track_id=7),
        ]
        for i in range(2)
    }
    t = op(run(items, preds))["tracking"]
    assert (t["idtp"], t["idfp"], t["idfn"]) == (2, 2, 0)
    assert t["idf1"] == pytest.approx(2 * 2 / (2 * 2 + 2 + 0)) and t["idf1"] <= 1.0


def test_jitter_residual_after_removing_gt_motion() -> None:
    # GT drifts 5 px per frame, the prediction stands still: residual 5 px / 20 px height = 0.25
    items, preds = _clip(3, [100, 105, 110], [100, 100, 100], [1, 1, 1])
    j = op(run(items, preds))["tracking"]["jitter"]
    assert j["n"] == 2 and j["mean"] == pytest.approx(0.25) and j["p90"] == pytest.approx(0.25)
    # prediction that follows the GT exactly: no jitter
    items, preds = _clip(3, [100, 105, 110], [100, 105, 110], [1, 1, 1])
    j = op(run(items, preds))["tracking"]["jitter"]
    assert j["n"] == 2 and j["mean"] == pytest.approx(0.0, abs=1e-6)
    # static GT, prediction wobbles +4 / -4 px: 4 / 20 = 0.2 per pair
    items, preds = _clip(3, [100, 100, 100], [100, 104, 100], [1, 1, 1])
    j = op(run(items, preds))["tracking"]["jitter"]
    assert j["n"] == 2 and j["mean"] == pytest.approx(0.2)
    # frames that are not consecutive (stride 2) give no pair
    items, preds = _clip(3, [100, 105, 110], [100, 100, 100], [1, 1, 1], step=2)
    assert op(run(items, preds))["tracking"]["jitter"]["n"] == 0


def test_mask_operating_point() -> None:
    items = [item(f"f{i}", [pos("Q", [rect(100, 100 + 40 * i, 100, 20)])]) for i in range(4)]
    scores = [0.95, 0.85, 0.55, 0.2]
    preds = {(f"f{i}", "Q"): [det(rect(100, 100 + 40 * i, 100, 20), s)] for i, s in enumerate(scores)}
    rep = run(items, preds)
    # all four GT are fully covered only down to tau = 0.2 (grid step 0.01)
    assert op(rep, "mask")["tau"] == pytest.approx(0.2)
    assert op(rep, "mask")["spill"]["ratio"] == pytest.approx(0.0)
    assert op(rep, "mask")["coverage"]["frac_ge"] == pytest.approx(1.0)
    # one GT never found: the mask operating point does not exist, best attainable share is reported
    preds.pop(("f3", "Q"))
    rep = run(items, preds)
    assert rep["ops"]["mask"] is None and rep["mask_max_frac"] == pytest.approx(0.75)
    # relaxed target 75 %
    rep = run(items, preds, mask_frac=0.75)
    assert op(rep, "mask")["tau"] == pytest.approx(0.55)


def test_slices_by_meta_height_and_kind() -> None:
    small, big = rect(100, 100, 40, 10), rect(100, 200, 100, 30)
    its = [
        item("a", [pos("Q", [small])], meta={"window": "hard"}),
        item("b", [pos("Q", [big])], meta={"window": "easy"}),
    ]
    preds = {("b", "Q"): [det(big, 0.9)]}  # misses the small one
    rep = run(its, preds, group_by=("meta:window", "height", "kind"))
    sl = rep["slices"]["meta:window"]
    assert sl["hard"]["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(0.0)
    assert sl["easy"]["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(1.0)
    h = rep["slices"]["height"]["fixed"]
    assert h["[8,12)"]["recall"] == 0.0 and h["[28,40)"]["recall"] == 1.0
    assert h["[28,40)"]["cov_mean"] == pytest.approx(1.0)
    assert "unknown" in rep["slices"]["kind"]["fixed"]


def test_missing_prediction_lines_count_as_no_detection() -> None:
    rep = run([item("a", [pos("Q", [G])])], {})
    assert rep["counts"]["n_missing_lines"] == 1 and inst(rep)["fn"] == 1
    assert rep["ap"]["iou50"]["ap"] == 0.0


def test_report_is_deterministic() -> None:
    rng = np.random.default_rng(3)
    its, preds = [], {}
    for i in range(30):
        q = rect(rng.uniform(0, 500), rng.uniform(0, 500), 80, 18)
        its.append(item(f"i{i}", [pos("Q", [q]), neg("N", "swap")]))
        preds[(f"i{i}", "Q")] = [det(rect(*(q[0] + rng.normal(0, 6, 2)), 80, 18), float(rng.uniform()))]
        preds[(f"i{i}", "N")] = [
            det(rect(rng.uniform(0, 500), rng.uniform(0, 500), 60, 18), float(rng.uniform()))
        ]
    r1, r2 = run(its, preds), run(its, preds)
    r1.pop("score_seconds"), r2.pop("score_seconds")
    assert r1 == r2


def test_list_valued_meta_puts_a_case_in_every_group() -> None:
    its = [
        item("a", [pos("Q", [G])], meta={"tags": ["uniform", "chat"]}),
        item("b", [pos("Q", [rect(100, 300, 100, 20)])], meta={"tags": ["uniform"]}),
    ]
    preds = {("a", "Q"): [det(G, 0.9)]}
    rep = run(its, preds, group_by=("meta:tags", "neg_kind"))
    sl = rep["slices"]["meta:tags"]
    assert sl["uniform"]["n_cases"] == 2 and sl["chat"]["n_cases"] == 1
    assert sl["uniform"]["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(0.5)
    assert sl["chat"]["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(1.0)
    assert "(positive)" in rep["slices"]["neg_kind"]


def test_vectorised_scorer_matches_a_brute_force_reference() -> None:
    """Independent loop implementation (plain shapely) of matching, coverage and spill on random data."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    rng = np.random.default_rng(11)
    its, preds = [], {}
    for i in range(60):
        n_gt = int(rng.integers(0, 4))
        gts = [
            rot(
                rect(rng.uniform(0, 400), rng.uniform(0, 400), rng.uniform(40, 120), rng.uniform(10, 30)),
                float(rng.uniform(-30, 30)),
            )
            for _ in range(n_gt)
        ]
        its.append(item(f"i{i}", [pos("Q", gts)] if gts else [neg("Q", "swap")]))
        ds = [
            det((g + rng.normal(0, 3, (4, 2))).astype(np.float32), float(rng.uniform(0.2, 1)))
            for g in gts
            if rng.uniform() < 0.8
        ]
        ds += [
            det(rect(rng.uniform(0, 500), rng.uniform(0, 500), 60, 15), float(rng.uniform(0.2, 1)))
            for _ in range(int(rng.integers(0, 3)))
        ]
        preds[(f"i{i}", "Q")] = ds
    tau = 0.5
    rep = run(its, preds, tau=tau)
    tp = fp = n_gt = 0
    cov_sum = cov_ge = 0.0
    area = out = 0.0
    for it in its:
        q = it.queries[0]
        gts = [Polygon(s.quad) for s in q.spans]
        ds = sorted(preds[(it.image, "Q")], key=lambda d: -d.score)
        taken: set[int] = set()
        for d in ds:
            if d.score < tau:
                continue
            p = Polygon(d.quad)
            best, best_iou = -1, 0.5
            for g, gp in enumerate(gts):
                v = p.intersection(gp).area / p.union(gp).area
                if g not in taken and v >= best_iou:
                    best, best_iou = g, v
            if best >= 0:
                taken.add(best)
                tp += 1
            else:
                fp += 1
        n_gt += len(gts)
        kept = [Polygon(d.quad) for d in ds if d.score >= tau]
        u = unary_union(kept) if kept else Polygon()
        for gp in gts:
            c = u.intersection(gp).area / gp.area
            cov_sum += c
            cov_ge += c >= 0.9
        if kept:
            allowed = unary_union(gts) if gts else Polygon()
            area += u.area
            out += u.area - u.intersection(allowed).area
    i50 = inst(rep)
    assert (i50["tp"], i50["fp"], i50["n_gt"]) == (tp, fp, n_gt)
    assert op(rep)["coverage"]["mean"] == pytest.approx(cov_sum / n_gt)
    assert op(rep)["coverage"]["frac_ge"] == pytest.approx(cov_ge / n_gt)
    assert op(rep)["spill"]["ratio"] == pytest.approx(out / area)


def test_jitter_pairs_with_a_frame_gap() -> None:
    # frames 0, 3, 6 (a sparse labelled window): no pair at gap 1, two pairs at gap 3; GT moves 5 px per frame
    items, preds = _clip(3, [100, 115, 130], [100, 115, 135], [1, 1, 1], step=3)
    assert op(run(items, preds))["tracking"]["jitter"]["n"] == 0
    j = op(run(items, preds, jitter_gap=3))["tracking"]["jitter"]
    assert (
        j["n"] == 2
        and j["mean"] == pytest.approx((0.0 + 5 / 20) / 2)
        and j["p90"] == pytest.approx(0.25 * 0.9 + 0.0 * 0.1)
    )
