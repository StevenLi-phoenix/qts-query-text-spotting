"""Deployment margin (grown boxes for coverage / spill), fuzzy-variant hit rate and the per-query box statistics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from qts_eval_helpers import det, item, neg, pos, rect, rot, run

from qts.eval import cli
from qts.eval.by_query import load_dets, span_stats, summarize
from qts.eval.cases import build_cases
from qts.eval.fuzzy import variant_hit_stats
from qts.eval.geometry import grow_quad, quad_poly
from qts.eval.metrics import ScoreConfig, score
from qts.eval.predictions import PredLine, write_predictions
from qts.io import write_index

GT = rect(100, 50, 100, 20)


def _inset(d: float) -> np.ndarray:
    return rect(100 + d, 50 + d, 100 - 2 * d, 20 - 2 * d)


# ------------------------------------------------------------------------------------------------ geometry
def test_grow_zero_is_the_input_itself():
    q = rot(GT, 17.0)
    assert grow_quad(q, 0.0) is q
    assert grow_quad(q, 0.0, 0.0) is q


def test_grow_rect_pushes_every_side_out_by_m():
    g = grow_quad(GT, 2.0)
    assert quad_poly(g).bounds == pytest.approx((98, 48, 202, 72))
    assert quad_poly(g).area == pytest.approx(104 * 24)


def test_grow_rotated_box_keeps_orientation_and_grows_uniformly():
    q = rot(rect(100, 50, 100, 20), 30.0)
    g = grow_quad(q, 1.0)
    assert quad_poly(g).area == pytest.approx(102 * 22, rel=1e-4)
    e0, e1 = q[1] - q[0], g[1] - g[0]
    assert np.allclose(e0 / np.linalg.norm(e0), e1 / np.linalg.norm(e1), atol=1e-6)


def test_grow_fraction_of_height_as_in_by_query_tool():
    g = grow_quad(GT, 0.0, 0.1)  # 0.1 * 20 px
    assert quad_poly(g).area == pytest.approx(104 * 24)


# ------------------------------------------------------------------------------------------------ scorer
def _one(pred_quad: np.ndarray, **cfg):
    return run([item("a", [pos("t", [GT])])], {("a", "t"): [det(pred_quad)]}, **cfg)


def test_margin_zero_is_bit_identical_to_the_default():
    a = _one(_inset(1.0))
    b = _one(_inset(1.0), margin_px=0.0)
    for k in ("ops", "slices", "curve", "ap"):
        assert json.dumps(a[k], sort_keys=True, default=float) == json.dumps(b[k], sort_keys=True, default=float)


def test_margin_makes_an_inset_box_cover_the_text():
    bare = _one(_inset(1.0))["ops"]["fixed"]
    grown = _one(_inset(1.0), margin_px=1.0)["ops"]["fixed"]
    assert bare["coverage"]["mean"] == pytest.approx(98 * 18 / 2000)
    assert bare["coverage"]["frac_ge"] == 0.0  # 88%: not >= 90%
    assert grown["coverage"]["mean"] == pytest.approx(1.0) and grown["coverage"]["frac_ge"] == 1.0
    assert grown["spill"]["ratio"] == pytest.approx(0.0, abs=1e-9)  # grown back exactly to the GT


def test_margin_coverage_is_monotone_and_spill_grows():
    rng = np.random.default_rng(0)
    items, preds = [], {}
    for i in range(30):
        g = rect(50 + 5 * i, 40, 80 + rng.integers(0, 40), 14 + rng.integers(0, 8))
        items.append(item(f"f{i}", [pos("t", [g])]))
        preds[(f"f{i}", "t")] = [det(g + rng.normal(0, 1.5, (4, 2)).astype(np.float32), 0.9)]
    covs, spills = [], []
    for m in (0.0, 1.0, 2.0, 3.0):
        op = run(items, preds, margin_px=m)["ops"]["fixed"]
        covs.append((op["coverage"]["mean"], op["coverage"]["frac_ge"]))
        spills.append(op["spill"]["ratio"])
    assert all(b[0] >= a[0] - 1e-12 and b[1] >= a[1] - 1e-12 for a, b in zip(covs, covs[1:]))
    assert all(b >= a - 1e-12 for a, b in zip(spills, spills[1:]))
    assert covs[-1][0] > covs[0][0]


def test_margin_leaves_matching_corner_error_and_instance_metrics_alone():
    a = _one(_inset(1.0))["ops"]["fixed"]
    b = _one(_inset(1.0), margin_px=2.0)["ops"]["fixed"]
    assert a["instance"] == b["instance"] and a["corner_err"] == b["corner_err"] and a["query"] == b["query"]


def test_extra_margins_equal_separate_scorings():
    multi = _one(_inset(1.0), extra_margins=(0.0, 1.0, 2.0))
    assert multi["params"]["extra_margins"] == [0.0, 1.0, 2.0]
    for m in (0.0, 1.0, 2.0):
        sep = _one(_inset(1.0), margin_px=m)["ops"]["fixed"]
        got = multi["margins"][f"{m:g}"]
        assert got["coverage"]["frac_ge"] == sep["coverage"]["frac_ge"]
        assert got["coverage"]["mean"] == pytest.approx(sep["coverage"]["mean"])
        assert got["spill"]["ratio"] == pytest.approx(sep["spill"]["ratio"], abs=1e-12)
    assert multi["margins"]["0"]["coverage"]["frac_ge"] == multi["ops"]["fixed"]["coverage"]["frac_ge"]


def test_margin_applies_to_the_union_of_kept_detections_only():
    low = det(rect(100, 50, 100, 20), 0.1)  # below tau: never part of the mask
    r = run([item("a", [pos("t", [GT])])], {("a", "t"): [det(_inset(1.0), 0.9), low]}, margin_px=1.0)
    assert r["ops"]["fixed"]["coverage"]["frac_ge"] == 1.0
    r2 = run([item("a", [pos("t", [GT])])], {("a", "t"): [det(_inset(3.0), 0.9), low]}, margin_px=1.0)
    assert r2["ops"]["fixed"]["coverage"]["frac_ge"] == 0.0


def test_cli_margin_flags_reach_the_config(tmp_path, monkeypatch):
    root = tmp_path / "s"
    write_index(root, [item("a", [pos("t", [GT])])])
    write_predictions(tmp_path / "p.jsonl", [PredLine("a", "t", [det(_inset(1.0))])])
    out = tmp_path / "r.json"
    args = cli.build_parser().parse_args(
        ["score", "--eval", str(root), "--pred", str(tmp_path / "p.jsonl"), "--out", str(out), "--margin-px", "1", "--extra-margins", "1,2"]
    )
    assert args.fn(args) == 0
    rep = json.loads(out.read_text())
    assert rep["params"]["margin_px"] == 1.0 and rep["params"]["extra_margins"] == [1.0, 2.0]
    assert rep["ops"]["fixed"]["coverage"]["frac_ge"] == 1.0 and rep["margins"]["1"]["coverage"]["frac_ge"] == 1.0
    default = cli.build_parser().parse_args(["score", "--eval", str(root), "--pred", "x"])
    assert default.margin_px == 0.0 and default.extra_margins == ""


# ------------------------------------------------------------------------------------------------ fuzzy variants
def _variant_set(tmp_path: Path):
    items = [
        item("a", [pos("alpha beta", [GT]), neg("alpha bexa", "substitute"), neg("al be", "delete"), neg("beta alpha", "shuffle")]),
        item("b", [pos("alpha beta", [GT]), neg("alpha beta!", "insert"), neg("alpha bxxx", "multi_edit")]),
    ]
    root = tmp_path / "set"
    write_index(root, items)
    return root, items


def test_fuzzy_variants_are_left_out_of_the_cases_and_counted(tmp_path):
    _, items = _variant_set(tmp_path)
    strict, st0 = build_cases(items, {}, (0.5,), fuzzy_min_len=0)
    fuzzy, st6 = build_cases(items, {}, (0.5,), fuzzy_min_len=6)
    assert len(strict) == 7 and st0.n_fuzzy_queries == 0
    assert len(fuzzy) == 5 and st6.n_fuzzy_queries == 2  # "alpha bexa" and "alpha beta!" (6+ inked); "al be" is short
    assert {c.neg_kind for c in fuzzy if not c.present} == {"delete", "shuffle", "multi_edit"}


def test_variant_hit_rate_counts_detections_over_tau(tmp_path):
    root, _ = _variant_set(tmp_path)
    preds = [
        PredLine("a", "alpha beta", [det(GT, 0.9)]),
        PredLine("a", "alpha bexa", [det(GT, 0.8)]),  # hit
        PredLine("a", "al be", [det(GT, 0.9)]),  # short: not a variant
        PredLine("b", "alpha beta!", [det(GT, 0.3)]),  # below tau: miss
    ]
    write_predictions(tmp_path / "p.jsonl", preds)
    st = variant_hit_stats(root, tmp_path / "p.jsonl", 0.5, 6)
    assert (st["n"], st["hit"], st["rate"]) == (2, 1, 0.5)
    assert st["by_kind"] == {"insert": {"n": 1, "hit": 0, "rate": 0.0}, "substitute": {"n": 1, "hit": 1, "rate": 1.0}}
    assert variant_hit_stats(root, tmp_path / "p.jsonl", 0.5, 0)["n"] == 0  # strict convention: no variants
    assert variant_hit_stats(root, tmp_path / "p.jsonl", 0.5, 6, limit=1)["n"] == 1
    assert st["n_missing_lines"] == 0
    write_predictions(tmp_path / "q.jsonl", [PredLine("a", "alpha beta", [])])
    assert variant_hit_stats(root, tmp_path / "q.jsonl", 0.5, 6)["n_missing_lines"] == 2


def test_score_with_fuzzy_min_len_reports_no_false_positive_for_variants(tmp_path):
    root, _ = _variant_set(tmp_path)
    preds = [PredLine(i, q, [det(GT, 0.9)]) for i, q in [("a", "alpha beta"), ("a", "alpha bexa"), ("b", "alpha beta"), ("b", "alpha beta!")]]
    write_predictions(tmp_path / "p.jsonl", preds)
    strict = score(root, tmp_path / "p.jsonl", ScoreConfig(fuzzy_min_len=0))["ops"]["fixed"]["query"]["neg_by_kind"]
    fuzzy = score(root, tmp_path / "p.jsonl", ScoreConfig(fuzzy_min_len=6))["ops"]["fixed"]["query"]["neg_by_kind"]
    assert strict["substitute"]["fp"] == 1 and strict["insert"]["fp"] == 1
    assert "substitute" not in fuzzy and "insert" not in fuzzy


# ------------------------------------------------------------------------------------------------ per-query box table
def test_by_query_margin_and_signed_offsets(tmp_path):
    items = [item("a", [pos("t", [GT])]), item("b", [pos("t", [GT])])]
    dets = {("a", "t"): [{"quad": _inset(1.0).tolist(), "score": 0.9}], ("b", "t"): [{"quad": GT.tolist(), "score": 0.2}]}
    rows, tot = summarize(span_stats(items, dets, 0.5))
    r = rows[0]
    assert (r.n, r.miss) == (2, 1) and r.cov == pytest.approx(98 * 18 / 2000) and r.cov_ge == 0.0
    assert r.left == pytest.approx(1 / 20) and r.right == pytest.approx(-1 / 20)  # box starts later, ends earlier (units of height 20)
    assert r.top == pytest.approx(1 / 20) and r.bottom == pytest.approx(-1 / 20)
    assert r.prec == pytest.approx(1.0)
    rows_m, tot_m = summarize(span_stats(items, dets, 0.5, margin_px=1.0))
    assert rows_m[0].cov_ge == pytest.approx(0.5) and tot_m["cov_ge"] == pytest.approx(0.5) and tot["hit"] == pytest.approx(0.5)
    only, _ = summarize(span_stats(items, dets, 0.5, only_queries=["nope"]))
    assert only == []


def test_by_query_load_dets_roundtrip(tmp_path):
    write_predictions(tmp_path / "p.jsonl", [PredLine("a", "t", [det(GT, 0.7)])])
    d = load_dets(tmp_path / "p.jsonl")
    assert d[("a", "t")][0]["score"] == pytest.approx(0.7)
