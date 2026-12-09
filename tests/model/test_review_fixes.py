"""Regression tests for the fixes of the external code review (in-loop partial evaluation, component score,
export norm floor)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from qts.io import EvalItem, detection_to_dict, write_index
from qts.model.config import N_GEO, ModelConfig
from qts.model.decode import DecodeConfig, decode_query
from qts.model.export import SingleQueryGraph
from qts.model.qts import build_model
from qts.model.quickeval import quick_eval
from qts.train import external_eval
from qts.types import Detection, QueryTarget, Span


def _quad(x: float, y: float, w: float = 80.0, h: float = 16.0) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)


def _evalset(root: Path, n_items: int) -> list[EvalItem]:
    """Every image shows the SAME query string (as real sets do: one name over a whole video)."""
    items = [
        EvalItem(image=f"frames/{i:03d}.png", queries=[QueryTarget(text="same query", spans=[Span(quad=_quad(10 + i, 20), char_quads=[])])])
        for i in range(n_items)
    ]
    write_index(root, items)
    return items


def _write_perfect_preds(path: Path, items: list[EvalItem]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            dets = [detection_to_dict(Detection(quad=it.queries[0].spans[0].quad, score=0.9))]
            f.write(json.dumps({"image": it.image, "query": it.queries[0].text, "dets": dets, "ms": 1.0}) + "\n")


@pytest.mark.unit
def test_partial_in_loop_eval_scores_only_the_predicted_items(tmp_path: Path) -> None:
    """Predictions for the first 4 of 10 images, the same query string on all 10: the 6 images without
    predictions must not count as misses (they did: the scorer was filtered by query string, not by image)."""
    items = _evalset(tmp_path / "set", 10)
    pred = tmp_path / "pred.jsonl"
    _write_perfect_preds(pred, items[:4])

    quick = quick_eval(tmp_path / "set", pred, limit=4)
    assert (quick["tp"], quick["fn"], quick["recall"]) == (4, 0, 1.0)
    unlimited = quick_eval(tmp_path / "set", pred)  # without the limit the missing lines are misses, as documented
    assert (unlimited["tp"], unlimited["fn"]) == (4, 6)

    ext = external_eval(tmp_path / "set", pred, tmp_path / "rep.json", 4)
    assert ext is not None
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["counts"]["n_missing_lines"] == 0
    assert rep["n_gt"] == 4
    assert rep["ops"]["fixed"]["instance"]["iou50"]["recall"] == 1.0


@pytest.mark.unit
def test_core_score_is_not_diluted_by_the_rim() -> None:
    """A confident kernel with a wide rim just above ``bin_thr``: the mean score falls below 0.5, the core score
    stays at the kernel's probability; the box is the same."""
    prob = np.zeros((40, 80), np.float32)
    prob[14:26, 10:70] = 0.32  # rim
    prob[18:22, 14:66] = 0.9  # kernel
    geo = np.zeros((N_GEO, 40, 80), np.float32)
    mean = decode_query(prob, geo, DecodeConfig(score_mode="mean"))
    core = decode_query(prob, geo, DecodeConfig(score_mode="core", score_core=0.25))
    assert len(mean) == len(core) == 1
    assert mean[0].score < 0.5 < core[0].score
    assert core[0].score == pytest.approx(0.9, abs=0.02)
    np.testing.assert_allclose(mean[0].quad, core[0].quad)
    uniform = np.zeros((40, 80), np.float32)
    uniform[18:22, 14:66] = 0.7  # no rim: both modes agree
    a = decode_query(uniform, geo, DecodeConfig(score_mode="mean"))[0].score
    b = decode_query(uniform, geo, DecodeConfig(score_mode="core"))[0].score
    assert a == pytest.approx(b, abs=1e-6)
    with pytest.raises(ValueError, match="score_mode"):
        decode_query(prob, geo, DecodeConfig(score_mode="nope"))


@pytest.mark.unit
def test_export_graph_is_finite_when_an_embedding_cell_is_zero(tiny_cfg: ModelConfig) -> None:
    """QTSModel.encode_image floors the norm of the per-cell embedding; the export graph divided by it
    unguarded, so an all-zero cell gave 0 / 0 = NaN (and NaN spreads through the softmax to the whole map)."""
    cfg = dataclasses.replace(tiny_cfg, use_sdpa=False)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    with torch.no_grad():
        model.embed.weight.zero_()
        model.embed.bias.zero_()  # every cell embedding is exactly zero
    length = 6
    qidx = torch.arange(length).view(1, 1, length)
    qmask = torch.ones(1, 1, length, dtype=torch.bool)
    blank = torch.zeros(length, dtype=torch.bool)
    image = torch.rand(1, 3, 96, 160) * 255
    with torch.no_grad():
        enc = model.encode_queries(model.embed_glyphs(torch.rand(length, 1, 32, 32)), qidx, qmask, blank)
        graph = SingleQueryGraph(model, length, qmask[0, 0], enc["qink"][0, 0])
        out = graph(image, enc["tok"], enc["q"])
        ref = model.match(model.encode_image(image), enc)
    outs = out if isinstance(out, (tuple, list)) else [out]
    assert all(torch.isfinite(o).all() for o in outs)
    assert torch.isfinite(ref["match"]).all()


@pytest.mark.unit
def test_scorer_leaves_long_one_edit_variants_out_when_fuzzy(tmp_path: Path) -> None:
    """With ``fuzzy_min_len`` a fired one-edit variant of a long string is not a false positive; a short one and a
    shuffled one still are."""
    q_pos = QueryTarget(text="a long player name", spans=[Span(quad=_quad(10, 20), char_quads=[])])
    negs = [
        QueryTarget(text="a long plaier name", spans=[], neg_kind="substitute"),
        QueryTarget(text="abd", spans=[], neg_kind="substitute"),
        QueryTarget(text="eman reyalp gnol a", spans=[], neg_kind="shuffle"),
    ]
    write_index(tmp_path / "set", [EvalItem(image="frames/0.png", queries=[q_pos, *negs])])
    pred = tmp_path / "pred.jsonl"
    with pred.open("w", encoding="utf-8") as f:
        for q in [q_pos, *negs]:  # everything fires on the same box
            dets = [detection_to_dict(Detection(quad=_quad(10, 20), score=0.9))]
            f.write(json.dumps({"image": "frames/0.png", "query": q.text, "dets": dets, "ms": 1.0}) + "\n")
    strict = quick_eval(tmp_path / "set", pred)
    fuzzy = quick_eval(tmp_path / "set", pred, fuzzy_min_len=6)
    assert (strict["tp"], strict["fp"]) == (1, 3)
    assert (fuzzy["tp"], fuzzy["fp"], fuzzy["fuzzy_fired"], fuzzy["fuzzy_queries"]) == (1, 2, 1.0, 1.0)
    assert external_eval(tmp_path / "set", pred, tmp_path / "rep.json", None, 6) is not None
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rep["counts"]["n_fuzzy_queries"] == 1 and rep["n_cases"] == 3
