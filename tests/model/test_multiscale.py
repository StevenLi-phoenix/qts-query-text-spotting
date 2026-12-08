"""Multi-scale inference: coordinate mapping, cross-scale merge / de-duplication, single-scale regression, CLIs."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

import qts.infer as infer_mod
from qts.data.dataset import pad_to_multiple
from qts.infer import Predictor, parse_scales, resize_for_scale
from qts.io import EvalItem, write_index
from qts.model.config import ModelConfig
from qts.model.decode import DecodeConfig, MergeConfig, decode_batch, merge_scales, quad_overlap, sweet_weight
from qts.model.qts import build_model
from qts.types import Detection, QueryTarget, Span

pytestmark = pytest.mark.unit


def box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def det(q: np.ndarray, score: float) -> Detection:
    return Detection(quad=q, score=score)


# ------------------------------------------------------------------------------------------------ scales / resize
def test_parse_scales() -> None:
    assert parse_scales("1.0,0.5") == (1.0, 0.5)
    assert parse_scales([0.5, 2, 1.0, 0.5]) == (2.0, 1.0, 0.5)  # unique, largest first
    assert parse_scales(" 1 , 0.25 ") == (1.0, 0.25)
    for bad in ("", "0", "-1,1", []):
        with pytest.raises(ValueError):
            parse_scales(bad)


def test_resize_identity_and_factors() -> None:
    img = np.zeros((72, 128, 3), np.uint8)
    same, f = resize_for_scale(img, 1.0)
    assert same is img and f == (1.0, 1.0)
    half, (sx, sy) = resize_for_scale(img, 0.5)
    assert half.shape == (36, 64, 3) and (sx, sy) == (0.5, 0.5)
    odd, (sx, sy) = resize_for_scale(np.zeros((101, 203, 3), np.uint8), 0.5)  # rounding: factors are the exact ratios
    assert odd.shape[:2] == (50, 102) and sx == pytest.approx(102 / 203) and sy == pytest.approx(50 / 101)
    up, f = resize_for_scale(img, 2.0)
    assert up.shape == (144, 256, 3) and f == (2.0, 2.0)


@pytest.mark.parametrize("scale", [0.5, 0.75, 1.5, 2.0])
def test_resize_coordinates_round_trip(scale: float) -> None:
    img = np.zeros((90, 160, 3), np.uint8)
    img[30:60, 40:120] = 255  # a rectangle whose corners are at x 40..120, y 30..60
    small, (sx, sy) = resize_for_scale(img, scale)
    ys, xs = np.nonzero(small[..., 0] > 127)
    # continuous coordinates: pixel i covers [i, i + 1); the box edge in the scaled image maps back by 1 / s
    x0, x1, y0, y1 = xs.min() / sx, (xs.max() + 1) / sx, ys.min() / sy, (ys.max() + 1) / sy
    tol = 1.5 / min(sx, sy) + 0.5
    assert abs(x0 - 40) <= tol and abs(x1 - 120) <= tol and abs(y0 - 30) <= tol and abs(y1 - 60) <= tol


# ------------------------------------------------------------------------------------------------ merge rules
def test_sweet_weight_zone_and_decay() -> None:
    cfg = MergeConfig(sweet_lo=12, sweet_hi=64, octave_decay=0.5)
    assert sweet_weight(30, cfg) == 1.0 and sweet_weight(12, cfg) == 1.0 and sweet_weight(64, cfg) == 1.0
    assert sweet_weight(128, cfg) == pytest.approx(0.5) and sweet_weight(6, cfg) == pytest.approx(0.5)


def test_merge_same_instance_gives_one_box() -> None:
    q = box(100, 100, 400, 140)  # 40 px tall at scale 1.0 and 20 px tall at 0.5
    out = merge_scales([(1.0, [det(q, 0.6)]), (0.5, [det(q + 2.0, 0.5)])])
    assert len(out) == 1
    # sweet zone at both scales: the better score wins, plus the agreement bonus of the second scale
    assert out[0].score == pytest.approx(0.6 + MergeConfig().agree_bonus)
    assert out[0].quad.shape == (4, 2) and out[0].quad.dtype == np.float32


def test_merge_keeps_distinct_instances() -> None:
    a, b = box(50, 50, 300, 90), box(50, 300, 300, 340)
    out = merge_scales([(1.0, [det(a, 0.6), det(b, 0.5)]), (0.5, [det(a, 0.55)])])
    assert len(out) == 2
    assert out[0].score >= out[1].score
    ys = sorted(float(d.quad[:, 1].mean()) for d in out)
    assert ys[0] == pytest.approx(70, abs=1) and ys[1] == pytest.approx(320, abs=1)


def test_merge_absorbs_fragments_of_a_big_word() -> None:
    whole = box(100, 100, 900, 300)  # 200 px tall: found at 0.5 (100 px there)... still the better scale of the two
    frag = box(100, 100, 400, 300)  # a piece of it found by the fine scale (IoU 0.375 only, but fully inside)
    out = merge_scales([(1.0, [det(frag, 0.4)]), (0.5, [det(whole, 0.45)])])
    assert len(out) == 1
    iou, iom = quad_overlap(frag, whole)
    assert iou > 0.3 and iom == pytest.approx(1.0)
    far_frag = box(100, 100, 250, 300)  # IoU 0.19: only the containment rule can join it
    out = merge_scales([(1.0, [det(far_frag, 0.4)]), (0.5, [det(whole, 0.45)])])
    assert len(out) == 1


def test_merge_penalises_unconfirmed_off_zone_detections() -> None:
    big = box(100, 100, 900, 300)  # 200 px tall at 1.0: far outside the sweet zone, weak score, no confirmation
    out = merge_scales([(1.0, [det(big, 0.36)])])
    assert len(out) == 1 and out[0].score < 0.3  # drops below any usable threshold
    # ... while the same instance confirmed by the half scale (100 px) keeps its score
    out = merge_scales([(1.0, [det(big, 0.36)]), (0.5, [det(big, 0.45)])])
    assert len(out) == 1 and out[0].score == pytest.approx(0.45 * sweet_weight(100, MergeConfig()) + MergeConfig().agree_bonus, abs=1e-6)


def test_merge_geometry_prefers_scale_near_target_height() -> None:
    cfg = MergeConfig(geo_target_h=80, geo_mode="nearest")
    coarse = box(100, 100, 600, 180)  # 80 px tall at 1.0
    fine = box(104, 104, 604, 176)  # 72 tall: the 2x scale sees it 144 tall, the 1.0 scale 72
    out = merge_scales([(0.5, [det(box(98, 96, 602, 184), 0.5)]), (1.0, [det(fine, 0.45)])], cfg)
    assert len(out) == 1
    assert np.allclose(out[0].quad, fine)  # 1.0 (72 px) is closer to 80 than 0.5 (44 px)
    assert coarse.shape == (4, 2)


def test_merge_ignores_geometry_with_flipped_corner_order() -> None:
    good = box(100, 100, 400, 140)
    flipped = good[[2, 3, 0, 1]].copy()  # same box, reading order rotated by 180 degrees
    out = merge_scales([(0.5, [det(good, 0.5)]), (1.0, [det(flipped, 0.45)])], MergeConfig(geo_mode="nearest"))
    assert len(out) == 1 and np.allclose(out[0].quad, good)


def test_merge_weighted_mean_geometry_is_between_members() -> None:
    a, b = box(100, 100, 400, 140), box(110, 100, 410, 140)
    out = merge_scales([(1.0, [det(a, 0.5)]), (0.5, [det(b, 0.5)])], MergeConfig(geo_mode="wmean"))
    assert len(out) == 1 and 100 < out[0].quad[0, 0] < 110


def test_merge_scores_instances_confirmed_by_two_scales_higher() -> None:
    q = box(100, 100, 400, 140)
    both = merge_scales([(1.0, [det(q, 0.5)]), (0.5, [det(q, 0.5)])], MergeConfig(agree_bonus=0.05))
    one = merge_scales([(1.0, [det(q, 0.5)]), (0.5, [])], MergeConfig(agree_bonus=0.05))
    assert both[0].score == pytest.approx(0.55) and one[0].score == pytest.approx(0.5)
    capped = merge_scales([(1.0, [det(q, 0.99)]), (0.5, [det(q, 0.99)])], MergeConfig(agree_bonus=0.05))
    assert capped[0].score == 1.0


def test_merge_empty_inputs() -> None:
    assert merge_scales([(1.0, []), (0.5, [])]) == []
    assert merge_scales([]) == []


# ------------------------------------------------------------------------------------------------ predictor
@pytest.fixture(scope="module")
def tiny_predictor(tiny_cfg: ModelConfig) -> Predictor:
    torch.manual_seed(0)
    return Predictor(build_model(tiny_cfg), device="cpu", amp=False, decode=DecodeConfig(bin_thr=0.0, min_score=0.0))


def _image(h: int = 96, w: int = 160) -> np.ndarray:
    return np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)


def test_single_scale_equals_the_plain_pipeline(tiny_predictor: Predictor) -> None:
    """Regression: with one scale (the default) the result is exactly what the pre-multi-scale code produced."""
    p, img, queries = tiny_predictor, _image(), ["ab", "hello world"]
    with torch.inference_mode():
        x = torch.from_numpy(pad_to_multiple(img)).permute(2, 0, 1)[None]
        feats = p.model.encode_image(x)
        out = p.model.match(feats, p._query_batch(queries))
    ref = decode_batch(out["match"][0].numpy(), out["geo"][0].numpy(), p.decode_cfg)
    got, tm = p.predict(img, queries)
    assert p.scales == (1.0,)
    assert [len(r) for r in got] == [len(r) for r in ref] and sum(len(r) for r in ref) > 0
    for g, r in zip(got, ref):
        for a, b in zip(g, r):
            assert np.array_equal(a.quad, b.quad) and a.score == b.score
    assert set(tm) >= {"image", "query_enc", "per_query"} and len(tm["per_query"]) == 2
    got2, _ = p.predict(img, queries, scales=[1.0])
    assert all(np.array_equal(a.quad, b.quad) for g, r in zip(got2, got) for a, b in zip(g, r))


def test_infer_scales_maps_coordinates_back(tiny_predictor: Predictor, monkeypatch: pytest.MonkeyPatch) -> None:
    img = _image(100, 200)
    seen: list[tuple[int, ...]] = []

    def fake_decode(match: np.ndarray, geo: np.ndarray, cfg: DecodeConfig | None = None) -> list[list[Detection]]:
        seen.append(tuple(match.shape))
        # a quad at (20, 10)-(120, 50) of the *scaled* image, for every query
        return [[Detection(quad=box(20, 10, 120, 50), score=0.9)] for _ in range(match.shape[0])]

    monkeypatch.setattr(infer_mod, "decode_batch", fake_decode)
    raw, tm = tiny_predictor.infer_scales(img, ["ab", "cd", "ef"], scales=[1.0, 0.5, 2.0])
    assert len(raw) == 3 and [len(r) for r in raw] == [3, 3, 3]
    for (s, per_q), shape in zip(zip((2.0, 1.0, 0.5), raw), seen):
        sx = round(200 * s) / 200
        sy = round(100 * s) / 100
        np.testing.assert_allclose(per_q[0][0].quad, box(20 / sx, 10 / sy, 120 / sx, 50 / sy), rtol=1e-5)
        padded_w = -(-round(200 * s) // 32) * 32  # the match map has stride 4 over the 32-padded scaled image
        assert shape[1:] == (-(-round(100 * s) // 32) * 32 // 4, padded_w // 4)
    assert len(tm["per_scale"]) == 3 and set(tm) >= {"backbone", "query_enc", "query_head", "post", "per_query"}


def test_backbone_runs_once_per_scale_for_many_queries(tiny_predictor: Predictor, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[int, ...]] = []
    orig = tiny_predictor.model.encode_image

    def counting(x: torch.Tensor):  # type: ignore[no-untyped-def]
        calls.append(tuple(x.shape))
        return orig(x)

    monkeypatch.setattr(tiny_predictor.model, "encode_image", counting)
    tiny_predictor.predict(_image(), [f"q{i}" for i in range(8)], scales=[1.0, 0.5])
    assert len(calls) == 2


def test_multi_scale_predict_merges_to_original_coordinates(tiny_predictor: Predictor, monkeypatch: pytest.MonkeyPatch) -> None:
    img = _image(100, 200)
    target = box(40, 20, 160, 60)  # in original pixels

    scale_of_width = {56: 1.0, 32: 0.5}  # padded map widths of the 200 px wide frame at scale 1.0 / 0.5

    def fake_decode(match: np.ndarray, geo: np.ndarray, cfg: DecodeConfig | None = None) -> list[list[Detection]]:
        s = scale_of_width[match.shape[2]]
        return [[Detection(quad=target * s, score=0.8)] for _ in range(match.shape[0])]

    monkeypatch.setattr(infer_mod, "decode_batch", fake_decode)
    res, tm = tiny_predictor.predict(img, ["ab"], scales=[1.0, 0.5])
    # both scales see the same instance (the fake scales the box with the image): one merged box at the target
    assert len(res) == 1 and len(res[0]) == 1
    np.testing.assert_allclose(res[0][0].quad, target, atol=1e-3)
    assert tm["merge"] >= 0 and len(tm["per_scale"]) == 2


# ------------------------------------------------------------------------------------------------ CLIs
@pytest.fixture()
def tiny_ckpt_and_set(tmp_path: Path, tiny_cfg: ModelConfig) -> tuple[Path, Path]:
    torch.manual_seed(0)
    model = build_model(tiny_cfg)
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model_cfg": tiny_cfg.to_dict(), "model": model.state_dict(), "ema": None, "step": 1}, ckpt)
    root = tmp_path / "set"
    (root / "frames").mkdir(parents=True)
    items = []
    for i in range(2):
        cv2.imwrite(str(root / "frames" / f"{i}.png"), _image(96, 160))
        items.append(EvalItem(image=f"frames/{i}.png", queries=[QueryTarget(text="ab", spans=[Span(quad=box(10, 10, 50, 30), char_quads=[None, None])]), QueryTarget(text="cd", spans=[])]))
    write_index(root, items)
    return ckpt, root


def test_infer_cli_scales(tiny_ckpt_and_set: tuple[Path, Path], tmp_path: Path) -> None:
    ckpt, root = tiny_ckpt_and_set
    for scales, name in (("1.0", "single"), ("1.0,0.5", "multi")):
        out = tmp_path / f"{name}.jsonl"
        rc = infer_mod.main(["--ckpt", str(ckpt), "--root", str(root), "--out", str(out), "--device", "cpu", "--scales", scales, "--bin-thr", "0.9", "--min-score", "0.9"])
        assert rc == 0
        lines = [json.loads(x) for x in out.read_text().splitlines()]
        assert len(lines) == 4 and {x["query"] for x in lines} == {"ab", "cd"}
        timing = json.loads(Path(str(out) + ".timing.json").read_text())
        assert timing["scales"] == [float(s) for s in scales.split(",")]


def test_video_staged_predictor_reports_merge_only_for_several_scales(tiny_predictor: Predictor) -> None:
    from qts.video import StagedPredictor

    img = _image()
    res1, tm1 = StagedPredictor(tiny_predictor).predict(img, ["ab"])
    assert set(tm1) == {"backbone", "query_enc", "query_head", "post"}
    tiny_predictor.scales = (1.0, 0.5)
    try:
        res2, tm2 = StagedPredictor(tiny_predictor).predict(img, ["ab"])
    finally:
        tiny_predictor.scales = (1.0,)
    assert set(tm2) == {"backbone", "query_enc", "query_head", "post", "merge"}
    assert len(res1) == len(res2) == 1
