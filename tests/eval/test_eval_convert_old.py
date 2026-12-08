from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from qts_eval_helpers import item, pos, rect

from qts.eval.cli import main
from qts.eval.convert_old import (
    CV_FPS,
    TARGET,
    convert,
    load_boxes_v3,
    load_dets,
    nearest_frame,
    video_timeline,
)
from qts.eval.metrics import ScoreConfig, score
from qts.eval.predictions import read_predictions
from qts.io import write_index

pytestmark = pytest.mark.unit
OLD = Path(__file__).resolve().parents[2] / "assets" / "kaorou-p2"
needs_assets = pytest.mark.skipif(not (OLD / "p2_src.mp4").exists(), reason="case assets missing")


@pytest.fixture(scope="module")
def pts() -> np.ndarray:
    return video_timeline(OLD / "p2_src.mp4")


@needs_assets
def test_timeline_is_the_decoded_frame_order(pts: np.ndarray) -> None:
    assert len(pts) == 23590 and np.all(np.diff(pts) > 0)
    i = np.arange(len(pts))
    err = (pts - i / CV_FPS) * CV_FPS  # in frames
    assert -0.5 < err.min() and err.max() < 0.05  # avg-fps grid is within half a frame ...
    assert ((pts - i * 1001 / 30000) * 30000 / 1001).min() > -0.01 and (
        pts - i * 1001 / 30000
    ).max() > 0.5  # ... nominal 29.97 is not


@needs_assets
def test_time_conventions_of_the_legacy_files(pts: np.ndarray) -> None:
    rows = {
        n: [json.loads(x) for x in (OLD / n).read_text().splitlines() if x.strip() and not x.startswith("#")]
        for n in ("dets_a.jsonl", "dets_b.jsonl", "dets_tpl.jsonl")
    }
    t_ab = np.array([r["t"] for n in ("dets_a.jsonl", "dets_b.jsonl") for r in rows[n]])
    t_tpl = np.array([r["t"] for r in rows["dets_tpl.jsonl"]])
    assert np.abs(t_ab * 30 - np.round(t_ab * 30)).max() < 0.02  # OCR samples sit on a 1/30 s grid
    assert np.abs(t_tpl * CV_FPS - np.round(t_tpl * CV_FPS)).max() < 0.02  # template hits are index / avg fps
    near = np.array([nearest_frame(pts, t) for t in t_ab])
    assert np.abs(pts[near] - t_ab).max() <= 0.5 / CV_FPS + 1e-3
    off = (np.round(t_ab * CV_FPS).astype(int) != near).mean()
    assert 0.2 < off < 0.35  # frame = round(t * avg_fps) would be off by one for about 27 % of the OCR hits
    assert (np.round(t_ab * 30).astype(int) - near).max() > 20  # and t * 30 is not an index at all


@needs_assets
def test_convert_boxes_v3_by_frame_and_by_time(pts: np.ndarray, tmp_path: Path) -> None:
    boxes = load_boxes_v3(OLD / "boxes_v3.json")
    f = 6199  # t = 207.006 s: card, nameplate and kill-feed are all boxed there
    assert len(boxes[f]) == 3
    its = [
        item("frames/a.png", [pos(TARGET, [rect(0, 0, 10, 10)])], clip="case_p2", frame=f, t=float(pts[f])),
        item("frames/b.png", [pos(TARGET, [rect(0, 0, 10, 10)])], clip="case_p2", t=float(pts[f])),  # only t
        item(
            "frames/c.png", [pos(TARGET, [rect(0, 0, 10, 10)])], clip="case_p2", frame=100, t=float(pts[100])
        ),
        item("frames/d.png", [pos("other", [rect(0, 0, 10, 10)])], clip="case_p2", frame=f),
    ]
    lines, stats = convert(its, boxes, pts, TARGET)
    assert (
        [len(ln.dets) for ln in lines] == [3, 3, 0]
        and stats["lines"] == 3
        and stats.get("frame_t_mismatch", 0) == 0
    )
    # t and frame that disagree are flagged
    bad = item("frames/e.png", [pos(TARGET, [rect(0, 0, 10, 10)])], frame=f, t=float(pts[f]) + 1.0)
    assert convert([bad], boxes, pts, TARGET)[1]["frame_t_mismatch"] == 1
    # unpadding shrinks the censor boxes by the legacy padding
    raw = load_boxes_v3(OLD / "boxes_v3.json", unpad=(10, 7))
    w0 = boxes[f][1].quad[1, 0] - boxes[f][1].quad[0, 0]
    assert raw[f][1].quad[1, 0] - raw[f][1].quad[0, 0] == pytest.approx(w0 - 20)


@needs_assets
def test_convert_ocr_samples_need_matching_frames_unless_tolerance(pts: np.ndarray) -> None:
    dets = load_dets(OLD / "dets_a.jsonl", pts, "time")
    f0 = sorted(dets)[0]
    its = [item("frames/a.png", [pos(TARGET, [rect(0, 0, 10, 10)])], frame=f0 + 3)]
    assert convert(its, dets, pts, TARGET)[0][0].dets == []
    assert len(convert(its, dets, pts, TARGET, tolerance=3)[0][0].dets) == len(dets[f0])


@needs_assets
def test_cli_convert_and_score_end_to_end(pts: np.ndarray, tmp_path: Path) -> None:
    f = 6199
    gt = [
        rect(541, 68, 252, 34),
        rect(1009, 635, 269, 35),
        rect(533, 336, 208, 35),
    ]  # = the old boxes (self-consistency)
    write_index(tmp_path, [item("frames/a.png", [pos(TARGET, gt)], clip="case_p2", frame=f, t=float(pts[f]))])
    assert (
        main(
            [
                "convert-old",
                "--eval",
                str(tmp_path),
                "--old-dir",
                str(OLD),
                "--out",
                str(tmp_path / "old.jsonl"),
            ]
        )
        == 0
    )
    assert len(read_predictions(tmp_path / "old.jsonl")[("frames/a.png", TARGET)].dets) == 3
    rep = score(tmp_path, tmp_path / "old.jsonl", ScoreConfig(name="old"))
    assert rep["ops"]["fixed"]["instance"]["iou50"]["f1"] == pytest.approx(1.0)
