"""CLI round trip on files + the scale requirement (2000 frames x 8 queries in under a minute)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from qts_eval_helpers import det, item, neg, pos, rect, rot

from qts.eval.cli import main
from qts.eval.predictions import PredLine, read_predictions, write_predictions
from qts.io import write_index
from qts.types import Detection


def _make_set(root: Path, n_frames: int, n_queries: int, seed: int = 0, clip_len: int = 20):
    rng = np.random.default_rng(seed)
    items, lines = [], []
    for i in range(n_frames):
        qs, preds = [], []
        for k in range(n_queries):
            text = f"query{k}"
            if k < 3:  # positives, one or two lines (cross-line)
                quads = [
                    rot(
                        rect(rng.uniform(0, 1000), rng.uniform(0, 600) + 40 * j, 120, 18),
                        float(rng.uniform(-20, 20)),
                    )
                    for j in range(1 + (k == 0))
                ]
                qs.append(pos(text, quads, tracks=[10 * k + j for j in range(len(quads))]))
                dets = [
                    Detection(
                        quad=(q + rng.normal(0, 2.0, (4, 2))).astype(np.float32),
                        score=float(rng.uniform(0.5, 1)),
                        track_id=10 * k + j,
                    )
                    for j, q in enumerate(quads)
                    if rng.uniform() < 0.9
                ]
            else:
                qs.append(neg(text, ["substitute", "swap", "random", "other_image", "insert"][k % 5]))
                dets = []
            dets += [
                det(rect(rng.uniform(0, 1100), rng.uniform(0, 650), 100, 16), float(rng.uniform(0, 0.8)))
                for _ in range(int(rng.integers(0, 4)))
            ]
            preds.append(
                PredLine(image=f"frames/{i:05d}.png", query=text, dets=dets, ms=5.0 if k == 0 else 0.0)
            )
        items.append(
            item(
                f"frames/{i:05d}.png",
                qs,
                clip=f"c{i // clip_len}",
                frame=i % clip_len,
                t=i / 30,
                meta={"window": "hard" if i % 3 == 0 else "easy"},
            )
        )
        lines += preds
    write_index(root, items)
    write_predictions(root / "pred.jsonl", lines)


@pytest.mark.unit
def test_cli_score_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _make_set(tmp_path / "set", 40, 6)
    out1, out2 = tmp_path / "a.json", tmp_path / "b.json"
    for out, name in ((out1, "detA"), (out2, "detB")):
        assert (
            main(
                [
                    "score",
                    "--eval",
                    str(tmp_path / "set"),
                    "--pred",
                    str(tmp_path / "set" / "pred.jsonl"),
                    "--out",
                    str(out),
                    "--name",
                    name,
                    "--group-by",
                    "meta:window",
                    "--group-by",
                    "height",
                ]
            )
            == 0
        )
    rep = json.loads(out1.read_text())
    assert rep["schema"] == "qts-eval/2" and rep["name"] == "detA"
    assert rep["counts"]["n_cases"] == 240 and rep["counts"]["n_missing_lines"] == 0
    assert rep["speed"]["ms_per_frame_mean"] == pytest.approx(5.0)
    assert set(rep["slices"]["meta:window"]) == {"hard", "easy"}
    capsys.readouterr()
    assert (
        main(
            [
                "compare",
                str(out1),
                str(out2),
                "--op",
                "best_f1",
                "--slice",
                "meta:window",
                "--metric",
                "f1",
                "--neg-kinds",
            ]
        )
        == 0
    )
    text = capsys.readouterr().out
    assert "negative-query false-positive rate" in text and "substitute" in text
    assert "detA" in text and "detB" in text and "| detector |" in text and "f1 by meta:window" in text
    assert main(["compare", str(out1), str(out2), "--format", "tsv"]) == 0


@pytest.mark.unit
def test_only_predicted_queries_filter(tmp_path: Path) -> None:
    _make_set(tmp_path / "set", 5, 6)
    lines = [ln for ln in read_predictions(tmp_path / "set" / "pred.jsonl").values() if ln.query == "query0"]
    write_predictions(tmp_path / "one.jsonl", lines)
    out = tmp_path / "r.json"
    assert (
        main(
            [
                "score",
                "--eval",
                str(tmp_path / "set"),
                "--pred",
                str(tmp_path / "one.jsonl"),
                "--out",
                str(out),
                "--only-predicted-queries",
            ]
        )
        == 0
    )
    rep = json.loads(out.read_text())
    assert rep["counts"]["n_cases"] == 5 and rep["counts"]["n_missing_lines"] == 0


@pytest.mark.integration
def test_scale_2000_frames_8_queries_under_a_minute(tmp_path: Path) -> None:
    _make_set(tmp_path / "set", 2000, 8)
    out = tmp_path / "r.json"
    t0 = time.time()
    assert (
        main(
            [
                "score",
                "--eval",
                str(tmp_path / "set"),
                "--pred",
                str(tmp_path / "set" / "pred.jsonl"),
                "--out",
                str(out),
                "--group-by",
                "meta:window",
                "--group-by",
                "height",
            ]
        )
        == 0
    )
    dt = time.time() - t0
    rep = json.loads(out.read_text())
    print(f"scale run: {rep['counts']['n_cases']} cases in {dt:.1f}s")
    assert rep["counts"]["n_cases"] == 16000
    assert dt < 60
