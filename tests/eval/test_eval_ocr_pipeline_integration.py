"""End to end: render text, run the real OCR worker (``.venv-ocr``), match, score. Needs the OCR env + models.

The worker runs on the CPU provider (``--cpu``): the default is onnxruntime CUDA, which fails to start whenever the GPU is
absent or (as during training runs) has no free memory, and a one-frame test needs no GPU.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont
from qts_eval_helpers import item, neg, pos, rect

from qts.eval.cli import main
from qts.eval.metrics import ScoreConfig, score
from qts.eval.predictions import read_predictions
from qts.io import write_index

REPO = Path(__file__).resolve().parents[2]
FONT = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
Q = "大汉奸陈睿开拍 现招募大汉三名"
NEAR = "大汉奸陈睿开拍 现招慕大汉三名"
ready = (
    (REPO / ".venv-ocr" / "bin" / "python").exists()
    and (REPO / "data" / "ocr_models").exists()
    and FONT.exists()
)

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not ready, reason="OCR env / models / font missing"),
]


def _render(path: Path) -> tuple[list[float], float]:
    img = Image.new("RGB", (900, 200), (28, 32, 44))
    d = ImageDraw.Draw(img)
    f = ImageFont.truetype(str(FONT), 26)
    prefix = "玩家："
    x0, y0 = 60, 80
    d.text((x0, y0), prefix + Q.replace(" ", "") + "（九七战）", font=f, fill=(235, 235, 235))
    x_name = x0 + d.textlength(prefix, font=f)
    w = d.textlength(Q.replace(" ", ""), font=f)
    l, t, r, b = d.textbbox((x_name, y0), Q.replace(" ", ""), font=f)
    d.text(
        (60, 140), "Another unrelated line 12345", font=ImageFont.truetype(str(FONT), 22), fill=(200, 80, 80)
    )
    img.save(path)
    return [x_name, t, w, b - t], w


def test_worker_baseline_score_roundtrip(tmp_path: Path) -> None:
    (tmp_path / "frames").mkdir()
    (x, y, w, h), _ = _render(tmp_path / "frames" / "a.png")
    write_index(
        tmp_path,
        [item("frames/a.png", [pos(Q, [rect(x, y, w, h)]), neg(NEAR, "substitute")], clip="c", frame=0)],
    )
    out = tmp_path / "pred.jsonl"
    argv = ["ocr-baseline", "--eval", str(tmp_path), "--out", str(out), "--config", "orig", "--cpu", "--threads", "2"]
    assert main(argv) == 0
    preds = read_predictions(out)
    assert (tmp_path / "pred.timing.json").exists()
    pos_dets, neg_dets = preds[("frames/a.png", Q)].dets, preds[("frames/a.png", NEAR)].dets
    assert pos_dets and pos_dets[0].score > 0.9
    # the other string (one confusable char different) may match fuzzily but must rank below the real one
    assert not neg_dets or neg_dets[0].score < pos_dets[0].score
    rep = score(tmp_path, out, ScoreConfig(name="ocr-orig"))
    assert rep["ops"]["fixed"]["instance"]["iou50"]["recall"] == pytest.approx(
        1.0
    )  # the name is found and cropped to the name
    assert rep["speed"]["n_frames"] == 1 and rep["speed"]["ms_per_frame_mean"] > 0
