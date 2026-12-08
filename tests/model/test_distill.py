"""Distillation of a slimmed student: weight inheritance, the loss terms, the training loop, the static
single-query path."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import stub_synth
import torch
from conftest import make_batch

from qts.infer import Predictor
from qts.model.config import ModelConfig
from qts.model.distill import DistillConfig, distill_loss
from qts.model.qts import build_model, inherit_weights
from qts.train import Config, save_checkpoint, train


def _student_cfg(tiny_cfg: ModelConfig) -> ModelConfig:
    """Thinner backbone, same query side and aggregator widths, no chain head."""
    return dataclasses.replace(tiny_cfg, c2=8, c4=8, c8=16, c16=24, f4=8, f8=16, chain=False)


@pytest.mark.unit
def test_inherit_weights_takes_the_query_side_only(tiny_cfg: ModelConfig) -> None:
    torch.manual_seed(0)
    teacher = build_model(tiny_cfg)
    student = build_model(_student_cfg(tiny_cfg))
    before = {k: v.clone() for k, v in student.state_dict().items()}
    taken = inherit_weights(student, teacher.state_dict())
    after = student.state_dict()
    assert any(k.startswith("query.") for k in taken) and any(k.startswith("aggregator.") for k in taken)
    assert not any(k.startswith(("backbone.", "embed.", "slim", "ctx8.")) for k in taken)
    assert not any(k.startswith("aggregator.chain_") for k in taken)  # the student has no chain head
    assert "aligner.log_scale" not in taken and "aligner.key.weight" in taken  # the temperature is the student's own
    for k in taken:
        assert torch.equal(after[k], teacher.state_dict()[k])
    for k in after:
        if k.startswith("backbone."):
            assert torch.equal(after[k], before[k])


@pytest.mark.unit
def test_distill_loss_zero_for_identical_outputs_and_trains_the_backbone(tiny_cfg: ModelConfig, scenes: list) -> None:
    torch.manual_seed(1)
    batch = make_batch(scenes, num_queries=6)
    images = batch["image"].permute(0, 3, 1, 2)
    teacher = build_model(tiny_cfg).eval()
    with torch.no_grad():
        t_out = teacher(images, batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    same, logs = distill_loss(t_out, t_out, batch, DistillConfig())
    assert float(same) == pytest.approx(0.0, abs=1e-4)
    assert {"d_p", "d_feat", "d_align", "d_match", "distill"} <= set(logs)

    student = build_model(_student_cfg(tiny_cfg))
    inherit_weights(student, teacher.state_dict())
    out = student(images, batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    loss, logs = distill_loss(out, t_out, batch, DistillConfig())
    assert torch.isfinite(loss) and float(loss) > 0.05 and float(logs["d_align"]) >= -1e-4
    loss.backward()
    g = student.backbone.stem1.conv.weight.grad
    assert g is not None and float(g.abs().sum()) > 0


@pytest.mark.unit
def test_single_padded_query_uses_the_static_path(tiny_cfg: ModelConfig) -> None:
    """A single query padded to a fixed length gives the same maps as the unpadded query."""
    torch.manual_seed(2)
    model = build_model(tiny_cfg).eval()
    x = torch.rand(1, 3, 64, 96)
    glyphs = torch.rand(5, 1, 32, 32)
    blank = torch.zeros(5, dtype=torch.bool)
    with torch.no_grad():
        feats = model.encode_image(x)
        ge = model.embed_glyphs(glyphs)
        short = model.match(feats, model.encode_queries(ge, torch.arange(5)[None, None], torch.ones(1, 1, 5, dtype=torch.bool), blank))
        qidx = torch.zeros(1, 1, 16, dtype=torch.long)
        qidx[0, 0, :5] = torch.arange(5)
        qmask = torch.zeros(1, 1, 16, dtype=torch.bool)
        qmask[0, 0, :5] = True
        padded = model.match(feats, model.encode_queries(ge, qidx, qmask, blank))
    assert padded["align"]["identity"] and padded["align"]["logits"].shape[1] == 16
    assert torch.allclose(short["match"], padded["match"], atol=1e-4)
    assert torch.allclose(short["geo"], padded["geo"], atol=1e-4)


@pytest.mark.integration
def test_train_with_teacher_and_predict(tmp_path: Path, tiny_cfg: ModelConfig) -> None:
    triples = stub_synth.make_overfit_set(2, seed=5)
    teacher = build_model(tiny_cfg)
    tpath = tmp_path / "teacher.pt"
    save_checkpoint(tpath, {"model": teacher.state_dict(), "ema": teacher.state_dict(), "step": 7, "model_cfg": tiny_cfg.to_dict()})
    cfg = Config()
    cfg.model = _student_cfg(tiny_cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg.train.device = device
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.steps, cfg.train.batch_size, cfg.train.warmup_steps = 3, 2, 1
    cfg.train.log_every = cfg.train.ckpt_every = 1
    cfg.train.teacher = str(tpath)
    cfg.train.inherit_freeze_steps = 2
    cfg.data.num_workers = 0
    cfg.data.enc.num_queries = 6
    before = {k: v.clone() for k, v in teacher.state_dict().items() if k.startswith("aligner.") and k != "aligner.log_scale"}
    res = train(cfg, fixed=triples)
    text = (tmp_path / "run" / "train.log").read_text()
    assert res["step"] == 3 and "distill" in text and "inherited from teacher" in text
    hist = res["history"]
    assert all(k in hist[-1] for k in ("d_p", "d_match", "distill"))
    state = torch.load(tmp_path / "run" / "step_0000002.pt", map_location="cpu", weights_only=False)
    for k, v in before.items():  # inherited tensors stay fixed during the freeze
        assert torch.equal(state["model"][k], v), k
    # the student checkpoint carries its own structure and loads without the teacher
    pred = Predictor.from_checkpoint(tmp_path / "run" / "last.pt", device=device, amp=False)
    assert pred.model.cfg.c4 == 8 and pred.model.chain is None
    out, _ = pred.predict(triples[0][0], [triples[0][2][0].text])
    assert len(out) == 1
    res2 = train(dataclasses.replace(cfg, train=dataclasses.replace(cfg.train, steps=4)), resume="auto", fixed=triples)
    assert res2["step"] == 4
