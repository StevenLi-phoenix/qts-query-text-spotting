"""Function-preserving widening of the backbone."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from conftest import make_batch

from qts.infer import Predictor
from qts.model.config import ModelConfig
from qts.model.loss import QTSLoss
from qts.model.qts import build_model
from qts.model.widen import widen_checkpoint, widen_model
from qts.train import save_checkpoint


def _trained_like(cfg: ModelConfig) -> torch.nn.Module:
    """Random weights with non-trivial batch-norm statistics and a head that is not at its zero initialisation."""
    torch.manual_seed(0)
    model = build_model(cfg)
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.normal_(0, 0.3)
                mod.running_var.uniform_(0.5, 1.5)
                mod.weight.uniform_(0.5, 1.5)
                mod.bias.normal_(0, 0.2)
        for p in model.aggregator.parameters():
            p.add_(torch.randn_like(p) * 0.05)
    return model


@pytest.mark.unit
@pytest.mark.parametrize("widths", [{"c8": 36, "c16": 48, "f8": 36}, {"c2": 12, "c4": 24, "c8": 32, "c16": 64, "f4": 24, "f8": 40}, {"f4": 22}])
def test_widened_model_computes_the_same_function(tiny_cfg: ModelConfig, scenes: list, widths: dict) -> None:
    src = _trained_like(tiny_cfg)
    wide = widen_model(src, dataclasses.replace(tiny_cfg, **widths), seed=1)
    assert sum(p.numel() for p in wide.parameters()) > sum(p.numel() for p in src.parameters())
    batch = make_batch(scenes, num_queries=4)
    images = batch["image"].permute(0, 3, 1, 2)
    args = (images, batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    for train in (False, True):  # batch statistics of copied channels are copies too
        src.train(train)
        wide.train(train)
        with torch.no_grad():
            a, b = src(*args), wide(*args)
        for key in ("p", "slim8", "ctx8", "match", "geo"):
            scale = max(1.0, float(a[key].abs().max()))
            assert float((a[key] - b[key]).abs().max()) < 2e-4 * scale, (key, train)


@pytest.mark.unit
def test_copies_do_not_stay_copies(tiny_cfg: ModelConfig, scenes: list) -> None:
    """One optimiser step makes a copied channel differ from its original (the split of the consumers is random)."""
    src = _trained_like(tiny_cfg)
    wide = widen_model(src, dataclasses.replace(tiny_cfg, c8=48), seed=2).train()
    w = wide.backbone.down8.conv.weight
    old = tiny_cfg.c8
    rows = w.detach().flatten(1)
    twin = int((rows[old:, None, :] - rows[None, :old, :]).abs().amax(-1)[0].argmin())  # the original of the first copy
    assert torch.equal(rows[old], rows[twin])
    batch = make_batch(scenes, num_queries=4)
    out = wide(batch["image"].permute(0, 3, 1, 2), batch["glyphs"][:, None], batch["qidx"], batch["qmask"])
    loss, _ = QTSLoss()(out, batch, wide)
    opt = torch.optim.Adam(wide.parameters(), lr=1e-3)
    loss.backward()
    opt.step()
    rows = w.detach().flatten(1)
    assert float((rows[old] - rows[twin]).abs().max()) > 1e-5


@pytest.mark.unit
def test_widen_checkpoint_roundtrip(tmp_path: Path, tiny_cfg: ModelConfig) -> None:
    src = _trained_like(tiny_cfg)
    save_checkpoint(tmp_path / "a.pt", {"model": src.state_dict(), "ema": src.state_dict(), "step": 5, "model_cfg": tiny_cfg.to_dict()})
    widen_checkpoint(str(tmp_path / "a.pt"), str(tmp_path / "b.pt"), {"c8": 40, "c16": 48, "f8": 32})
    pred = Predictor.from_checkpoint(tmp_path / "b.pt", device="cpu", amp=False)
    assert pred.model.cfg.c8 == 40 and pred.model.cfg.c4 == tiny_cfg.c4
    with pytest.raises(ValueError):
        widen_model(src, dataclasses.replace(tiny_cfg, a8=32))
    with pytest.raises(ValueError):
        widen_model(src, dataclasses.replace(tiny_cfg, c8=16))
