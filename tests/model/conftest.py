"""Makes ``stub_synth`` importable from the tests of this directory and builds shared tiny fixtures."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qts.model.config import ModelConfig


@pytest.fixture(scope="session")
def tiny_cfg() -> ModelConfig:
    return ModelConfig(
        c2=8, c4=16, c8=24, c16=32, n4=1, n8=1, n16=1, f4=16, f8=24, nf4=1, nf8=1, embed_dim=16, value_dim=8,
        tok_dim=32, tok_layers=1, tok_heads=4, glyph_widths=(8, 8, 16), a8=16, a16=32, na8=1, agg_attn_layers=1,
        agg_attn_dim=32, agg_heads=4, slim_dim=4,
    )  # fmt: skip


@pytest.fixture(scope="session")
def scenes() -> list:
    import stub_synth

    return stub_synth.make_overfit_set(2, seed=3)


def make_batch(scenes: list, num_queries: int = 15, device: str = "cpu") -> dict[str, torch.Tensor]:
    from qts.data.dataset import DataConfig, make_collate
    from qts.data.targets import EncodeConfig, encode_sample

    cfg = DataConfig()
    cfg.enc = EncodeConfig(num_queries=num_queries)
    samples = []
    for frame, label, queries in scenes:
        s = encode_sample(frame, label, queries, cfg.enc)
        s["timing"] = __import__("numpy").zeros(3, "float32")
        samples.append(s)
    batch = make_collate(cfg)(samples)
    batch.pop("timing")
    return {k: v.to(device) for k, v in batch.items()}
