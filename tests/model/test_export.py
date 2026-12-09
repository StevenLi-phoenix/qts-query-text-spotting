"""The single-graph export form computes the same maps as encode_image + match."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from qts.model.config import ModelConfig
from qts.model.export import MultiQueryGraph, SingleQueryGraph
from qts.model.qts import build_model


def _inputs(cfg: ModelConfig, length: int, real: int, blank_at: int | None) -> tuple:
    torch.manual_seed(3)
    image = torch.rand(1, 3, 96, 160) * 255
    glyphs = torch.rand(real, 1, 32, 32)
    blank = torch.zeros(real, dtype=torch.bool)
    if blank_at is not None:
        glyphs[blank_at] = 0.0
        blank[blank_at] = True
    qidx = torch.zeros(1, 1, length, dtype=torch.long)
    qidx[0, 0, :real] = torch.arange(real)
    qmask = torch.zeros(1, 1, length, dtype=torch.bool)
    qmask[0, 0, :real] = True
    return image, glyphs, blank, qidx, qmask


@pytest.mark.unit
@pytest.mark.parametrize("chain", [True, False])
@pytest.mark.parametrize(("real", "blank_at"), [(16, None), (5, None), (7, 3)])
def test_single_query_graph_matches_the_model(tiny_cfg: ModelConfig, chain: bool, real: int, blank_at: int | None) -> None:
    cfg = dataclasses.replace(tiny_cfg, chain=chain, use_sdpa=False)
    torch.manual_seed(0)
    model = build_model(cfg).eval()
    with torch.no_grad():  # make every part of the head matter (zero-initialised layers would hide differences)
        for p in model.aggregator.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        model.aligner.null_bias.fill_(1.0)
    length = 16
    image, glyphs, blank, qidx, qmask = _inputs(cfg, length, real, blank_at)
    with torch.no_grad():
        enc = model.encode_queries(model.embed_glyphs(glyphs), qidx, qmask, blank)
        ref = model.match(model.encode_image(image / 255.0), enc)
        ref = torch.cat([ref["match"][:, 0, None], ref["geo"][:, 0]], 1)
        graph = SingleQueryGraph(model, length, qmask[0, 0], enc["qink"][0, 0])
        args = (image, enc["tok"], enc["q"])
        out = graph(*args)
        assert out.shape == ref.shape == (1, 13, 24, 40)
        assert float((out - ref).abs().max()) < 2e-3 * max(1.0, float(ref.abs().max()))
        # static graph: the trace reproduces the module on other inputs (another frame, another query of this shape)
        traced = torch.jit.trace(graph, args, check_trace=False)
        enc2 = model.encode_queries(model.embed_glyphs(glyphs.flip(0) * 0.5), qidx, qmask, blank.flip(0))
        args2 = (image.flip(-1), enc2["tok"], enc2["q"])
        assert torch.allclose(traced(*args2), graph(*args2), atol=1e-4)


@pytest.mark.unit
@pytest.mark.parametrize("chain", [True, False])
def test_multi_query_graph_equals_single_query_graphs(tiny_cfg: ModelConfig, chain: bool) -> None:
    """Every slice of the multi-query output is that query's single-query graph (queries of different lengths, one with a space)."""
    cfg = dataclasses.replace(tiny_cfg, chain=chain, use_sdpa=False)
    torch.manual_seed(1)
    model = build_model(cfg).eval()
    with torch.no_grad():
        for p in model.aggregator.parameters():
            p.add_(torch.randn_like(p) * 0.05)
        model.aligner.null_bias.fill_(1.0)
    specs = [(16, None), (5, None), (7, 3)]  # (real characters, blank position)
    image = torch.rand(1, 3, 96, 160) * 255
    encs = []
    for real, blank_at in specs:
        _, glyphs, blank, qidx, qmask = _inputs(cfg, real, real, blank_at)
        with torch.no_grad():
            encs.append((real, qmask[0, 0], model.encode_queries(model.embed_glyphs(glyphs), qidx, qmask, blank)))
    lmax = max(r for r, _, _ in encs)
    d = encs[0][2]["tok"].shape[-1]
    tok = torch.zeros(1, len(encs), lmax, d)
    q = torch.zeros(1, len(encs), d)
    for k, (real, _, enc) in enumerate(encs):
        tok[0, k, :real] = enc["tok"][0, 0]
        q[0, k] = enc["q"][0, 0]
    graph = MultiQueryGraph(model, [(real, qm, enc["qink"][0, 0]) for real, qm, enc in encs]).eval()
    with torch.no_grad():
        out = graph(image, tok, q)
        assert out.shape == (1, 13 * len(encs), 24, 40)
        for k, (real, qm, enc) in enumerate(encs):
            single = SingleQueryGraph(model, real, qm, enc["qink"][0, 0])(image, enc["tok"], enc["q"])
            assert torch.allclose(out[:, 13 * k : 13 * (k + 1)], single, atol=1e-5), f"query {k} differs"
        traced = torch.jit.trace(graph, (image, tok, q), check_trace=False)
        assert torch.allclose(traced(image.flip(-1), tok * 0.5, q), graph(image.flip(-1), tok * 0.5, q), atol=1e-4)
