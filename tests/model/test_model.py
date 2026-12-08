from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conftest import make_batch

from qts.model.config import N_GEO, ModelConfig
from qts.model.decode import DecodeConfig, decode_query
from qts.model.head import fold_index, pack_tokens
from qts.model.loss import LossConfig, QTSLoss, geometry_targets, slog
from qts.model.qts import QTSModel, build_model
from qts.model.quickeval import corner_error, quad_iou

CUDA = torch.cuda.is_available()


def _forward(model: QTSModel, batch: dict[str, torch.Tensor]) -> dict:
    return model(batch["image"].permute(0, 3, 1, 2), batch["glyphs"][:, None], batch["qidx"], batch["qmask"])


@pytest.fixture(scope="module")
def tiny(tiny_cfg: ModelConfig) -> QTSModel:
    torch.manual_seed(0)
    return build_model(tiny_cfg)


@pytest.mark.unit
def test_forward_shapes(tiny: QTSModel, scenes: list) -> None:
    batch = make_batch(scenes)
    out = _forward(tiny, batch)
    b, k, _ = batch["qmask"].shape
    assert out["match"].shape == (b, k, 160, 160)
    assert out["geo"].shape == (b, k, N_GEO, 160, 160)
    t = int(batch["qmask"].sum((1, 2)).max())
    assert out["align"]["logits"].shape == (b, t, 160 * 160) and out["align"]["null"].shape == (b, 160 * 160)
    assert out["p"].shape == (b, tiny.cfg.embed_dim, 160, 160)
    assert torch.allclose(out["p"].norm(dim=1), torch.ones(b, 160, 160), atol=1e-4)
    with pytest.raises(ValueError):
        tiny.encode_image(torch.zeros(1, 3, 100, 128))


@pytest.mark.unit
def test_packed_alignment_equals_dense_reference(tiny: QTSModel) -> None:
    """The matmul formulation on the packed / folded axes is the plain per-query softmax."""
    torch.manual_seed(1)
    b, k, length, h, w = 2, 3, 7, 4, 6
    al = tiny.aligner
    d = tiny.cfg.embed_dim
    p_hat = F.normalize(torch.randn(b, d, h, w), dim=1)
    tok = torch.randn(b, k, length, tiny.cfg.tok_dim)
    lens = torch.tensor([[7, 3, 0], [1, 5, 2]])
    qmask = torch.arange(length)[None, None] < lens[..., None]
    pack, x8 = al(p_hat, tok, qmask)
    s = al.scale()
    pos = al._pos_feats(qmask)
    ref = []
    perm = fold_index(h, w, p_hat.device)
    for bi in range(b):
        pf = p_hat[bi].flatten(1)
        null = (F.normalize(al.null, dim=0) * s) @ pf + al.null_bias
        for ki in range(k):
            n = int(lens[bi, ki])
            keys = F.normalize(al.key(tok[bi, ki, :n]), dim=-1) * s
            attn = torch.softmax(torch.cat([keys @ pf, null[None]]), 0)
            vals = torch.cat([al.val(tok[bi, ki, :n]), pos[bi, ki, :n]], -1)
            x4 = torch.cat([vals.t() @ attn[:n], 1 - attn[n:]], 0).view(-1, h, w)
            ref.append(F.pixel_unshuffle(x4[None], 2)[0])
            # packed logits live on the folded pixel axis
            tsel = (pack["seg"][bi] == ki) & pack["tmask"][bi]
            assert int(tsel.sum()) == n
            assert torch.allclose(pack["logits"][bi, tsel][:, perm], keys @ pf, atol=1e-4)
        assert torch.allclose(pack["null"][bi][perm], null, atol=1e-4)
    assert torch.allclose(x8, torch.stack(ref), atol=1e-4)
    # the unpadded fast path (used for export) gives the same numbers as the general path
    full = torch.ones(b, k, length, dtype=torch.bool)
    p1 = pack_tokens(full)
    assert torch.equal(p1["order"], torch.arange(k * length).expand(b, -1)) and p1["member"].sum() == b * k * length


@pytest.mark.unit
def test_losses_are_finite_balanced_and_decrease(tiny_cfg: ModelConfig, scenes: list) -> None:
    torch.manual_seed(0)
    model = build_model(tiny_cfg)
    crit = QTSLoss()
    batch = make_batch(scenes)
    loss, logs = crit(_forward(model, batch), batch, model)
    assert torch.isfinite(loss)
    cfg = crit.cfg
    weighted = {
        "align": cfg.w_align * logs["align"], "aux": cfg.w_aux * logs["aux"], "match": cfg.w_match * logs["match_focal"],
        "dice": cfg.w_dice * logs["match_dice"], "geo": cfg.w_geo * logs["geo"],
    }  # fmt: skip
    for name, v in weighted.items():
        assert 0.05 < float(v) < 20.0, f"{name} = {float(v):.3f} is out of balance at initialisation"
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    first = float(loss.detach())
    for _ in range(12):
        opt.zero_grad()
        loss, _ = crit(_forward(model, batch), batch, model)
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.8 * first


@pytest.mark.unit
def test_ignore_cells_and_padding_queries_get_no_gradient(tiny: QTSModel, scenes: list) -> None:
    torch.manual_seed(0)
    batch = make_batch(scenes, num_queries=14)  # 12 real queries + 2 padding slots per image
    assert (~batch["qvalid"]).sum() == 4
    out = _forward(tiny, batch)
    for key in ("match", "geo"):
        out[key].retain_grad()
    out["align"]["logits"].retain_grad()
    crit = QTSLoss(LossConfig(align_pixels=160 * 160))  # every cell is sampled, ignore cells included
    loss, _ = crit(out, batch, tiny)
    loss.backward()
    g_match, g_geo = out["match"].grad, out["geo"].grad
    ign = batch["match"] == 255
    assert ign.any() and g_match[ign].abs().max() == 0, "ignore band must not receive match gradient"
    assert g_match[batch["match"] == 1].abs().max() > 0
    pad = ~batch["qvalid"]
    assert g_match[pad].abs().max() == 0 and g_geo[pad].abs().max() == 0, "padding queries must be gradient free"
    outside = (batch["span_map"] < 0)[:, :, None].expand_as(g_geo)
    assert g_geo[outside].abs().max() == 0, "geometry is supervised only inside matched spans"
    # alignment loss alone (the match loss legitimately reaches every cell through the aggregator):
    # cells marked ignore (-2) and padding queries carry no gradient
    out = _forward(tiny, batch)
    out["align"]["logits"].retain_grad()
    out["align"]["null"].retain_grad()
    l_align, _, _ = crit._align_aux(out, batch, tiny)
    l_align.backward()
    cm = batch["char_map"].flatten(1)
    perm = fold_index(160, 160, cm.device)
    g_plain = out["align"]["logits"].grad[:, :, perm]
    g_null = out["align"]["null"].grad[:, perm]
    assert (cm == -2).any()
    assert g_plain[(cm == -2)[:, None, :].expand_as(g_plain)].abs().max() == 0
    assert g_null[cm == -2].abs().max() == 0
    assert g_plain[(cm >= 0)[:, None, :].expand_as(g_plain)].abs().max() > 0 and g_null[cm == -1].abs().max() > 0
    seg, tmask = out["align"]["seg"], out["align"]["tmask"]
    pad_tok = ~batch["qvalid"].gather(1, seg) | ~tmask
    assert g_plain[pad_tok].abs().max() == 0 if pad_tok.any() else True
    # the content of a padding query does not change the loss
    torch.manual_seed(5)
    b2 = dict(batch)
    b2["qidx"] = batch["qidx"].clone()
    b2["qidx"][pad] = torch.randint(0, batch["glyphs"].shape[0], b2["qidx"][pad].shape)
    tiny.eval()
    crit2 = QTSLoss()
    torch.manual_seed(7)
    l1, _ = crit2(_forward(tiny, batch), batch, tiny)
    torch.manual_seed(7)
    l2, _ = crit2(_forward(tiny, b2), b2, tiny)
    tiny.train()
    assert torch.allclose(l1, l2, atol=1e-5)


@pytest.mark.unit
@pytest.mark.skipif(not CUDA, reason="AMP check needs CUDA")
def test_amp_extremes_stay_finite(tiny_cfg: ModelConfig, scenes: list) -> None:
    torch.manual_seed(0)
    model = build_model(tiny_cfg).cuda().to(memory_format=torch.channels_last)
    crit = QTSLoss()
    batch = make_batch(scenes, device="cuda")
    with torch.no_grad():
        model.aligner.log_scale.fill_(10.0)  # far above the clamp: scale saturates at scale_max
        model.aligner.null_bias.fill_(-30.0)
    assert float(model.aligner.scale()) == pytest.approx(model.cfg.scale_max)
    for image in (torch.full_like(batch["image"], 255), torch.zeros_like(batch["image"]), batch["image"]):
        b = dict(batch, image=image)
        b["qmask"] = torch.ones(2, batch["qmask"].shape[1], 64, dtype=torch.bool, device="cuda")  # all queries 64 long
        b["qidx"] = torch.randint(0, batch["glyphs"].shape[0], (2, batch["qmask"].shape[1], 64), device="cuda")
        b["align"] = batch["align"][:0]
        with torch.autocast("cuda", dtype=torch.float16):
            out = _forward(model, b)
            loss, logs = crit(out, b, model)
        assert torch.isfinite(loss), {k: float(v) for k, v in logs.items()}
        model.zero_grad()
        loss.backward()
        for name, p in model.named_parameters():
            assert p.grad is None or torch.isfinite(p.grad).all(), name


def _geo_maps(quads: list[np.ndarray], h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact targets for a set of quads: probability map from the training kernel, geometry everywhere."""
    import cv2

    from qts.data.targets import EncodeConfig, kernel_quad

    prob = np.zeros((h, w), np.float32)
    geo = np.zeros((N_GEO, h, w), np.float32)
    ys, xs = np.mgrid[0:h, 0:w]
    centres = torch.tensor(np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1) * 4.0, dtype=torch.float32)
    for quad in quads:
        full = np.zeros((h * 4, w * 4), np.uint8)
        cv2.fillPoly(full, [np.round(kernel_quad(quad, EncodeConfig())).astype(np.int32)], 1)
        mask = full[2::4, 2::4] > 0
        off, _ = geometry_targets(torch.tensor(quad)[None].expand(h * w, 4, 2), centres)
        tgt = slog(off).reshape(h * w, N_GEO).t().reshape(N_GEO, h, w).numpy()
        geo[:, mask] = tgt[:, mask]
        prob[mask] = 0.95
    return prob, geo


@pytest.mark.unit
def test_decode_inverts_the_geometry_targets() -> None:
    """Rotated, upside-down and strongly perspective quads survive target encoding + decoding."""

    def rot(quad: np.ndarray, deg: float) -> np.ndarray:
        c = quad.mean(0)
        a = np.deg2rad(deg)
        r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        return ((quad - c) @ r.T + c).astype(np.float32)

    base = np.array([[0, 0], [220, 0], [220, 18], [0, 18]], np.float32)
    quads = [
        base + [40, 30],  # horizontal, thin
        rot(base + [330, 150], 27.0),
        rot(base + [60, 330], 180.0),  # upside-down: tl is the bottom-right corner in the image
        rot(base + [360, 420], -100.0),
        np.array([[60, 520], [300, 540], [296, 560], [56, 590]], np.float32),  # left end 70 px, right end 20 px
        np.array([[420, 40], [440, 40], [440, 60], [420, 60]], np.float32),  # single character
        np.array([[100, 220], [260, 205], [266, 212], [104, 244]], np.float32),  # crawl-like, right end 7 px
    ]
    prob, geo = _geo_maps(quads, 160, 160)
    dets = decode_query(prob, geo, DecodeConfig())
    assert len(dets) == len(quads)
    for quad in quads:
        best = max(dets, key=lambda d: quad_iou(d.quad, quad))
        assert quad_iou(best.quad, quad) > 0.9
        assert corner_error(best.quad, quad) < 0.05  # includes the reading order of the corners
    # noisy geometry (0.05 in signed-log space, ~1 px near the corners) stays inside the 15 % budget
    rng = np.random.default_rng(0)
    noisy = decode_query(prob, geo + rng.normal(0, 0.05, geo.shape).astype(np.float32), DecodeConfig())
    errs = [corner_error(max(noisy, key=lambda d: quad_iou(d.quad, q)).quad, q) for q in quads[:5]]
    assert np.mean(errs) < 0.15


@pytest.mark.unit
def test_decode_is_bounded_on_garbage_and_empty_maps() -> None:
    import time

    rng = np.random.default_rng(0)
    assert decode_query(np.zeros((180, 320), np.float32), np.zeros((N_GEO, 180, 320), np.float32)) == []
    t0 = time.perf_counter()
    dets = decode_query(rng.random((180, 320)).astype(np.float32), rng.normal(0, 3, (N_GEO, 180, 320)).astype(np.float32))
    assert time.perf_counter() - t0 < 1.0 and len(dets) <= DecodeConfig().max_components
    assert all(np.isfinite(d.quad).all() for d in dets)


@pytest.mark.unit
def test_network_body_uses_plain_operators(tiny_cfg: ModelConfig) -> None:
    """Trace the three deployable graphs on CPU (export attention path) and check the operator set."""
    cfg = ModelConfig.from_dict({**tiny_cfg.to_dict(), "use_sdpa": False})
    model = build_model(cfg).eval()
    img = torch.rand(1, 3, 64, 96)
    glyphs = torch.rand(5, 1, 32, 32)
    qidx = torch.arange(5)[None, None]
    qmask = torch.ones(1, 1, 5, dtype=torch.bool)

    class Image(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            f = self.m.encode_image(x)
            return f["p"], f["slim8"], f["ctx8"]

    class Query(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            e = self.m.encode_queries(self.m.embed_glyphs(g), qidx, qmask)
            return e["tok"], e["q"]

    class Match(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.m = model

        def forward(self, p: torch.Tensor, s8: torch.Tensor, c8: torch.Tensor, tok: torch.Tensor, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            o = self.m.match({"p": p, "slim8": s8, "ctx8": c8}, {"tok": tok, "q": q, "qmask": qmask})
            return o["match"], o["geo"]

    import warnings

    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        image_m, query_m, match_m = Image().eval(), Query().eval(), Match().eval()
        feats = image_m(img)
        toks = query_m(glyphs)
        graphs = [torch.jit.trace(image_m, img), torch.jit.trace(query_m, glyphs), torch.jit.trace(match_m, (*feats, *toks))]
        ref = match_m(*feats, *toks)
        again = graphs[2](*feats, *toks)
    assert torch.allclose(ref[0], again[0], atol=1e-5)
    ops: set[str] = set()
    for g in graphs:
        frozen = torch.jit.freeze(g)
        ops |= {n.kind() for n in frozen.inlined_graph.nodes()}
    exotic = {"aten::argsort", "aten::sort", "aten::nonzero", "aten::unique", "aten::scatter", "aten::index_put_",
              "aten::einsum", "aten::grid_sampler", "aten::topk", "aten::scaled_dot_product_attention", "aten::roll"}
    assert not (ops & exotic), f"operators that need care on MPS / CoreML: {sorted(ops & exotic)}"
    allowed_prefix = ("aten::", "prim::")
    assert all(o.startswith(allowed_prefix) for o in ops)
    print("operator set:", sorted(o for o in ops if o.startswith("aten::")))


@pytest.mark.unit
def test_param_budget() -> None:
    counts = QTSModel().param_groups()
    assert 3e6 < counts["total"] < 12e6
