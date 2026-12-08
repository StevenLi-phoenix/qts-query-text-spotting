"""QTS network: frame + query glyphs -> per-query match map and rotated-box geometry at stride 4.

The three entry points mirror how inference uses the model:

* ``encode_image``   once per frame (query independent),
* ``encode_queries`` once per query string (frame independent, cacheable across a whole video),
* ``match``          once per (frame, query batch); cost is a fraction of the backbone.
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from qts.model.backbone import Backbone
from qts.model.config import N_GEO, ModelConfig
from qts.model.head import Aggregator, Aligner
from qts.model.layers import ConvBN
from qts.model.query import QueryEncoder

log = logging.getLogger(__name__)


class QTSModel(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or ModelConfig()
        self.backbone = Backbone(cfg)
        self.embed = nn.Conv2d(cfg.f4, cfg.embed_dim, 1)  # P: per-pixel glyph embedding
        self.slim4 = ConvBN(cfg.f4, cfg.slim_dim, 1)
        self.slim8 = ConvBN(cfg.slim_dim * 4, cfg.a8, 1, act=False)  # stride-4 detail folded to stride 8
        self.ctx8 = ConvBN(cfg.f8, cfg.a8, 1, act=False)
        self.query = QueryEncoder(cfg)
        self.aligner = Aligner(cfg)
        self.aggregator = Aggregator(cfg, self.aligner.out_channels)
        # training-only contrastive head: uncontextualised glyph embedding -> class key for P
        self.aux_key = nn.Linear(cfg.tok_dim, cfg.embed_dim)
        self.aux_null = nn.Parameter(torch.randn(cfg.embed_dim) * 0.1)
        self.aux_null_bias = nn.Parameter(torch.zeros(()))

    # ------------------------------------------------------------------ pieces
    def encode_image(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """``images`` (B, 3, H, W), uint8 0..255 or float 0..1; H and W divisible by 32."""
        if images.shape[-1] % 32 or images.shape[-2] % 32:
            raise ValueError(f"image size must be a multiple of 32, got {tuple(images.shape[-2:])}")
        if images.dtype == torch.uint8:
            images = images.float() * (1.0 / 255.0)
        x = (images - 0.45) * 4.0
        f4, f8, f16 = self.backbone(x)
        p = self.embed(f4)
        # unit-normalise with the norm taken in float32 (half-precision eps would underflow)
        norm = torch.linalg.vector_norm(p, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-4)
        p_hat = p / norm.to(p.dtype)
        slim8 = self.slim8(F.pixel_unshuffle(self.slim4(f4), 2))
        return {"p": p_hat, "slim8": slim8, "ctx8": self.ctx8(f8), "f8": f8, "f16": f16}

    def embed_glyphs(self, glyphs: torch.Tensor) -> torch.Tensor:
        """(U, 1, 32, 32) -> (U, tok_dim) uncontextualised glyph embeddings."""
        return self.query.glyph(glyphs)

    def encode_queries(
        self, glyph_emb: torch.Tensor, qidx: torch.Tensor, qmask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        tok, q = self.query(glyph_emb, qidx, qmask)
        return {"tok": tok, "q": q, "qmask": qmask}

    def match(self, feats: dict[str, torch.Tensor], qenc: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Returns match (B, K, h, w) logits, geo (B, K, 12, h, w) and the packed alignment (``align``)."""
        p_hat = feats["p"]
        b, _, h, w = p_hat.shape
        k = qenc["qmask"].shape[1]
        align, x8 = self.aligner(p_hat, qenc["tok"], qenc["qmask"])
        if self.cfg.detach_align:
            x8 = x8.detach()
        if p_hat.is_cuda:
            x8 = x8.to(dtype=feats["ctx8"].dtype, memory_format=torch.channels_last)
        out = self.aggregator(x8, feats["slim8"], feats["ctx8"], qenc["q"].reshape(b * k, -1))
        out = out.float().view(b, k, 1 + N_GEO, h, w)
        return {"align": align, "match": out[:, :, 0], "geo": out[:, :, 1:]}

    # ------------------------------------------------------------------ training forward
    def forward(
        self, images: torch.Tensor, glyphs: torch.Tensor, qidx: torch.Tensor, qmask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        feats = self.encode_image(images)
        glyph_emb = self.embed_glyphs(glyphs)
        qenc = self.encode_queries(glyph_emb, qidx, qmask)
        out = self.match(feats, qenc)
        out["p"] = feats["p"]
        out["glyph_emb"] = glyph_emb
        return out

    # ------------------------------------------------------------------ info
    def param_groups(self) -> dict[str, int]:
        groups = {
            "backbone": self.backbone,
            "pixel_heads": nn.ModuleList([self.embed, self.slim4, self.slim8, self.ctx8]),
            "glyph_cnn": self.query.glyph,
            "query_transformer": nn.ModuleList(
                [self.query.blocks, self.query.pos_f, self.query.pos_b, self.query.len_emb, self.query.norm]
            ),
            "aligner": self.aligner,
            "aggregator": self.aggregator,
            "aux": self.aux_key,
        }
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in groups.items()}
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts


def build_model(cfg: ModelConfig | dict[str, Any] | None = None) -> QTSModel:
    if not isinstance(cfg, ModelConfig):
        cfg = ModelConfig.from_dict(cfg)
    model = QTSModel(cfg)
    counts = model.param_groups()
    log.info("QTSModel parameters: %s", ", ".join(f"{k}={v / 1e6:.3f}M" for k, v in counts.items()))
    return model
