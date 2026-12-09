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
from qts.model.chain import ChainVerifier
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
        self.chain = ChainVerifier(cfg.chain_radius, cfg.chain_theta) if cfg.chain else None
        self._warned_ink = False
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
        # unit-normalise: first bring the largest component of every cell to 1 (so that the sum of squares can
        # neither overflow nor underflow in half precision), then divide by the norm taken in float32
        p = p / p.abs().amax(1, keepdim=True).clamp_min(1e-4)
        norm = torch.linalg.vector_norm(p, dim=1, keepdim=True, dtype=torch.float32).clamp_min(1e-4)
        p_hat = p / norm.to(p.dtype)
        slim8 = self.slim8(F.pixel_unshuffle(self.slim4(f4), 2))
        return {"p": p_hat, "slim8": slim8, "ctx8": self.ctx8(f8), "f8": f8, "f16": f16}

    def embed_glyphs(self, glyphs: torch.Tensor) -> torch.Tensor:
        """(U, 1, 32, 32) -> (U, tok_dim) uncontextualised glyph embeddings."""
        return self.query.glyph(glyphs)

    def encode_queries(
        self, glyph_emb: torch.Tensor, qidx: torch.Tensor, qmask: torch.Tensor, glyph_blank: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """``glyph_blank`` (U,) marks glyphs without ink (spaces); it becomes ``qink`` (B, K, L), which the
        chain check needs to let such characters pass."""
        tok, q = self.query(glyph_emb, qidx, qmask)
        enc = {"tok": tok, "q": q, "qmask": qmask}
        if glyph_blank is not None:
            enc["qink"] = qmask & ~glyph_blank[qidx]
        return enc

    def match(self, feats: dict[str, torch.Tensor], qenc: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Returns match (B, K, h, w) logits, geo (B, K, 12, h, w) and the packed alignment (``align``);
        with the chain check also ``chain_u`` / ``chain_m`` (B, K, 2 scales, h/2, w/2)."""
        p_hat = feats["p"]
        b, _, h, w = p_hat.shape
        qmask = qenc["qmask"]
        k, length = qmask.shape[1:]
        use_chain = self.chain is not None
        align, x8 = self.aligner(p_hat, qenc["tok"], qmask, want_att8=use_chain)
        if self.cfg.detach_align:
            x8 = x8.detach()
        if p_hat.is_cuda:
            x8 = x8.to(dtype=feats["ctx8"].dtype, memory_format=torch.channels_last)
        chain_feats = chain_u = chain_m = None
        if use_chain:
            qink = qenc.get("qink")
            if qink is None:
                if not self._warned_ink:
                    log.warning("match() called without 'qink': every query character is treated as inked "
                                "(queries with spaces will fail the chain check)")
                    self._warned_ink = True
                qink = qmask
            h8, w8 = h // 2, w // 2
            att = align["att8"]  # (B, T, N8), packed token axis -> dense (B*K, L, h8, w8)
            if align["identity"]:  # unpadded queries: the packed axis already is the (query, character) axis
                dense = att
            else:
                dense = att.new_zeros(b, k * length, h8 * w8)
                dense.scatter_(1, align["order"][..., None].expand(-1, -1, h8 * w8), att * align["tmask"][..., None])
            chain_feats, chain_u, chain_m = self.chain(
                dense.view(b * k, length, h8, w8), qink.reshape(b * k, length), qmask.sum(-1).reshape(b * k)
            )
            if self.cfg.chain_detach:
                chain_feats = chain_feats.detach()
            if p_hat.is_cuda:
                chain_feats = chain_feats.contiguous(memory_format=torch.channels_last)
        out = self.aggregator(x8, feats["slim8"], feats["ctx8"], qenc["q"].reshape(b * k, -1), chain_feats)
        out = out.float().view(b, k, 1 + N_GEO, h, w)
        res = {"align": align, "match": out[:, :, 0], "geo": out[:, :, 1:]}
        if use_chain:
            res["chain_u"] = chain_u.view(b, k, -1, h // 2, w // 2)
            res["chain_m"] = chain_m.view(b, k, -1, h // 2, w // 2)
            res["chain_theta"] = self.chain.bounded_log_theta().detach().exp()  # (scales,)
            res["chain_radius"] = self.chain.radius
        return res

    # ------------------------------------------------------------------ training forward
    def forward(
        self, images: torch.Tensor, glyphs: torch.Tensor, qidx: torch.Tensor, qmask: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        feats = self.encode_image(images)
        glyph_emb = self.embed_glyphs(glyphs)
        blank = glyphs.flatten(1).amax(1) == 0  # glyphs without ink (spaces, padding entries)
        qenc = self.encode_queries(glyph_emb, qidx, qmask, blank)
        out = self.match(feats, qenc)
        out["p"] = feats["p"]
        out["slim8"] = feats["slim8"]
        out["ctx8"] = feats["ctx8"]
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
            "chain": self.chain if self.chain is not None else nn.Identity(),
            "aux": self.aux_key,
        }
        counts = {name: sum(p.numel() for p in m.parameters()) for name, m in groups.items()}
        counts["total"] = sum(p.numel() for p in self.parameters())
        return counts


# parameters that did not exist in checkpoints written before the chain check; they start as an identity
NEW_PARAM_PREFIXES = ("chain.", "aggregator.chain_")


def load_weights(model: nn.Module, state: dict[str, torch.Tensor], what: str = "weights") -> list[str]:
    """Load a state dict, tolerating only the parameters of modules added after the checkpoint was written.

    Those modules are initialised so that the network output is unchanged, so an older checkpoint gives
    exactly its old predictions. Any other missing or unexpected key is an error. Returns the keys that
    kept their fresh initialisation.
    """
    missing, unexpected = model.load_state_dict(state, strict=False)
    bad_missing = [k for k in missing if not k.startswith(NEW_PARAM_PREFIXES)]
    bad_unexpected = [k for k in unexpected if not k.startswith(NEW_PARAM_PREFIXES)]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"{what}: missing keys {bad_missing[:8]}, unexpected keys {bad_unexpected[:8]}")
    if missing:
        log.info("%s: %d parameters not in the checkpoint keep their identity initialisation (%s ...)",
                 what, len(missing), ", ".join(missing[:3]))
    if unexpected:
        log.info("%s: %d checkpoint parameters have no module in this configuration and are dropped (%s ...)",
                 what, len(unexpected), ", ".join(unexpected[:3]))
    return list(missing)


# modules a slimmed student can take over from its teacher: everything on the query side keeps its widths
# (the query encoder runs once per query string, not per frame), and so does the aggregator when a8 / a16 /
# agg_attn_dim are unchanged. The student's backbone then has to deliver the teacher's P, slim8 and ctx8.
INHERIT_PREFIXES = ("query.", "aligner.", "aux_key.", "aux_null", "aggregator.", "chain.")
# ... except the alignment temperature: the teacher's (about 30) fits a converged embedding; a new backbone
# starts with a noisy P, for which that temperature turns the alignment loss into noise. The student starts
# from the configured ``scale_init`` and learns its own.
NOT_INHERITED = ("aligner.log_scale",)


def inherit_weights(model: nn.Module, state: dict[str, torch.Tensor], what: str = "teacher") -> list[str]:
    """Copy every tensor of ``INHERIT_PREFIXES`` whose name and shape agree; returns the copied names."""
    own = model.state_dict()
    take = {k: v for k, v in state.items()
            if k.startswith(INHERIT_PREFIXES) and k not in NOT_INHERITED and k in own and own[k].shape == v.shape}  # fmt: skip
    model.load_state_dict(take, strict=False)
    groups: dict[str, list[int]] = {}
    for k in own:
        if k.startswith(INHERIT_PREFIXES):
            g = groups.setdefault(k.split(".")[0], [0, 0])
            g[0] += k in take
            g[1] += 1
    log.info("inherited from %s: %s", what, ", ".join(f"{k} {a}/{b} tensors" for k, (a, b) in groups.items()))
    return sorted(take)


def build_model(cfg: ModelConfig | dict[str, Any] | None = None) -> QTSModel:
    if not isinstance(cfg, ModelConfig):
        cfg = ModelConfig.from_dict(cfg)
    model = QTSModel(cfg)
    counts = model.param_groups()
    log.info("QTSModel parameters: %s", ", ".join(f"{k}={v / 1e6:.3f}M" for k, v in counts.items()))
    return model
