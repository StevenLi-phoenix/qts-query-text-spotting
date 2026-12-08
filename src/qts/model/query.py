"""Query encoder: canonical glyph bitmaps -> glyph CNN -> small transformer -> per-character tokens."""

from __future__ import annotations

import torch
from torch import nn

from qts.model.config import GLYPH_SIZE, ModelConfig
from qts.model.layers import ConvBN, SeqAttnBlock


class GlyphCNN(nn.Module):
    """32x32 glyph bitmap -> embedding. Shared by every character of every query (no fixed charset)."""

    def __init__(self, widths: tuple[int, int, int], out_dim: int) -> None:
        super().__init__()
        w0, w1, w2 = widths
        self.net = nn.Sequential(
            ConvBN(1, w0, 3, 2),  # 16x16
            ConvBN(w0, w0, 3),
            ConvBN(w0, w1, 3, 2),  # 8x8
            ConvBN(w1, w1, 3),
            ConvBN(w1, w2, 3, 2),  # 4x4
            ConvBN(w2, w2, 3),
        )
        self.fc = nn.Linear(w2 * (GLYPH_SIZE // 8) ** 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, glyphs: torch.Tensor) -> torch.Tensor:
        """``glyphs`` (U, 1, 32, 32) uint8 or float in [0, 1] -> (U, out_dim)."""
        if glyphs.dtype == torch.uint8:
            glyphs = glyphs.float() * (1.0 / 255.0)
        # The number of unique glyphs changes every batch; with cudnn.benchmark on, each new batch size
        # would trigger a fresh algorithm search for every conv here (hundreds of ms per step).
        with torch.backends.cudnn.flags(enabled=True, benchmark=False):
            x = self.net((glyphs - 0.2) * 3.0)
        return self.norm(self.fc(x.flatten(1)))


class QueryEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.tok_dim
        self.max_len = cfg.max_len
        self.glyph = GlyphCNN(cfg.glyph_widths, d)
        # index from the start, index from the end, and the query length: the aggregator has to tell
        # "first" and "last" character apart from the middle to check that a match is complete
        self.pos_f = nn.Embedding(cfg.max_len, d)
        self.pos_b = nn.Embedding(cfg.max_len, d)
        self.len_emb = nn.Embedding(cfg.max_len + 1, d)
        self.blocks = nn.ModuleList(
            SeqAttnBlock(d, cfg.tok_heads, sdpa=cfg.use_sdpa) for _ in range(cfg.tok_layers)
        )
        self.norm = nn.LayerNorm(d)
        for emb in (self.pos_f, self.pos_b, self.len_emb):
            nn.init.normal_(emb.weight, std=0.02)

    def forward(
        self, glyph_emb: torch.Tensor, qidx: torch.Tensor, qmask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """glyph_emb (U, d); qidx (B, K, L) indices into it; qmask (B, K, L) True on real characters.

        Returns tokens (B, K, L, d) and the global query vector (B, K, d). Rows whose mask is all False
        (padding queries) are encoded as a single blank token so that no attention row is empty.
        """
        b, k, length = qidx.shape
        mask = qmask.reshape(b * k, length).clone()
        mask[:, 0] |= ~mask.any(1)
        qlen = mask.sum(1)  # (BK,)
        pos = torch.arange(length, device=qidx.device)
        back = (qlen[:, None] - 1 - pos[None, :]).clamp(min=0)
        t = glyph_emb[qidx.reshape(b * k, length)]
        t = t + self.pos_f(pos)[None] + self.pos_b(back) + self.len_emb(qlen)[:, None, :]
        t = t * mask[..., None].to(t.dtype)
        for blk in self.blocks:
            t = blk(t, mask)
        t = self.norm(t) * mask[..., None].to(t.dtype)
        q = t.sum(1) / qlen[:, None].to(t.dtype)
        return t.view(b, k, length, -1), q.view(b, k, -1)
