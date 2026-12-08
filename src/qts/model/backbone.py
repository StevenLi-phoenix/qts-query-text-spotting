"""Query-independent image encoder: YOLO-style CSP stages + top-down FPN, output at stride 4.

Small-text rationale (10 px tall CJK glyphs must stay separable at stride 4):

* No pooling and no stride without a learned 3x3 kernel in front of it, and every stride-2 conv widens
  the channels so that the tensor never holds fewer values than the pixels it replaces: 3 colour values
  x 4 pixels = 12 -> 32 channels at stride 2; 3 x 16 = 48 -> 96 channels at stride 4. The downsampling
  path is therefore information preserving for single-pixel strokes (no aliasing bottleneck), and the
  3x3 / stride-2 kernels overlap, so no pixel is skipped.
* One extra 3x3 at stride 2 (5x5 cells per 10 px glyph) lets the network form stroke detectors before
  the second reduction, and the stride-4 stage is where the depth of the high-resolution path sits:
  2 C2f bottlenecks bottom-up + 2 in the FPN output = 8 3x3 convs at stride 4.
* Receptive field of F4 through the stride-4 path alone: 7 px (stem) + 8 convs x 8 px ~ 70 px, i.e. a
  10-30 px glyph plus its +-2 neighbours (what the context-consistency alignment target needs); larger
  text and whole-word context arrive through the stride-8 / 16 branches of the FPN (several hundred px).
  A 10 px glyph covers 2.5 x 2.5 cells of 128 channels each.
* No stride-32 stage: glyph identity never needs it; the parameters go to stride 4 / 8 instead.
"""

from __future__ import annotations

import torch
from torch import nn

from qts.model.config import ModelConfig
from qts.model.layers import SPPF, C2f, ConvBN, upsample2x


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.stem1 = ConvBN(3, cfg.c2, 3, 2)
        self.stem2 = ConvBN(cfg.c2, cfg.c2, 3, 1)
        self.down4 = ConvBN(cfg.c2, cfg.c4, 3, 2)
        self.b4 = C2f(cfg.c4, cfg.c4, cfg.n4)
        self.down8 = ConvBN(cfg.c4, cfg.c8, 3, 2)
        self.b8 = C2f(cfg.c8, cfg.c8, cfg.n8)
        self.down16 = ConvBN(cfg.c8, cfg.c16, 3, 2)
        self.b16 = C2f(cfg.c16, cfg.c16, cfg.n16)
        self.sppf = SPPF(cfg.c16)
        self.lat8 = C2f(cfg.c16 + cfg.c8, cfg.f8, cfg.nf8, shortcut=False)
        self.lat4 = C2f(cfg.f8 + cfg.c4, cfg.f4, cfg.nf4, shortcut=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (F4, F8, F16); F8 / F16 are kept for the stage-2 temporal module."""
        x4 = self.b4(self.down4(self.stem2(self.stem1(x))))
        x8 = self.b8(self.down8(x4))
        f16 = self.sppf(self.b16(self.down16(x8)))
        f8 = self.lat8(torch.cat([upsample2x(f16), x8], 1))
        f4 = self.lat4(torch.cat([upsample2x(f8), x4], 1))
        return f4, f8, f16
