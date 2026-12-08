"""Building blocks. Only plain conv / BN / SiLU / matmul / softmax / pixel(un)shuffle: all run on MPS and CoreML."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def upsample2x(x: torch.Tensor) -> torch.Tensor:
    """Nearest-neighbour x2 upsampling that keeps dtype and memory format.

    ``F.interpolate`` is promoted to float32 under autocast, which silently turns everything downstream
    of an FPN merge into float32 (twice the memory, extra casts); expand + reshape does not.
    Width and height are doubled one after the other so that no tensor has more than five dimensions
    (the limit of Core ML).
    """
    if torch.jit.is_tracing():  # export (no autocast there): one native nearest-neighbour op, same values
        return F.interpolate(x, scale_factor=2.0, mode="nearest")
    n, c, h, w = x.shape
    if x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
        y = x.permute(0, 2, 3, 1)  # (n, h, w, c) view of the channels-last storage
        y = y[:, :, :, None, :].expand(n, h, w, 2, c).reshape(n, h, 2 * w, c)
        y = y[:, :, None, :, :].expand(n, h, 2, 2 * w, c).reshape(n, 2 * h, 2 * w, c)
        return y.permute(0, 3, 1, 2)
    y = x[:, :, :, :, None].expand(n, c, h, w, 2).reshape(n, c, h, 2 * w)
    return y[:, :, :, None, :].expand(n, c, h, 2, 2 * w).reshape(n, c, 2 * h, 2 * w)


class ConvBN(nn.Module):
    """Conv2d + BatchNorm + SiLU (``act=False`` leaves it linear)."""

    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, g: int = 1, act: bool = True) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        # not in-place: SiLU's backward needs its input, an in-place call would clone it first
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    def __init__(self, c: int, shortcut: bool = True) -> None:
        super().__init__()
        self.cv1 = ConvBN(c, c, 3)
        self.cv2 = ConvBN(c, c, 3)
        self.add = shortcut

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C2f(nn.Module):
    """CSP block with every bottleneck output concatenated (YOLOv8 ``C2f``)."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = True) -> None:
        super().__init__()
        self.c = c2 // 2
        self.cv1 = ConvBN(c1, 2 * self.c, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, shortcut) for _ in range(n))
        self.cv2 = ConvBN((2 + n) * self.c, c2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        for m in self.m:
            y.append(m(y[-1]))
        return self.cv2(torch.cat(y, 1))


class SPPF(nn.Module):
    def __init__(self, c: int, k: int = 5) -> None:
        super().__init__()
        self.cv1 = ConvBN(c, c // 2, 1)
        self.cv2 = ConvBN(c * 2, c, 1)
        self.pool = nn.MaxPool2d(k, 1, k // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.pool(x)
        y2 = self.pool(y1)
        return self.cv2(torch.cat([x, y1, y2, self.pool(y2)], 1))


def _attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None, sdpa: bool) -> torch.Tensor:
    """(B, h, Nq, d) x (B, h, Nk, d) -> (B, h, Nq, d). ``mask`` is boolean, True = may attend."""
    if sdpa:
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    w = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(q.shape[-1]))
    if mask is not None:
        w = w.masked_fill(~mask, -1e4)
    return torch.matmul(torch.softmax(w.float(), dim=-1).to(v.dtype), v)


def rope_table(
    h: int, w: int, dim_head: int, device: torch.device, step: float = 1.0, base: float = 100.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin tables of shape (h*w, dim_head/2): first half of the pairs encodes x, second half y.

    Rotary encoding makes attention a function of token *offsets*, so a model trained on 640x640 crops
    behaves the same on a full 1280x720 frame (absolute encodings would see unseen positions there).
    """
    n = dim_head // 4
    freqs = base ** (-torch.arange(n, device=device, dtype=torch.float32) / n)
    ys = (torch.arange(h, device=device, dtype=torch.float32) + 0.5) * step
    xs = (torch.arange(w, device=device, dtype=torch.float32) + 0.5) * step
    ang_x = xs[None, :, None].expand(h, w, 1) * freqs
    ang_y = ys[:, None, None].expand(h, w, 1) * freqs
    ang = torch.cat([ang_x, ang_y], -1).reshape(h * w, 2 * n)
    return ang.cos(), ang.sin()


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the (first half, second half) channel pairs of ``t`` (B, h, N, d)."""
    a, b = t.chunk(2, -1)
    cos, sin = cos.to(t.dtype), sin.to(t.dtype)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


class GlobalAttnBlock(nn.Module):
    """Pre-norm transformer block over a feature map with 2-D rotary position encoding."""

    def __init__(self, dim: int, heads: int, sr: int = 1, mlp_ratio: float = 2.0, sdpa: bool = True) -> None:
        super().__init__()
        assert dim % heads == 0 and (dim // heads) % 4 == 0, "head dim must be divisible by 4 for 2-D RoPE"
        self.heads, self.sr, self.sdpa = heads, sr, sdpa
        self.norm1 = nn.LayerNorm(dim)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))
        # start close to identity so the conv path trains first
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        nn.init.zeros_(self.mlp[2].weight)
        nn.init.zeros_(self.mlp[2].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        hd = c // self.heads
        t = x.flatten(2).transpose(1, 2)  # (B, N, C)
        tn = self.norm1(t)
        q = self.q(tn).view(b, h * w, self.heads, hd).transpose(1, 2)
        cos_q, sin_q = rope_table(h, w, hd, x.device)
        if self.sr > 1:
            src = tn.transpose(1, 2).reshape(b, c, h, w)
            src = F.avg_pool2d(src, self.sr, self.sr, ceil_mode=True)
            hk, wk = src.shape[-2:]
            src = src.flatten(2).transpose(1, 2)
            cos_k, sin_k = rope_table(hk, wk, hd, x.device, step=float(self.sr))
        else:
            src, cos_k, sin_k = tn, cos_q, sin_q
        k, v = self.kv(src).view(b, src.shape[1], 2, self.heads, hd).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, cos_q, sin_q)
        k = apply_rope(k, cos_k, sin_k)
        a = _attend(q, k, v, None, self.sdpa).transpose(1, 2).reshape(b, h * w, c)
        t = t + self.proj(a)
        t = t + self.mlp(self.norm2(t))
        return t.transpose(1, 2).reshape(b, c, h, w)


class SeqAttnBlock(nn.Module):
    """Pre-norm transformer block over a padded token sequence (query encoder)."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0, sdpa: bool = True) -> None:
        super().__init__()
        self.heads, self.sdpa = heads, sdpa
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.SiLU(), nn.Linear(hidden, dim))

    def forward(self, t: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``t`` (N, L, C); ``mask`` (N, L) bool with at least one True per row."""
        n, length, c = t.shape
        q, k, v = self.qkv(self.norm1(t)).view(n, length, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        a = _attend(q, k, v, mask[:, None, None, :], self.sdpa).transpose(1, 2).reshape(n, length, c)
        t = t + self.proj(a)
        return t + self.mlp(self.norm2(t))
