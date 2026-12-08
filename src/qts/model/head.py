"""Query-conditioned part: per-pixel alignment to the query characters, then the per-query aggregator.

Everything here exists once per (image, query), so the code is written around memory: the alignment runs
on a packed token axis, the fused stride-4 map is produced directly in pixel-unshuffled (stride-8) layout,
and the aggregator never holds a per-query activation at stride 4 except its final output.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from qts.model.chain import CHAIN_CHANNELS
from qts.model.config import N_GEO, ModelConfig
from qts.model.layers import GlobalAttnBlock, upsample2x

N_POS = 4  # hand-made index features appended to the token values (see Aligner._pos_feats)


def pack_tokens(qmask: torch.Tensor) -> dict[str, torch.Tensor]:
    """Pack the real characters of the K queries of each image into one token axis.

    Queries are padded to L (up to 64) but are mostly far shorter; the alignment works on the packed axis
    T = max over the batch of (sum of query lengths per image) instead of K * L.

    qmask (B, K, L) -> order (B, T) indices into the flattened (K * L) axis, tmask (B, T) validity,
    seg (B, T) query id, pos (B, T) character index, member (B, K, T) float one-hot membership.
    """
    b, k, length = qmask.shape
    flat = qmask.reshape(b, k * length)
    identity = k == 1 or bool(flat.all())
    if identity:
        # nothing to pack: a single query (padded to a fixed length or not) or unpadded queries. No sort, no
        # gather, no data-dependent shape: this is the static path used for export. Padded characters stay
        # on the token axis and are removed by the zero columns of ``member``.
        order = torch.arange(k * length, device=qmask.device).expand(b, k * length)
        tmask = flat
    else:
        t = max(int(flat.sum(1).max().item()), 1)
        order = torch.argsort((~flat).to(torch.uint8), dim=1, stable=True)[:, :t]
        tmask = torch.gather(flat, 1, order)
    seg = torch.div(order, length, rounding_mode="floor")
    pos = order - seg * length
    member = F.one_hot(seg, k).transpose(1, 2).float() * tmask[:, None, :].float()
    return {"order": order, "tmask": tmask, "seg": seg, "pos": pos, "member": member, "identity": identity}


def fold_index(h: int, w: int, device: torch.device) -> torch.Tensor:
    """(h*w,) long: position of stride-4 cell ``y * w + x`` on the folded pixel axis used by the aligner.

    The folded axis is ordered (sub-cell, stride-8 cell) with sub-cell = (y % 2) * 2 + (x % 2), i.e. the
    layout that turns a matmul output straight into ``pixel_unshuffle`` channels without a copy.
    """
    ys = torch.arange(h, device=device)[:, None]
    xs = torch.arange(w, device=device)[None, :]
    sub = (ys % 2) * 2 + (xs % 2)
    cell = (ys // 2) * (w // 2) + xs // 2
    return (sub * ((h // 2) * (w // 2)) + cell).reshape(-1)


class Aligner(nn.Module):
    """A[k, i, y, x] = scale * cos(P[y, x], key[k, i]), plus a null slot; softmax over (len_k + 1).

    The null logit is ``scale * cos(P, n) + null_bias`` with a learned direction ``n``: background pixels
    can point at ``n`` while a text pixel whose glyph is not in the query loses to the null slot through the
    learned ``null_bias`` margin (a separate bias on the character logits would be redundant: the softmax
    is shift invariant). The per-query softmax is evaluated on the packed token axis with one batched
    matmul against the membership matrix. Before the exponential every cell's logits are shifted by their
    maximum over (all characters, null), which the softmax of each query does not see: the exponentials then
    lie in (0, 1] and the same code is exact in half precision (exp(scale_max) alone would overflow it).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.max_len = cfg.max_len
        self.scale_max = cfg.scale_max
        self.key = nn.Linear(cfg.tok_dim, cfg.embed_dim)
        self.val = nn.Linear(cfg.tok_dim, cfg.value_dim)
        self.null = nn.Parameter(torch.randn(cfg.embed_dim) * 0.1)
        self.log_scale = nn.Parameter(torch.tensor(math.log(cfg.scale_init)))
        self.null_bias = nn.Parameter(torch.tensor(float(cfg.null_bias_init)))
        self.out_channels = cfg.value_dim + N_POS + 1  # per stride-4 cell; x4 after folding to stride 8

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=self.scale_max)

    def _pos_feats(self, qmask: torch.Tensor) -> torch.Tensor:
        """(B, K, L, 4): index / max_len, index / (len - 1), is-first, is-last. Zero on padding."""
        length = qmask.shape[-1]
        qlen = qmask.sum(-1, keepdim=True).clamp(min=1).float()
        idx = torch.arange(length, device=qmask.device, dtype=torch.float32).expand_as(qmask)
        rel = torch.where(qlen > 1, idx / (qlen - 1).clamp(min=1), torch.full_like(idx, 0.5))
        feats = torch.stack([idx / self.max_len, rel, (idx == 0).float(), (idx == qlen - 1).float()], -1)
        return feats * qmask[..., None].float()

    def forward(
        self, p_hat: torch.Tensor, tok: torch.Tensor, qmask: torch.Tensor, want_att8: bool = False
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
        """p_hat (B, D, H, W) unit-norm; tok (B, K, L, d); qmask (B, K, L).

        ``want_att8`` adds ``att8`` (B, T, H/2 * W/2) to the returned packing: the attention of every query
        character, max over the 2x2 stride-4 cells of each stride-8 cell (input of the chain check).

        Returns the packed alignment (``logits`` (B, T, HW) and ``null`` (B, HW) on the folded pixel axis,
        see ``fold_index``, plus the packing) and the fused per-query map already folded to stride 8:
        (B*K, 4 * (value_dim + 5), H/2, W/2) = pixel_unshuffle of
        [sum_i attn_i * value_i, soft index features (index, relative index, first, last), 1 - null].
        """
        b, d, h, w = p_hat.shape
        k, length = qmask.shape[1:]
        h8, w8 = h // 2, w // 2
        n = h * w
        pack = pack_tokens(qmask)
        order, member = pack["order"], pack["member"]
        t = order.shape[1]
        tok_p = torch.gather(tok.reshape(b, k * length, -1), 1, order[..., None].expand(-1, -1, tok.shape[-1]))
        pos_p = torch.gather(
            self._pos_feats(qmask).reshape(b, k * length, N_POS), 1, order[..., None].expand(-1, -1, N_POS)
        )
        ones = torch.ones(b, t, 1, device=tok.device)
        vals = torch.cat([self.val(tok_p).float(), pos_p, ones], -1)  # (B, T, C); last channel -> 1 - null
        c = vals.shape[-1]
        s = self.scale().float()
        keys = F.normalize(self.key(tok_p).float(), dim=-1, eps=1e-6) * s  # (B, T, D)
        pf = F.pixel_unshuffle(p_hat, 2).reshape(b, d, n)  # folded pixel axis: (sub-cell, stride-8 cell)
        logits = torch.bmm(keys.to(pf.dtype), pf)  # (B, T, N); half precision under autocast
        n_hat = F.normalize(self.null.float(), dim=0, eps=1e-6) * s
        null = torch.matmul(n_hat.to(pf.dtype).view(1, 1, d), pf).squeeze(1).float() + self.null_bias  # (B, N)
        null = null.clamp(-60.0, 60.0)  # null_bias is unbounded: keep exp() finite in float32 whatever it learns
        with torch.autocast(p_hat.device.type, enabled=False):
            lf = logits.float()
            shift = torch.maximum(lf.amax(1), null)  # (B, N): the same for every query of the image
            e = torch.exp(lf - shift[:, None, :])  # padded tokens are removed by the zero columns of ``member``
            mix = (member[:, :, None, :] * vals.transpose(1, 2)[:, None, :, :]).reshape(b, k * c, t)
            num = torch.bmm(mix, e).view(b, k, c, n)
            inv = 1.0 / (num[:, :, c - 1] + torch.exp(null - shift)[:, None, :])  # 1 / (sum_i e_i + e_null)
            x = num * inv[:, :, None, :]
            att8 = None
            if want_att8:
                inv_tok = torch.bmm(member.transpose(1, 2), inv)  # (B, T, N): 1 / denominator of the token's query
                att8 = (e * inv_tok).view(b, t, 4, h8 * w8).amax(2)
        x8 = x.view(b * k, c, 4, h8, w8).reshape(b * k, c * 4, h8, w8)
        pack = dict(pack, logits=logits, null=null)
        if att8 is not None:
            pack["att8"] = att8
        return pack, x8


class _Conv(nn.Sequential):
    """Conv + BN (+ in-place ReLU). ReLU, not SiLU, in the per-query path: its backward needs no extra
    copy of the activation, which matters when every tensor exists once per query."""

    def __init__(self, c1: int, c2: int, k: int = 1, g: int = 1, act: bool = True, bn: bool = True) -> None:
        layers: list[nn.Module] = [nn.Conv2d(c1, c2, k, 1, k // 2, groups=g, bias=not bn)]
        if bn:
            layers.append(nn.BatchNorm2d(c2))
        if act:
            layers.append(nn.ReLU(inplace=True))
        super().__init__(*layers)


class _Sep(nn.Module):
    """Residual depthwise-separable conv (no normalisation between depthwise and pointwise)."""

    def __init__(self, c: int, k: int = 5) -> None:
        super().__init__()
        self.dw = nn.Conv2d(c, c, k, 1, k // 2, groups=c, bias=False)
        self.pw = _Conv(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pw(self.dw(x))


def _add_shared(x: torch.Tensor, shared: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
    """Per-query map (B*K, C, H, W) + per-image map (B, C, H, W) (+ per-query channel bias (B*K, C)).

    Out of place on purpose: an in-place add through a batch-splitting view makes autograd insert
    CopySlices (a clone of the whole per-query tensor).
    """
    k = x.shape[0] // shared.shape[0]
    y = x + shared.repeat_interleave(k, 0)
    if bias is not None:
        y = y.add_(bias.to(y.dtype)[:, :, None, None])
    return y


class Aggregator(nn.Module):
    """Decides, per query, where the *whole* string is present and regresses its quadrilateral.

    Input is the fused alignment map folded losslessly to stride 8. Separable convs at stride 8 / 16 check
    local index continuity (i followed by i+1, nothing missing); global self-attention over the folded
    stride-16 map propagates "this line is complete / is broken somewhere" across the frame (2-D rotary
    encoding: no assumption on text direction, spacing or perspective). The output is unfolded back to
    stride 4 by pixel-shuffle, with the raw folded alignment and the query-independent fine features added
    right before the output layer so that sub-cell positions (line edges, first / last character) survive.
    """

    def __init__(self, cfg: ModelConfig, in_ch: int) -> None:
        super().__init__()
        self.fold = cfg.agg_attn_fold
        cin = in_ch * 4
        self.in8 = _Conv(cin, cfg.a8, 1, act=False)
        self.qb8 = nn.Linear(cfg.tok_dim, cfg.a8)
        self.down8 = nn.Sequential(*[_Sep(cfg.a8, 5) for _ in range(cfg.na8)])
        self.in16 = _Conv(cfg.a8 * 4, cfg.a16, 1, act=False)
        self.qb16 = nn.Linear(cfg.tok_dim, cfg.a16)
        self.pre16 = _Sep(cfg.a16, 5)
        self.attn_in = nn.Conv2d(cfg.a16 * self.fold**2, cfg.agg_attn_dim, 1)
        self.attn = nn.Sequential(
            *[GlobalAttnBlock(cfg.agg_attn_dim, cfg.agg_heads, sdpa=cfg.use_sdpa) for _ in range(cfg.agg_attn_layers)]
        )
        self.attn_out = nn.Conv2d(cfg.agg_attn_dim, cfg.a16 * self.fold**2, 1)
        nn.init.zeros_(self.attn_out.weight)
        nn.init.zeros_(self.attn_out.bias)
        self.post16 = _Sep(cfg.a16, 5)
        self.up8 = _Conv(cfg.a16, cfg.a8, 1)
        self.post8 = _Sep(cfg.a8, 5)
        self.skip8 = nn.Conv2d(cin, cfg.a8, 1)
        self.out = nn.Conv2d(cfg.a8, (1 + N_GEO) * 4, 1)
        self.use_chain = cfg.chain
        if cfg.chain:
            # correction of the match logit from the explicit chain evidence; the last layer starts at zero
            self.chain_in = nn.Conv2d(CHAIN_CHANNELS, cfg.chain_dim, 3, 1, 1)
            self.chain_feat = nn.Conv2d(cfg.a8, cfg.chain_dim, 1)
            self.chain_out = nn.Conv2d(cfg.chain_dim, 4, 1)
            nn.init.zeros_(self.chain_out.weight)
            nn.init.zeros_(self.chain_out.bias)
        nn.init.normal_(self.out.weight, std=0.01)
        nn.init.zeros_(self.out.bias)
        with torch.no_grad():
            self.out.bias[:4] = -math.log((1 - 0.01) / 0.01)  # match prior 1 %: no initial flood of positives
        for fc in (self.qb8, self.qb16):
            nn.init.zeros_(fc.weight)
            nn.init.zeros_(fc.bias)

    def forward(
        self, x8in: torch.Tensor, slim8: torch.Tensor, ctx8: torch.Tensor, q: torch.Tensor, chain: torch.Tensor | None = None
    ) -> torch.Tensor:
        """x8in (BK, C, H8, W8); slim8, ctx8 (B, a8, H8, W8); q (BK, d); chain (BK, 8, H8, W8) or None
        -> (BK, 13, 2*H8, 2*W8)."""
        x8 = F.relu_(_add_shared(self.in8(x8in), ctx8, self.qb8(q)))
        x8 = self.down8(x8)
        x16 = self.in16(F.pixel_unshuffle(x8, 2))
        x16 = F.relu(x16 + self.qb16(q).to(x16.dtype)[:, :, None, None])
        x16 = self.pre16(x16)
        if len(self.attn) > 0:
            g = self.attn_in(F.pixel_unshuffle(x16, self.fold) if self.fold > 1 else x16)
            g = self.attn_out(self.attn(g))
            x16 = x16 + (F.pixel_shuffle(g, self.fold) if self.fold > 1 else g)
        x16 = self.post16(x16)
        y8 = self.post8(x8 + upsample2x(self.up8(x16)))
        y8 = F.relu_(_add_shared(y8 + self.skip8(x8in), slim8))
        out = self.out(y8)
        if self.use_chain and chain is not None:
            hid = F.relu(self.chain_in(chain.to(y8.dtype)) + self.chain_feat(y8))
            out = torch.cat([out[:, :4] + self.chain_out(hid), out[:, 4:]], 1)  # channels 0..3 = match sub-cells
        return F.pixel_shuffle(out, 2)
