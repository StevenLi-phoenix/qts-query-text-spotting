"""Export form of the network for one query: ONE static graph, frame + query tokens -> match / geometry maps.

Same weights and the same function as ``QTSModel.encode_image`` + ``QTSModel.match`` (tests/model/test_export.py),
written so that an accelerator runtime keeps everything on the device:

* frame encoder and query head live in one graph. With two graphs the per-cell embedding P (128 x H/4 x W/4
  values), ``slim8`` and ``ctx8`` travel through host memory on every frame; on a Mac mini M4 (Core ML fp16,
  Neural Engine) that transfer, not the head's arithmetic, was most of the head's time;
* the alignment is two 1x1 convolutions whose weights are the query keys / values and a softmax over the
  channel (character) axis: every tensor stays (1, C, H, W), there is no axis of H*W cells and no gather;
* the shape of the query (its length, which characters are padding or have no ink) is fixed when the graph
  is built: masks, index features and the chain recursion become constants. The graph then serves every
  query of that shape; ``tok`` / ``q`` stay inputs. (A variant with the masks as float inputs agreed in
  float32 but not in half precision on the Neural Engine, so it is not offered.)
* the chain check is the plain 2 x L recursion (no length bucketing, no tensor above rank 5).

Measured on the M4 Neural Engine (current network with chain check, 16-character query, median ms per frame):
two graphs 13.7 + 8.9 = 22.6 at 1280x736 and 6.9 + 4.1 = 11.0 at 960x544; this graph 14.1 and 7.3.

Only ``tok`` / ``q`` (the cached output of ``QTSModel.encode_queries``, once per query string) depend on the
query; they are inputs of the graph.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from qts.model.chain import _EPS, _U_MAX, N_SCALES
from qts.model.qts import QTSModel


def _chain_maps(att: torch.Tensor, use: torch.Tensor, qlen: int, radius: int, length: int | None = None) -> tuple[torch.Tensor, ...]:
    """``qts.model.chain.chain_maps`` for one query of constant shape: att (1, L, h, w), use (1, L, 1, 1) bool."""
    length = int(att.shape[1]) if length is None else length  # a constant when given (traced shape reads do not convert)
    k = 2 * radius + 1
    supp = torch.where(use, att, torch.ones_like(att))  # spaces and padding pass through
    one = torch.ones_like(att[:, :1])
    prefix, suffix = [], []
    r = one
    for i in range(length):
        r = torch.minimum(supp[:, i : i + 1], F.max_pool2d(r, k, 1, radius))
        prefix.append(r)
    s = one
    for i in range(length - 1, -1, -1):
        s = torch.minimum(supp[:, i : i + 1], F.max_pool2d(s, k, 1, radius))
        suffix.append(s)
    use_f = use.to(att.dtype)
    r_all = torch.cat(prefix, 1) * use_f
    s_all = torch.cat(suffix[::-1], 1) * use_f
    m = torch.minimum(r_all, s_all).amax(1, keepdim=True)
    idx = torch.arange(length, dtype=att.dtype).view(1, length, 1, 1)
    denom = float(max(qlen, 1))
    p_prog = (r_all * ((idx + 1.0) / denom)).amax(1, keepdim=True)
    s_prog = (s_all * ((qlen - idx) / denom).clamp(min=0.0)).amax(1, keepdim=True)
    return m, p_prog, s_prog  # each (1, 1, h, w)


class SingleQueryGraph(nn.Module):
    """image (1, 3, H, W) float 0..255, tok (1, 1, L, tok_dim), q (1, 1, tok_dim) -> (1, 13, H/4, W/4): match
    logit + 12 geometry channels.

    ``qmask`` / ``qink`` (L,) bool give the shape of the query the graph is built for (real characters first;
    ``qink`` False for spaces); by default all ``length`` characters are real and inked. H and W are multiples
    of 32. Trace it (``torch.jit.trace``) with example inputs of the wanted size.
    """

    def __init__(
        self, model: QTSModel, length: int, qmask: torch.Tensor | None = None, qink: torch.Tensor | None = None,
        size: tuple[int, int] | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.length = length
        # (H, W) of the input image when known: the stride-8 grid size becomes a Python constant instead of a traced
        # shape read (coremltools 9 cannot convert ``int()`` of a traced size)
        self.hw8 = (size[0] // 8, size[1] // 8) if size is not None else None
        qmask = torch.ones(length, dtype=torch.bool) if qmask is None else qmask.reshape(length).bool()
        qink = qmask if qink is None else qink.reshape(length).bool()
        self.register_buffer("qmask", qmask, persistent=False)
        self.register_buffer("use", (qmask & qink).view(1, length, 1, 1), persistent=False)
        self.register_buffer("pos", model.aligner._pos_feats(qmask.view(1, 1, length))[0, 0], persistent=False)  # (L, 4)
        self.register_buffer("pad", (qmask.float().view(1, length, 1, 1) - 1.0) * 1e4, persistent=False)
        self.qlen = int(qmask.sum())

    def forward(self, image: torch.Tensor, tok: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return self.head(*encode_frame(self.model, image), tok[0, 0], q.reshape(1, -1))

    def head(self, p_hat: torch.Tensor, slim8: torch.Tensor, ctx8: torch.Tensor, t: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """The query part on top of ``encode_frame``: t (L, tok_dim) is this query's ``tok``, q (1, tok_dim)."""
        m, length = self.model, self.length
        al = m.aligner
        # ---- alignment: 1x1 convolutions with the query as weights, softmax over (characters + null)
        vals = torch.cat([al.val(t), self.pos.to(t.dtype)], -1)  # (L, value_dim + 4); index features are zero on padding
        s = al.scale()
        keys = F.normalize(al.key(t), dim=-1, eps=1e-6) * s
        n_hat = F.normalize(al.null, dim=0, eps=1e-6) * s
        lg = F.conv2d(p_hat, torch.cat([keys, n_hat[None]], 0)[:, :, None, None])  # (1, L + 1, h, w)
        char = lg[:, :length] + self.pad.to(lg.dtype)  # padded characters drop out (0 for real ones)
        null = (lg[:, length:] + al.null_bias).clamp(-60.0, 60.0)
        att = torch.softmax(torch.cat([char, null], 1), dim=1)[:, :length]  # (1, L, h, w)
        x = torch.cat([F.conv2d(att, vals.t()[:, :, None, None]), att.sum(1, keepdim=True)], 1)  # last channel = 1 - null
        x8 = F.pixel_unshuffle(x, 2)
        # ---- chain check (2 scales on the stride-8 grid)
        feats = None
        if m.chain is not None:
            ch = m.chain
            att8 = F.max_pool2d(att, 2)
            h8, w8 = self.hw8 if self.hw8 is not None else (int(att8.shape[-2]), int(att8.shape[-1]))
            use, qlen = self.use, self.qlen
            fine = F.max_pool2d(torch.cat(_chain_maps(att8, use, qlen, ch.radius, length), 1), 3, 1, 1)  # (1, 3, h8, w8)
            odd = bool(h8 % 2 or w8 % 2)
            coarse = torch.cat(_chain_maps(F.max_pool2d(att8, 2, 2, ceil_mode=odd), use, qlen, ch.radius, length), 1)
            coarse = F.interpolate(F.max_pool2d(coarse, 3, 1, 1), scale_factor=2.0, mode="nearest")[:, :, :h8, :w8]
            mm = torch.cat([fine[:, :1], coarse[:, :1]], 1)  # (1, 2, h8, w8): M per scale
            temp = ch.log_temp.exp().clamp(0.2, 5.0).view(1, N_SCALES, 1, 1)
            u = ((torch.log(mm + _EPS) - ch.bounded_log_theta().view(1, N_SCALES, 1, 1)) / temp).clamp(-_U_MAX, _U_MAX)
            feats = torch.cat([mm, u / _U_MAX, fine[:, 1:2], coarse[:, 1:2], fine[:, 2:3], coarse[:, 2:3]], 1)
        return m.aggregator(x8, slim8, ctx8, q, feats)


def encode_frame(model: QTSModel, image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Frame encoder of the export graphs: image (1, 3, H, W) float 0..255 -> (p_hat, slim8, ctx8)."""
    m = model
    f4, f8, _ = m.backbone((image * (1.0 / 255.0) - 0.45) * 4.0)
    p = m.embed(f4)
    p = p / p.abs().amax(1, keepdim=True).clamp_min(1e-4)  # largest component 1: the squares are safe in fp16
    # same floor as QTSModel.encode_image: a cell whose embedding is exactly zero would give 0 / 0 = NaN
    p_hat = p / torch.sqrt((p * p).sum(1, keepdim=True)).clamp_min(1e-4)
    slim8 = m.slim8(F.pixel_unshuffle(m.slim4(f4), 2))
    return p_hat, slim8, m.ctx8(f8)


class MultiQueryGraph(nn.Module):
    """A fixed SET of queries in ONE static graph: the frame encoder runs once, then one ``SingleQueryGraph`` head per
    query, all on the device. image (1, 3, H, W) float 0..255, tok (1, K, Lmax, tok_dim) (query k in its first L_k
    rows), q (1, K, tok_dim) -> (1, 13 * K, H/4, W/4): query k owns channels 13k .. 13k + 12 (match logit + geometry).

    ``shapes`` is one ``(length, qmask, qink)`` per query, as for ``SingleQueryGraph``. Every head is the
    single-query function (same ops, same constants), so query k of this graph equals ``SingleQueryGraph`` for it.
    Built for a query list that changes rarely (a word list): the frame encoder, most of the time of a single-query
    graph, is paid once instead of K times, and nothing leaves the Neural Engine between the encoder and the heads.
    """

    def __init__(
        self, model: QTSModel, shapes: list[tuple[int, torch.Tensor | None, torch.Tensor | None]], size: tuple[int, int] | None = None
    ) -> None:
        super().__init__()
        if not shapes:
            raise ValueError("MultiQueryGraph needs at least one query shape")
        self.model = model
        self.heads = nn.ModuleList(SingleQueryGraph(model, length, qmask, qink, size) for length, qmask, qink in shapes)
        self.lengths = [h.length for h in self.heads]

    def forward(self, image: torch.Tensor, tok: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p_hat, slim8, ctx8 = encode_frame(self.model, image)
        outs = [h.head(p_hat, slim8, ctx8, tok[0, k, : self.lengths[k]], q[0, k : k + 1]) for k, h in enumerate(self.heads)]
        return torch.cat(outs, 1)
