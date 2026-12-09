"""Explicit in-order coverage check ("chain") for one query: does every inked character occur, in order,
along one text line?

Why it exists. The learned aggregator scores a line by roughly the *share* of query characters it finds:
a single wrong character lowers the score of a 20-character line by a few percent, uniformly along the
line, so near-miss strings stay above threshold on long queries. The alignment itself is not the problem:
at the wrong glyph the attention to the expected query index is ~0.02 against ~0.7 for a right glyph.
What is missing is an aggregation in which the weakest character decides, independent of length.

What it computes (all maps at stride 8, per query, plain max-pool / min / max only):

    R_i(x) = min(a_i(x), dilate(R_{i-1})(x))      prefix chain: characters 0..i found in order, ending at x
    S_i(x) = min(a_i(x), dilate(S_{i+1})(x))      suffix chain: characters i..L-1 found in order, starting at x
    M(x)   = max_i min(R_i(x), S_i(x))            bottleneck of the best complete chain through x

``a_i`` is the attention of the alignment to query character ``i`` (max over the 2x2 stride-4 cells);
characters without ink pass through (support 1) and only widen the reach. With the (max, min) semiring
the value never decays with length: M equals the attention of the weakest character of the best in-order
chain, be the query 3 or 64 characters long. One character that is not on the line breaks every chain
through it and M drops to the residual attention at that place, on the whole line at once.

The module returns, at two scales (``chain_stack``), M, the chain logit ``u = (log M - log theta) / T``
with learned threshold and temperature, and how far the prefix / suffix chains got (useful where a
complete chain is impossible by construction: occlusion, frame border, a sentence wrapped over two
lines). A small head in the aggregator turns these into a correction of the match logit; that head starts
at zero, so the network output is unchanged until it is trained.
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn.functional as F
from torch import nn

N_SCALES = 2
CHAIN_CHANNELS = 4 * N_SCALES
_EPS = 1e-4
_U_MAX = 6.0
# bounds of the learned 'complete chain' threshold on the bottleneck attention: it can neither run away to a
# value no chain reaches nor collapse to one every chain passes
_THETA_MIN, _THETA_MAX = 2e-3, 0.5


def chain_maps(
    att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """att (N, L, H, W) in [0, 1]; ink (N, L) bool; qlen (N,) -> M, prefix progress, suffix progress (N, H, W).

    Progress maps: largest fraction of the query that an in-order chain covers when it ends (prefix) or
    starts (suffix) at the cell, weighted by the chain's bottleneck.

    Two ops per character and direction (max-pool, minimum). Positions past the end of a shorter query
    need no special case: their support is 1, so the suffix chain starts from the neutral element, and the
    prefix chain only keeps dilating after its last real character, in maps that are masked out below.
    """
    n, length, h, w = att.shape
    k = 2 * radius + 1
    pos = torch.arange(length, device=att.device)
    use = ((pos[None, :] < qlen[:, None]) & ink).view(n, length, 1, 1)  # real characters with ink
    supp = torch.where(use, att, att.new_ones(()))  # spaces and padding pass through
    # unbind, not slicing: the backward of L slices would each materialise a full (N, L, H, W) tensor
    steps = supp.unsqueeze(2).unbind(1)  # L maps of shape (N, 1, H, W)
    one = att.new_ones(n, 1, h, w)
    prefix: list[torch.Tensor] = []
    r = one
    for i in range(length):
        r = torch.minimum(steps[i], F.max_pool2d(r, k, 1, radius))
        prefix.append(r)
    suffix: list[torch.Tensor] = []
    s = one
    for i in range(length - 1, -1, -1):
        s = torch.minimum(steps[i], F.max_pool2d(s, k, 1, radius))
        suffix.append(s)
    r_all = torch.cat(prefix, 1) * use  # (N, L, H, W), zero where the position is not a real inked character
    s_all = torch.cat(suffix[::-1], 1) * use
    m = torch.minimum(r_all, s_all).amax(1)
    with torch.no_grad():  # progress maps are context for the correction head only: no gradient needed
        denom = qlen.clamp(min=1).to(att.dtype).view(n, 1, 1, 1)
        idx = pos.to(att.dtype).view(1, length, 1, 1)
        p_prog = (r_all * ((idx + 1) / denom)).amax(1)
        s_prog = (s_all * ((qlen.to(att.dtype).view(n, 1, 1, 1) - idx) / denom).clamp(min=0)).amax(1)
    return m, p_prog, s_prog


_BUCKETS = (8, 16, 32)  # query-length buckets: most queries are short, the recursion costs O(length)


def chain_maps_bucketed(
    att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor, radius: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``chain_maps`` evaluated per query-length bucket (same result, a fraction of the work when a batch
    mixes a few long queries with many short ones)."""
    n, length = att.shape[:2]
    if n <= 2 or length <= _BUCKETS[0]:
        return chain_maps(att, ink, qlen, radius)
    edges = [0, *[b for b in _BUCKETS if b < length], length]
    parts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    index: list[torch.Tensor] = []
    for lo, hi in itertools.pairwise(edges):
        sel = ((qlen > lo) & (qlen <= hi)) if lo > 0 else (qlen <= hi)
        idx = sel.nonzero(as_tuple=True)[0]
        if idx.numel() == 0:
            continue
        cut = max(int(qlen[idx].max().item()), 1)
        parts.append(chain_maps(att[idx, :cut], ink[idx, :cut], qlen[idx], radius))
        index.append(idx)
    order = torch.argsort(torch.cat(index))
    m, pfx, sfx = (torch.cat([p[j] for p in parts])[order] for j in range(3))
    return m, pfx, sfx


def chain_stack(att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor, radius: int) -> torch.Tensor:
    """Chain maps at two scales, on the stride-8 grid: (N, 2, 3, H, W) = scales x [M, prefix, suffix].

    Scale 0 works on the stride-8 attention (one step bridges ``radius`` * 8 px between glyphs: text up to
    about 32 px tall); scale 1 on the 2x2 max-pooled attention (twice the reach: large or widely tracked
    text, at the price of a coarser position check). Every map is dilated by one cell at its own scale, so
    that the cells between and around the glyphs carry the value too. The same function is applied to the
    predicted attention (model) and to the labelled alignment (loss target).
    """
    n, _, h, w = att.shape
    m, pfx, sfx = chain_maps_bucketed(att, ink, qlen, radius)
    fine = F.max_pool2d(torch.stack([m, pfx, sfx], 1), 3, 1, 1)
    m2, pfx2, sfx2 = chain_maps_bucketed(F.max_pool2d(att, 2, 2, ceil_mode=True), ink, qlen, radius)
    coarse = F.max_pool2d(torch.stack([m2, pfx2, sfx2], 1), 3, 1, 1)
    coarse = coarse[:, :, :, None, :, None].expand(-1, -1, -1, 2, -1, 2).reshape(n, 3, coarse.shape[2] * 2, coarse.shape[3] * 2)
    return torch.stack([fine, coarse[:, :, :h, :w]], 1)


class ChainVerifier(nn.Module):
    def __init__(self, radius: int = 3, theta: float = 0.02) -> None:
        super().__init__()
        self.radius = radius
        # per scale: threshold on M above which a chain counts as complete, and the temperature of the
        # chain logit in e-folds of M
        self.log_theta = nn.Parameter(torch.full((N_SCALES,), math.log(theta)))
        self.log_temp = nn.Parameter(torch.zeros(N_SCALES))

    def bounded_log_theta(self) -> torch.Tensor:
        """(N_SCALES,) log threshold actually used, kept inside [_THETA_MIN, _THETA_MAX]."""
        return self.log_theta.clamp(math.log(_THETA_MIN), math.log(_THETA_MAX))

    def forward(
        self, att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """att (N, L, H, W) float32, ink (N, L), qlen (N,).

        Returns features (N, 8, H, W), the chain logits u (N, 2, H, W) and M (N, 2, H, W), one per scale.
        """
        # The recursion only routes values (max-pool, minimum), so it runs in half precision under AMP
        # (attention below ~6e-5 is zero either way: the chain logit floors M at 1e-4); logs are float32.
        half = att.is_cuda and torch.is_autocast_enabled()
        with torch.autocast(att.device.type, enabled=False):
            stack = chain_stack(att.half() if half else att.float(), ink, qlen, self.radius).float()
            m = stack[:, :, 0]
            temp = self.log_temp.exp().clamp(0.2, 5.0).view(1, N_SCALES, 1, 1)
            u = ((torch.log(m + _EPS) - self.bounded_log_theta().view(1, N_SCALES, 1, 1)) / temp).clamp(-_U_MAX, _U_MAX)
            feats = torch.cat([m, u / _U_MAX, stack[:, :, 1], stack[:, :, 2]], 1)
        return feats, u, m
