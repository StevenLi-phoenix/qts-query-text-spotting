"""Shared pieces of the Mac benchmark exporter: export wrappers of the QTS graphs, config variants, FLOP counting.

The wrappers re-express `QTSModel.encode_image` / `QTSModel.match` for a fixed single query as plain tensor
graphs (no dict outputs, no data-dependent control flow, no mask inputs) and replace the few spots that
CoreML fp16 cannot take verbatim. Training / model code in src/ is not touched.

Rewrites (all numerically equivalent in float32, checked by export.py against the original modules):
  * P normalisation: norm taken after dividing by the channel max (fp16 sum of squares would overflow).
  * upsample2x / chain_stack: the originals go through a rank-6 expand + reshape (Core ML tensors have rank <= 5),
    replaced by nearest-neighbour `F.interpolate` (same values), patched in at trace time only (`export_patches`).
  * Aligner softmax: exp(logit) with logit up to scale_max + null_bias = 37 overflows fp16 (max e^11), so the
    softmax over (query characters + null) is taken as a stable softmax along the token axis.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

import qts.model.backbone as _bb_mod  # noqa: E402
import qts.model.chain as _chain_mod  # noqa: E402
import qts.model.head as _head_mod  # noqa: E402
from qts.model.config import N_GEO, ModelConfig  # noqa: E402
from qts.model.qts import QTSModel  # noqa: E402

log = logging.getLogger("bench_mac")

CKPT = Path("/tmp/yolo-ocr-eval/ckpt_96k.pt")
N_OUT = 1 + N_GEO


def load_ckpt_model(path: Path = CKPT, use_ema: bool = True) -> tuple[QTSModel, ModelConfig]:
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    cfg.use_sdpa = False  # export-friendly attention, identical maths
    cfg.verify = False  # verifier is not part of detector graphs (placeholder used instead)
    model = QTSModel(cfg)
    key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
    state = {k: v for k, v in ckpt[key].items() if not k.startswith("verifier.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    log.info("loaded %s (step %s): missing=%s unexpected=%s", key, ckpt.get("step"), missing[:4], unexpected[:4])
    return model.eval(), cfg


# --------------------------------------------------------------------------- export-time patches
def nearest2x(x: torch.Tensor) -> torch.Tensor:
    return F.interpolate(x, scale_factor=2.0, mode="nearest")


def chain_maps_export(att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor, radius: int):
    """qts.model.chain.chain_maps without `new_ones` (no Core ML converter for it); same values."""
    n, length, h, w = att.shape
    k = 2 * radius + 1
    pos = torch.arange(length)
    use = ((pos[None, :] < qlen[:, None]) & ink).view(n, length, 1, 1)
    supp = torch.where(use, att, torch.ones_like(att))
    steps = supp.unsqueeze(2).unbind(1)
    one = torch.ones_like(att[:, :1])
    prefix, suffix = [], []
    r = one
    for i in range(length):
        r = torch.minimum(steps[i], F.max_pool2d(r, k, 1, radius))
        prefix.append(r)
    s = one
    for i in range(length - 1, -1, -1):
        s = torch.minimum(steps[i], F.max_pool2d(s, k, 1, radius))
        suffix.append(s)
    use_f = use.to(att.dtype)
    r_all = torch.cat(prefix, 1) * use_f
    s_all = torch.cat(suffix[::-1], 1) * use_f
    m = torch.minimum(r_all, s_all).amax(1)
    denom = qlen.clamp(min=1).to(att.dtype).view(n, 1, 1, 1)
    idx = pos.to(att.dtype).view(1, length, 1, 1)
    p_prog = (r_all * ((idx + 1) / denom)).amax(1)
    s_prog = (s_all * ((qlen.to(att.dtype).view(n, 1, 1, 1) - idx) / denom).clamp(min=0)).amax(1)
    return m, p_prog, s_prog


def chain_stack_export(att: torch.Tensor, ink: torch.Tensor, qlen: torch.Tensor, radius: int) -> torch.Tensor:
    """qts.model.chain.chain_stack with the rank-6 upsample replaced (identical values)."""
    _, _, h, w = att.shape
    cm = chain_maps_export
    m, pfx, sfx = cm(att, ink, qlen, radius)
    fine = F.max_pool2d(torch.stack([m, pfx, sfx], 1), 3, 1, 1)
    m2, pfx2, sfx2 = cm(F.max_pool2d(att, 2, 2, ceil_mode=bool(int(h) % 2 or int(w) % 2)), ink, qlen, radius)
    coarse = F.max_pool2d(torch.stack([m2, pfx2, sfx2], 1), 3, 1, 1)
    coarse = nearest2x(coarse)
    return torch.stack([fine, coarse[:, :, :h, :w]], 1)


@contextlib.contextmanager
def export_patches():
    saved = (_bb_mod.upsample2x, _head_mod.upsample2x, _chain_mod.chain_stack)
    _bb_mod.upsample2x = _head_mod.upsample2x = nearest2x
    _chain_mod.chain_stack = chain_stack_export
    try:
        yield
    finally:
        _bb_mod.upsample2x, _head_mod.upsample2x, _chain_mod.chain_stack = saved


# --------------------------------------------------------------------------- wrappers
class BackboneExport(nn.Module):
    """image (1, 3, H, W) float 0..255 -> (p_hat (1,D,H/4,W/4), slim8 (1,a8,H/8,W/8), ctx8 (1,a8,H/8,W/8))."""

    def __init__(self, model: QTSModel) -> None:
        super().__init__()
        self.backbone, self.embed = model.backbone, model.embed
        self.slim4, self.slim8, self.ctx8 = model.slim4, model.slim8, model.ctx8

    def forward(self, img: torch.Tensor):
        x = (img * (1.0 / 255.0) - 0.45) * 4.0
        f4, f8, _ = self.backbone(x)
        p = self.embed(f4)
        pm = p / p.abs().amax(1, keepdim=True).clamp_min(1e-4)
        p_hat = pm / torch.sqrt((pm * pm).sum(1, keepdim=True))
        slim8 = self.slim8(F.pixel_unshuffle(self.slim4(f4), 2))
        return p_hat, slim8, self.ctx8(f8)


class MatchExport(nn.Module):
    """(p_hat, slim8, ctx8, tok (1,1,L,d), q (1,1,d)) -> out (1, 13, H/4, W/4): match logit + 12 geometry channels.

    Single query of exactly L characters, all with ink (qmask / qink all True), as in one-query inference.
    """

    def __init__(self, model: QTSModel, length: int) -> None:
        super().__init__()
        self.aligner, self.aggregator, self.chain = model.aligner, model.aggregator, model.chain
        self.length = length

    def forward(self, p_hat, slim8, ctx8, tok, q):
        al, length = self.aligner, self.length
        _, d, h, w = p_hat.shape
        h8, w8, n = h // 2, w // 2, h * w
        t = tok[0, 0]  # (L, tok_dim)
        qmask = torch.ones(1, 1, length, dtype=torch.bool)
        pos = al._pos_feats(qmask)[0, 0]  # (L, 4) constants
        vals = torch.cat([al.val(t), pos.to(t.dtype)], -1)  # (L, value_dim + 4); the "1 - null" channel is added below
        s = al.scale()
        keys = F.normalize(al.key(t), dim=-1, eps=1e-6) * s
        pf = F.pixel_unshuffle(p_hat, 2).reshape(d, n)  # folded pixel axis (sub-cell, stride-8 cell)
        logits = keys @ pf  # (L, N)
        n_hat = F.normalize(al.null, dim=0, eps=1e-6) * s
        null = (n_hat[None] @ pf + al.null_bias).clamp(-60.0, 60.0)  # (1, N)
        att = torch.softmax(torch.cat([logits, null], 0), dim=0)[:length]  # (L, N)
        x = torch.cat([vals.t() @ att, att.sum(0, keepdim=True)], 0)  # (C, N), last channel = 1 - null
        c = x.shape[0]
        x8 = x.view(c, 4, h8, w8).reshape(1, c * 4, h8, w8)
        chain_feats = None
        if self.chain is not None:
            att8 = att.view(length, 4, h8 * w8).amax(1).view(1, length, h8, w8)
            ink = torch.ones(1, length, dtype=torch.bool)
            qlen = torch.full((1,), length, dtype=torch.long)
            chain_feats, _, _ = self.chain(att8, ink, qlen)
        out = self.aggregator(x8, slim8, ctx8, q.reshape(1, -1), chain_feats)
        return out


def reference_forward(model: QTSModel, img: torch.Tensor, tok: torch.Tensor, q: torch.Tensor):
    """Original (unwrapped) path, for numeric comparison: returns (p_hat, slim8, ctx8, out (1, 13, h, w))."""
    f = model.encode_image(img * (1.0 / 255.0))  # the original takes 0..1 floats (or uint8)
    qmask = torch.ones(1, 1, tok.shape[2], dtype=torch.bool)
    o = model.match(f, {"tok": tok, "q": q, "qmask": qmask, "qink": qmask})
    return f["p"], f["slim8"], f["ctx8"], torch.cat([o["match"][:, :, None][:, 0], o["geo"][:, 0]], 1)


# --------------------------------------------------------------------------- variants
def _r8(v: float) -> int:
    return max(8, int(round(v / 8.0)) * 8)


def scaled_cfg(base: ModelConfig, mult: float, **over) -> ModelConfig:
    """Backbone widths x mult (rounded to 8; embed_dim and the aggregator stay put)."""
    cfg = copy.deepcopy(base)
    for k in ("c2", "c4", "c8", "c16", "f4", "f8"):
        setattr(cfg, k, _r8(getattr(base, k) * mult))
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg


def random_model(cfg: ModelConfig, seed: int = 0) -> QTSModel:
    cfg = copy.deepcopy(cfg)
    cfg.use_sdpa, cfg.verify = False, False
    torch.manual_seed(seed)
    return QTSModel(cfg).eval()


# --------------------------------------------------------------------------- FLOPs / params
def count_flops(mod: nn.Module, *args, by_module: bool = False):
    """Total FLOPs (2 x MACs, torch FlopCounterMode) of one forward; optionally the per-module dict."""
    with FlopCounterMode(display=False, depth=None) as fc:
        with torch.no_grad():
            mod(*args)
    total = fc.get_total_flops()
    return (total, {k: sum(v.values()) for k, v in fc.get_flop_counts().items()}) if by_module else total


def n_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


# --------------------------------------------------------------------------- verifier placeholder
class _Blk(nn.Module):
    """Pre-norm transformer block (plain matmul / softmax attention, no mask: all tokens are valid)."""

    def __init__(self, d: int, heads: int, mlp: float = 2.0) -> None:
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, int(d * mlp)), nn.GELU(), nn.Linear(int(d * mlp), d))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        n, l, d = t.shape
        q, k, v = self.qkv(self.n1(t)).view(n, l, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = torch.softmax(q @ k.transpose(-1, -2) * (d // self.h) ** -0.5, -1) @ v
        t = t + self.proj(a.transpose(1, 2).reshape(n, l, d))
        return t + self.mlp(self.n2(t))


def _cbr(c1: int, c2: int, k: int = 3, s=1) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(c1, c2, k, s, k // 2, bias=False), nn.BatchNorm2d(c2), nn.ReLU())


class VerifierPlaceholder(nn.Module):
    """Stand-in for the candidate-line verifier, only for timing: rectified strip (N, 3, 32, W) + query tokens
    (N, L, tok_dim) -> (verify logit (N, 1), per-character logits (N, L)).

    Conv encoder (height 32 -> 4, width /4), height collapsed into one feature column per 4 px, then a small
    transformer over [CLS, query characters, strip columns]."""

    def __init__(self, widths=(24, 48, 96), dim=128, layers=2, heads=4, width=256, tok_dim=192) -> None:
        super().__init__()
        w0, w1, w2 = widths
        self.enc = nn.Sequential(
            _cbr(3, w0, 3, 2), _cbr(w0, w1, 3, 2), _cbr(w1, w1), _cbr(w1, w2, 3, (2, 1)), _cbr(w2, w2),
            nn.Conv2d(w2, dim, (4, 1)),
        )
        self.q_in = nn.Linear(tok_dim, dim)
        self.col_pos = nn.Parameter(torch.randn(1, width // 4, dim) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList(_Blk(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.char_head, self.cls_head = nn.Linear(dim, 1), nn.Linear(dim, 1)

    def forward(self, strips: torch.Tensor, tok: torch.Tensor):
        n, length = tok.shape[0], tok.shape[1]
        cols = self.enc(strips)[:, :, 0].transpose(1, 2) + self.col_pos  # (N, W/4, dim)
        t = torch.cat([self.cls.expand(n, -1, -1), self.q_in(tok), cols], 1)
        for b in self.blocks:
            t = b(t)
        t = self.norm(t)
        return self.cls_head(t[:, 0]), self.char_head(t[:, 1 : 1 + length])[..., 0]
