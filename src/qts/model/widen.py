"""Function-preserving widening of the backbone (Net2WiderNet): more channels, the same output.

    python -m qts.model.widen --ckpt runs/qts_s2/step_0004000.pt --out runs/qts_s2/step_0004000_wide.pt c8=192 c16=384 f8=192

writes a checkpoint of the wider network (raw and EMA weights, its own ``model_cfg``) that computes exactly
what the source checkpoint computes; continue with ``python -m qts.train --init <out>``.

How: every widened tensor keeps its old channels and gets copies of randomly chosen ones (the producing
conv / batch-norm rows are copied). Every consumer then has several input channels carrying the same
value; it splits the old weight between them, so their sum is unchanged. The split is drawn at random per
consumer *output* channel: with an equal (or merely proportional) split the copies would receive
proportional gradients, Adam would update them identically and the new channels would stay copies for
ever. Only the backbone widths (c2, c4, c8, c16, f4, f8) may change; depths and the whole query side
(embedding size, query encoder, aligner, aggregator) keep their shapes and are copied as they are.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import torch
from torch import nn

from qts.model.config import ModelConfig
from qts.model.layers import SPPF, C2f, ConvBN
from qts.model.qts import QTSModel, build_model, load_weights

log = logging.getLogger(__name__)
WIDTH_KEYS = ("c2", "c4", "c8", "c16", "f4", "f8")


def _grow(old: int, new: int, gen: torch.Generator) -> torch.Tensor:
    """Map new channel -> old channel: the old channels in place, then copies (each old channel about equally often)."""
    if new < old:
        raise ValueError(f"cannot shrink a tensor from {old} to {new} channels")
    extra = [torch.randperm(old, generator=gen) for _ in range((new - old + old - 1) // old)]
    return torch.cat([torch.arange(old), *extra])[:new]


@torch.no_grad()
def _conv(dst: nn.Module, src: nn.Module, out_map: torch.Tensor, in_map: torch.Tensor, gen: torch.Generator) -> None:
    """Fill ``dst`` (ConvBN or Conv2d) so that it maps the widened input to the widened output of ``src``."""
    dconv, sconv = (dst.conv, src.conv) if isinstance(dst, ConvBN) else (dst, src)
    w = sconv.weight[out_map][:, in_map]  # (O', I', k, k)
    u = torch.rand(w.shape[0], w.shape[1], generator=gen) * 0.6 + 0.2
    total = torch.zeros(w.shape[0], sconv.weight.shape[1]).index_add_(1, in_map, u)
    share = u / total[:, in_map]  # per output channel: shares of the copies of one old input channel sum to 1
    if dconv.weight.shape != w.shape:
        raise ValueError(f"shape mismatch {tuple(dconv.weight.shape)} vs {tuple(w.shape)}")
    dconv.weight.copy_(w * share[:, :, None, None].to(w.dtype))
    if sconv.bias is not None:
        dconv.bias.copy_(sconv.bias[out_map])
    if isinstance(dst, ConvBN):
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(dst.bn, name).copy_(getattr(src.bn, name)[out_map])
        dst.bn.num_batches_tracked.copy_(src.bn.num_batches_tracked)


def _c2f(dst: C2f, src: C2f, in_map: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    if len(dst.m) != len(src.m):
        raise ValueError("widening keeps the number of blocks")
    co, cn = src.c, dst.c
    a, b = _grow(co, cn, gen), _grow(co, cn, gen)
    _conv(dst.cv1, src.cv1, torch.cat([a, co + b]), in_map, gen)  # the two halves are split by chunk(2)
    parts, prev = [a, b], b
    for mn, mo in zip(dst.m, src.m):
        hid = _grow(co, cn, gen)
        _conv(mn.cv1, mo.cv1, hid, prev, gen)
        out = prev if mo.add else _grow(co, cn, gen)  # a residual sum needs both terms in the same layout
        _conv(mn.cv2, mo.cv2, out, hid, gen)
        parts.append(out)
        prev = out
    out_map = _grow(src.cv2.conv.out_channels, dst.cv2.conv.out_channels, gen)
    _conv(dst.cv2, src.cv2, out_map, torch.cat([p + i * co for i, p in enumerate(parts)]), gen)
    return out_map


def _sppf(dst: SPPF, src: SPPF, in_map: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    co, cn = src.cv1.conv.out_channels, dst.cv1.conv.out_channels
    hid = _grow(co, cn, gen)
    _conv(dst.cv1, src.cv1, hid, in_map, gen)
    out_map = _grow(src.cv2.conv.out_channels, dst.cv2.conv.out_channels, gen)
    _conv(dst.cv2, src.cv2, out_map, torch.cat([hid + i * co for i in range(4)]), gen)
    return out_map


@torch.no_grad()
def widen_model(src: QTSModel, cfg: ModelConfig, seed: int = 0) -> QTSModel:
    """A model with configuration ``cfg`` (wider backbone) that computes the same function as ``src``."""
    old = src.cfg.to_dict()
    new = cfg.to_dict()
    changed = sorted(k for k in new if new[k] != old[k] and k not in ("use_sdpa",))
    if any(k not in WIDTH_KEYS for k in changed):
        raise ValueError(f"only {WIDTH_KEYS} may change, got {changed}")
    dst = QTSModel(cfg)
    keep = {k: v for k, v in src.state_dict().items() if not k.startswith(("backbone.", "embed.", "slim4.", "ctx8."))}
    dst.load_state_dict(keep, strict=False)  # query side, aggregator, slim8 (its input width does not change)
    gen = torch.Generator().manual_seed(seed)
    ob, nb = src.backbone, dst.backbone
    m = _grow(old["c2"], new["c2"], gen)
    _conv(nb.stem1, ob.stem1, m, torch.arange(3), gen)
    m2 = _grow(old["c2"], new["c2"], gen)
    _conv(nb.stem2, ob.stem2, m2, m, gen)
    m4 = _grow(old["c4"], new["c4"], gen)
    _conv(nb.down4, ob.down4, m4, m2, gen)
    x4 = _c2f(nb.b4, ob.b4, m4, gen)
    m8 = _grow(old["c8"], new["c8"], gen)
    _conv(nb.down8, ob.down8, m8, x4, gen)
    x8 = _c2f(nb.b8, ob.b8, m8, gen)
    m16 = _grow(old["c16"], new["c16"], gen)
    _conv(nb.down16, ob.down16, m16, x8, gen)
    f16 = _sppf(nb.sppf, ob.sppf, _c2f(nb.b16, ob.b16, m16, gen), gen)
    f8 = _c2f(nb.lat8, ob.lat8, torch.cat([f16, old["c16"] + x8]), gen)
    f4 = _c2f(nb.lat4, ob.lat4, torch.cat([f8, old["f8"] + x4]), gen)
    _conv(dst.embed, src.embed, torch.arange(cfg.embed_dim), f4, gen)
    _conv(dst.slim4, src.slim4, torch.arange(cfg.slim_dim), f4, gen)
    _conv(dst.ctx8, src.ctx8, torch.arange(cfg.a8), f8, gen)
    return dst


def widen_checkpoint(path: str, out: str, widths: dict[str, int], seed: int = 0) -> dict[str, Any]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    old_cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    new_cfg = ModelConfig.from_dict({**ckpt["model_cfg"], **widths})
    states = {}
    for key in ("model", "ema"):
        if ckpt.get(key) is None:
            continue
        src = build_model(old_cfg)
        load_weights(src, ckpt[key], f"{path} ({key})")
        states[key] = widen_model(src.eval(), new_cfg, seed).state_dict()  # same seed: same layout for both
    new = {"model": states["model"], "ema": states.get("ema"), "ema_updates": ckpt.get("ema_updates", ckpt.get("step", 0)),
           "step": ckpt.get("step"), "model_cfg": new_cfg.to_dict(), "glyph_fingerprint": ckpt.get("glyph_fingerprint"),
           "widened_from": {"path": str(path), "widths": widths, "seed": seed}}  # fmt: skip
    torch.save(new, out)
    n_old = sum(v.numel() for v in ckpt["model"].values())
    n_new = sum(v.numel() for v in states["model"].values())
    log.info("widened %s (step %s) %s: %.2f M -> %.2f M values, written to %s", path, ckpt.get("step"), widths, n_old / 1e6, n_new / 1e6, out)
    return new


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("widths", nargs="+", help="key=value for " + ", ".join(WIDTH_KEYS))
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    widths = {k: int(v) for k, v in (w.split("=", 1) for w in a.widths)}
    widen_checkpoint(a.ckpt, a.out, widths, a.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
