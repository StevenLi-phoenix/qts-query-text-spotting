"""FLOPs of the network by module (torch.utils.flop_counter), one frame + one query.

    python tests/model/flops.py [--ckpt x.pt | key=value ...] [--size 736x1280] [--chars 8] [--depth 2]

GFLOPs here = 1e9 multiply-adds counted by the PyTorch flop counter (conv, linear, matmul / bmm); the
query encoder runs once per query string, not per frame, and is listed separately.
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

import torch
from torch.utils.flop_counter import FlopCounterMode

from qts.model.config import ModelConfig
from qts.model.qts import QTSModel, build_model

log = logging.getLogger("flops")


def count(model: QTSModel, h: int, w: int, chars: int, depth: int = 2) -> dict[str, Any]:
    """Per-frame cost split into backbone (+ pixel heads) and the per-query head; per-module table."""
    model.eval()
    x = torch.zeros(1, 3, h, w)
    glyphs = torch.rand(chars, 1, 32, 32)
    qidx = torch.arange(chars)[None, None]
    qmask = torch.ones(1, 1, chars, dtype=torch.bool)
    with torch.no_grad():
        with FlopCounterMode(model, depth=depth, display=False) as fq:
            qenc = model.encode_queries(model.embed_glyphs(glyphs), qidx, qmask, torch.zeros(chars, dtype=torch.bool))
        with FlopCounterMode(model, depth=depth, display=False) as fi:
            feats = model.encode_image(x)
        with FlopCounterMode(model, depth=depth, display=False) as fh:
            model.match(feats, qenc)
    mods: dict[str, float] = {}
    for fc in (fi, fh):
        for name, ops in fc.flop_counts.items():
            if name and name != "Global":
                mods[name] = mods.get(name, 0.0) + sum(ops.values()) / 1e9
    return {
        "image": fi.get_total_flops() / 1e9,
        "head": fh.get_total_flops() / 1e9,
        "query_once": fq.get_total_flops() / 1e9,
        "modules": mods,
        "params": sum(p.numel() for p in model.parameters()) / 1e6,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--size", default="736x1280")
    ap.add_argument("--chars", type=int, default=8)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("overrides", nargs="*", help="ModelConfig overrides key=value")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("qts").setLevel(logging.WARNING)
    import yaml

    d: dict[str, Any] = {}
    if a.ckpt:
        d = dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model_cfg"])
    d.update({k: yaml.safe_load(v) for k, v in (o.split("=", 1) for o in a.overrides)})
    cfg = ModelConfig.from_dict(d)
    h, w = (int(v) for v in a.size.split("x"))
    r = count(build_model(cfg), h, w, a.chars, a.depth)
    log.info("%dx%d, 1 query of %d characters: per frame %.2f GFLOPs = image %.2f + query head %.2f | query encoder (once per string) %.2f | %.2f M parameters",
             h, w, a.chars, r["image"] + r["head"], r["image"], r["head"], r["query_once"], r["params"])  # fmt: skip
    for name, g in sorted(r["modules"].items()):
        if g >= 0.005:
            log.info("  %-28s %7.2f", name, g)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
