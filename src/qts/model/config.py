"""Model hyper-parameters (one flat dataclass so a checkpoint can rebuild its own network)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

MAX_QUERY_LEN = 64
GLYPH_SIZE = 32
STRIDE = 4
# geometry channels per query, all as signed-log offsets from the cell centre:
#   0..7  vectors to the four corners tl, tr, br, bl (reading order) of the matched quadrilateral
#   8..11 vectors to the nearest points on its top edge and on its bottom edge
N_GEO = 12


@dataclass
class ModelConfig:
    # ---- backbone (YOLO-style CSP + top-down FPN, no stride-32 stage) ----
    c2: int = 32  # stride-2 stem width
    c4: int = 96  # stride-4 stage width
    c8: int = 128
    c16: int = 256
    n4: int = 2  # C2f depth per stage
    n8: int = 3
    n16: int = 3
    f4: int = 128  # FPN output width at stride 4
    f8: int = 128
    nf4: int = 2  # C2f depth of the FPN output blocks
    nf8: int = 1

    # ---- per-pixel glyph embedding / alignment ----
    embed_dim: int = 128  # dimension of P and of the alignment keys
    value_dim: int = 32  # dimension of the token values carried into the aggregator
    scale_init: float = 16.0  # cosine-softmax temperature (logit = scale * cos)
    scale_max: float = 32.0
    null_bias_init: float = 5.0

    # ---- query encoder ----
    max_len: int = MAX_QUERY_LEN
    tok_dim: int = 192
    tok_layers: int = 2
    tok_heads: int = 4
    glyph_widths: tuple[int, int, int] = (32, 64, 128)

    # ---- aggregator (runs once per query) ----
    a8: int = 96
    a16: int = 192
    na8: int = 1  # separable blocks at stride 8 on the way down (one more on the way up)
    agg_attn_layers: int = 2  # global self-attention layers
    agg_attn_fold: int = 2  # attention tokens = fold x fold stride-16 cells (2 -> stride 32); 1 = stride 16
    agg_attn_dim: int = 256
    agg_heads: int = 4
    slim_dim: int = 16  # query-independent stride-4 features folded into the output head
    detach_align: bool = False  # stop match/geometry gradients from flowing into the alignment
    # ---- explicit in-order coverage check (qts.model.chain); its head starts at zero, so weights trained
    # without it load unchanged and give the same output until the head is trained
    chain: bool = True
    chain_radius: int = 3  # reach of one chain step in stride-8 cells (24 px gap between glyphs)
    chain_dim: int = 32  # width of the correction head
    chain_theta: float = 0.02  # initial 'complete chain' threshold on the bottleneck attention
    # the correction head reads the chain maps as fixed evidence: its gradient does not flow back into
    # the alignment (one bottleneck cell per line would receive the whole gradient of that line); the
    # alignment tails are trained by the explicit, separately weighted chain loss instead
    chain_detach: bool = True
    use_sdpa: bool = True  # False -> plain matmul/softmax attention (export-friendly, identical maths)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict[str, Any] | None) -> ModelConfig:
        d = dict(d or {})
        known = {f.name for f in fields(ModelConfig)}
        unknown = sorted(set(d) - known)
        if unknown:
            raise KeyError(f"unknown ModelConfig keys: {unknown}")
        if "glyph_widths" in d:
            d["glyph_widths"] = tuple(d["glyph_widths"])
        return ModelConfig(**d)
