"""QTS model: backbone, glyph / query encoder, alignment + aggregation head, losses, decoding."""

from qts.model.config import GLYPH_SIZE, MAX_QUERY_LEN, N_GEO, STRIDE, ModelConfig
from qts.model.decode import DecodeConfig, decode_batch, decode_query
from qts.model.loss import LossConfig, QTSLoss
from qts.model.qts import QTSModel, build_model

__all__ = [
    "GLYPH_SIZE",
    "MAX_QUERY_LEN",
    "N_GEO",
    "STRIDE",
    "DecodeConfig",
    "LossConfig",
    "ModelConfig",
    "QTSLoss",
    "QTSModel",
    "build_model",
    "decode_batch",
    "decode_query",
]
