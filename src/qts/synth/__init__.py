"""Synthetic training data: game-UI / subtitle text composited on game footage, H.264-degraded.

Public API::

    from qts.synth import SynthGenerator, SynthConfig, sample_queries
    gen = SynthGenerator(SynthConfig(), split="train")
    clip = gen.generate(np.random.default_rng(seed), T=3)       # ClipSample
    queries = sample_queries(clip.labels[0], rng, k=6)            # list[QueryTarget]

Reusable pieces for evaluation: ``query_target`` (ground truth of any string in a FrameLabel),
``make_near_negatives`` / ``verified_negatives`` (hard negative queries for any string).
"""

from qts.synth.config import SynthConfig
from qts.synth.generator import SynthGenerator
from qts.synth.negatives import NEG_KINDS, make_near_negatives
from qts.synth.queries import LabelIndex, query_target, sample_queries, span_quad, verified_negatives

__all__ = [
    "NEG_KINDS",
    "LabelIndex",
    "SynthConfig",
    "SynthGenerator",
    "make_near_negatives",
    "query_target",
    "sample_queries",
    "span_quad",
    "verified_negatives",
]
