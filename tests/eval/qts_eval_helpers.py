"""Tiny builders for hand-made GT / prediction pairs used by the eval tests."""

from __future__ import annotations

import numpy as np

from qts.eval.cases import build_cases
from qts.eval.metrics import ScoreConfig, score_cases
from qts.eval.predictions import PredLine
from qts.io import EvalItem
from qts.types import Detection, QueryTarget, Span


def rect(x: float, y: float, w: float, h: float) -> np.ndarray:
    return np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], dtype=np.float32)


def rot(q: np.ndarray, deg: float, about: np.ndarray | None = None) -> np.ndarray:
    c = q.mean(axis=0) if about is None else about
    a = np.deg2rad(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return ((q - c) @ r.T + c).astype(np.float32)


def span(quad: np.ndarray, track: int = -1) -> Span:
    return Span(quad=quad, char_quads=[], track_id=track)


def det(quad: np.ndarray, score: float = 0.9, track: int = -1) -> Detection:
    return Detection(quad=quad, score=score, track_id=track)


def item(image: str, queries: list[QueryTarget], **kw) -> EvalItem:
    return EvalItem(image=image, queries=queries, **kw)


def pos(
    text: str,
    quads: list[np.ndarray],
    tracks: list[int] | None = None,
    ignore: list[np.ndarray] | None = None,
) -> QueryTarget:
    tracks = tracks or [-1] * len(quads)
    return QueryTarget(
        text=text,
        spans=[span(q, t) for q, t in zip(quads, tracks)],
        ignore_spans=[span(q) for q in (ignore or [])],
    )


def neg(text: str, kind: str | None = "substitute", ignore: list[np.ndarray] | None = None) -> QueryTarget:
    return QueryTarget(text=text, spans=[], neg_kind=kind, ignore_spans=[span(q) for q in (ignore or [])])


def run(items: list[EvalItem], preds: dict[tuple[str, str], list[Detection]], **cfg_kw) -> dict:
    cfg = ScoreConfig(**cfg_kw)
    lines = {k: PredLine(image=k[0], query=k[1], dets=v) for k, v in preds.items()}
    cases, stats = build_cases(items, lines, cfg.iou_thrs)
    return score_cases(cases, cfg, stats, list(lines.values()))
