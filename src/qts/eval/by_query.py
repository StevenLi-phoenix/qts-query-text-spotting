"""Per-query box quality: hit rate, coverage and signed edge errors in text heights (core of ``tools/diag/by_query.py``).

For every ground-truth span the detection (score >= thr) with the largest overlap is taken (after growing it
outwards by the deployment margin). ``left/right`` are the displacement of the box's start / end along the reading
direction, ``top/bottom`` across it (positive = towards the end of the line / downwards in reading orientation), all
in units of the text height. Unlike the scorer's coverage (union of all kept detections) this looks at the single
best detection of a span, which is what the signed offsets are about.
"""

from __future__ import annotations

import collections
import json
import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from qts.eval.geometry import grow_quad
from qts.io import EvalItem

log = logging.getLogger(__name__)

# (coverage of the GT, share of the detection inside the GT, GT height, GT width / height, left, right, top, bottom)
SpanStat = tuple[float, float, float, float, float, float, float, float]
Dets = dict[tuple[str, str], list[dict[str, Any]]]


def load_dets(path: str | Path) -> Dets:
    """Prediction JSONL -> ``{(image, query): [{"quad", "score", ...}]}``."""
    pred: Dets = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                pred[(d["image"], d["query"])] = d["dets"]
    return pred


def _inter(a: np.ndarray, b: np.ndarray) -> float:
    try:
        r, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
        return float(r)
    except cv2.error:
        return 0.0


def span_stats(
    items: Iterable[EvalItem],
    dets: Dets,
    thr: float,
    margin_px: float = 0.0,
    margin_h: float = 0.0,
    only_queries: Sequence[str] | None = None,
) -> dict[str, list[SpanStat | None]]:
    """``{query: [stat or None (missed) per GT span]}``; ``margin_px`` / ``margin_h`` grow every detection first."""
    want = set(only_queries) if only_queries else None
    stat: dict[str, list[SpanStat | None]] = collections.defaultdict(list)
    for it in items:
        for q in it.queries:
            if want is not None and q.text not in want:
                continue
            for sp in q.spans:
                g = np.asarray(sp.quad, np.float32)
                best: tuple[float, np.ndarray] | None = None
                for d in dets.get((it.image, q.text), []):
                    if d["score"] < thr:
                        continue
                    dq = grow_quad(np.asarray(d["quad"], np.float32), margin_px, margin_h).astype(np.float32)
                    i = _inter(g, dq)
                    if best is None or i > best[0]:
                        best = (i, dq)
                if best is None or best[0] <= 0:
                    stat[q.text].append(None)
                    continue
                i, dq = best
                left = g[3] - g[0]
                h = (np.linalg.norm(left) + np.linalg.norm(g[2] - g[1])) / 2
                w = np.linalg.norm(g[1] - g[0])
                ux = (g[1] - g[0]) / max(w, 1e-6)
                uy = left / max(np.linalg.norm(left), 1e-6)
                dl = np.dot(dq[0] - g[0], ux) / h
                dr = np.dot(dq[1] - g[1], ux) / h
                dt = (np.dot(dq[0] - g[0], uy) + np.dot(dq[1] - g[1], uy)) / 2 / h
                db = (np.dot(dq[3] - g[3], uy) + np.dot(dq[2] - g[2], uy)) / 2 / h
                ga, da = cv2.contourArea(g.astype(np.float32)), cv2.contourArea(dq)
                stat[q.text].append((i / max(ga, 1e-6), i / max(da, 1e-6), h, w / h, dl, dr, dt, db))
    return stat


@dataclass(frozen=True)
class QueryRow:
    query: str
    n: int  # GT spans
    miss: int  # spans without a detection overlapping them
    cov: float | None  # mean coverage of the detected spans (None: all missed)
    cov_ge: float | None  # share of ALL spans (misses count as not covered) with coverage >= cover_thr
    prec: float | None  # mean share of the detection that lies inside the GT span
    h: float | None  # mean GT height in px
    wh: float | None  # mean GT width / height
    left: float | None
    right: float | None
    top: float | None
    bottom: float | None


def summarize(stat: dict[str, list[SpanStat | None]], cover_thr: float = 0.9) -> tuple[list[QueryRow], dict[str, Any]]:
    """Rows (most spans first) and totals ``{n, hit, cov_ge}`` (shares of all spans)."""
    rows: list[QueryRow] = []
    tot_n = tot_ok = tot_cov = 0
    for k, v in sorted(stat.items(), key=lambda kv: -len(kv[1])):
        ok = np.array([x for x in v if x is not None], dtype=np.float64)
        tot_n += len(v)
        tot_ok += len(ok)
        n_cov = int((ok[:, 0] >= cover_thr).sum()) if len(ok) else 0
        tot_cov += n_cov
        if len(ok) == 0:
            rows.append(QueryRow(k, len(v), len(v), *([None] * 9)))
            continue
        m = ok.mean(0)
        rows.append(QueryRow(k, len(v), len(v) - len(ok), float(m[0]), n_cov / len(v), float(m[1]), float(m[2]),
                             float(m[3]), float(m[4]), float(m[5]), float(m[6]), float(m[7])))  # fmt: skip
    totals = {
        "n": tot_n,
        "hit": tot_ok / max(tot_n, 1),
        "cov_ge": tot_cov / max(tot_n, 1),
        "n_covered": tot_cov,
    }
    return rows, totals
