"""Per-query box quality on an eval set: hit rate, coverage, and signed edge errors in text heights.

    python tools/diag/by_query.py --eval data/eval/ksp_subs --pred runs/qts_s3/eval/ksp_subs_step0020000.jsonl --thr 0.2

For every ground-truth span the detection (score >= thr) with the largest overlap is taken. ``left/right`` are the
displacement of the box's start / end along the reading direction, ``top/bottom`` across it (positive = towards
the end of the line / downwards in reading orientation), all in units of the text height.
"""

from __future__ import annotations

import argparse
import collections
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from qts.io import read_index

log = logging.getLogger("by_query")


def _inter(a: np.ndarray, b: np.ndarray) -> float:
    try:
        r, _ = cv2.intersectConvexConvex(a.astype(np.float32), b.astype(np.float32))
        return float(r)
    except cv2.error:
        return 0.0


def _grow(q: np.ndarray, px: float, frac_h: float) -> np.ndarray:
    """Move every side of the quad outwards by ``px + frac_h * height`` (along / across the reading direction)."""
    if px <= 0 and frac_h <= 0:
        return q
    ux = (q[1] - q[0] + q[2] - q[3]) / 2
    uy = (q[3] - q[0] + q[2] - q[1]) / 2
    h = float(np.linalg.norm(uy))
    ux = ux / max(float(np.linalg.norm(ux)), 1e-6)
    uy = uy / max(h, 1e-6)
    m = px + frac_h * h
    return (q + m * np.stack([-ux - uy, ux - uy, ux + uy, -ux + uy])).astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--thr", type=float, default=0.2)
    ap.add_argument("--margin-px", type=float, default=0.0, help="grow every detection outwards by this many pixels first")
    ap.add_argument("--margin-h", type=float, default=0.0, help="... plus this fraction of the detection's own height")
    ap.add_argument("--max-queries", type=int, default=40, help="print at most this many queries (most GT first)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    pred: dict[tuple[str, str], list[dict]] = {}
    with open(args.pred, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            pred[(d["image"], d["query"])] = d["dets"]
    stat: dict[str, list] = collections.defaultdict(list)
    for it in read_index(Path(args.eval)):
        for q in it.queries:
            for sp in q.spans:
                g = sp.quad
                best: tuple[float, np.ndarray] | None = None
                for d in pred.get((it.image, q.text), []):
                    if d["score"] < args.thr:
                        continue
                    dq = _grow(np.asarray(d["quad"], np.float32), args.margin_px, args.margin_h)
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
    log.info("%-30s %5s %5s %5s %8s %5s %5s %6s  %6s %6s %6s %6s", "query", "n", "miss", "cov", "cov>=.9", "prec", "h", "w/h",
             "left", "right", "top", "bottom")
    tot_n = tot_ok = tot_cov = 0
    for k, v in sorted(stat.items(), key=lambda kv: -len(kv[1])):
        ok = np.array([x for x in v if x is not None], dtype=np.float64)
        tot_n += len(v)
        tot_ok += len(ok)
        tot_cov += int((ok[:, 0] >= 0.9).sum()) if len(ok) else 0
        if args.max_queries <= 0:
            continue
        args.max_queries -= 1
        if len(ok) == 0:
            log.info("%-30s %5d   all missed", k[:30], len(v))
            continue
        m = ok.mean(0)
        log.info("%-30s %5d %5d %5.2f %7.1f%% %5.2f %5.0f %6.1f  %+6.2f %+6.2f %+6.2f %+6.2f", k[:30], len(v), len(v) - len(ok),
                 m[0], 100 * np.mean(ok[:, 0] >= 0.9) * len(ok) / len(v), m[1], m[2], m[3], m[4], m[5], m[6], m[7])
    log.info("total: %d GT spans, hit %.1f%%, covered >=90%%: %.1f%%", tot_n, 100 * tot_ok / max(tot_n, 1), 100 * tot_cov / max(tot_n, 1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
