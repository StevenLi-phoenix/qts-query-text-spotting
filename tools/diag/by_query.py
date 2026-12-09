"""Per-query box quality on an eval set: hit rate, coverage, and signed edge errors in text heights.

    python tools/diag/by_query.py --eval data/eval/ksp_subs --pred runs/qts_s3/eval/ksp_subs_step0020000.jsonl --thr 0.2

For every ground-truth span the detection (score >= thr) with the largest overlap is taken. ``left/right`` are the
displacement of the box's start / end along the reading direction, ``top/bottom`` across it (positive = towards
the end of the line / downwards in reading orientation), all in units of the text height.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from qts.eval.by_query import load_dets, span_stats, summarize
from qts.io import read_index

log = logging.getLogger("by_query")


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

    stat = span_stats(read_index(Path(args.eval)), load_dets(args.pred), args.thr, args.margin_px, args.margin_h)
    rows, tot = summarize(stat)
    log.info("%-30s %5s %5s %5s %8s %5s %5s %6s  %6s %6s %6s %6s", "query", "n", "miss", "cov", "cov>=.9", "prec", "h", "w/h",
             "left", "right", "top", "bottom")
    for r in rows[: max(args.max_queries, 0)]:
        if r.cov is None:
            log.info("%-30s %5d   all missed", r.query[:30], r.n)
            continue
        log.info("%-30s %5d %5d %5.2f %7.1f%% %5.2f %5.0f %6.1f  %+6.2f %+6.2f %+6.2f %+6.2f", r.query[:30], r.n, r.miss, r.cov,
                 100 * r.cov_ge, r.prec, r.h, r.wh, r.left, r.right, r.top, r.bottom)
    log.info("total: %d GT spans, hit %.1f%%, covered >=90%%: %.1f%%", tot["n"], 100 * tot["hit"], 100 * tot["cov_ge"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
