"""``python -m qts.eval <score|compare|ocr-baseline|convert-old|add-negatives>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from qts.eval import report as rpt
from qts.eval.metrics import ScoreConfig, score

log = logging.getLogger("qts.eval")


def _floats(s: str) -> tuple[float, ...]:
    return tuple(float(x) for x in s.split(",") if x.strip())


def cmd_score(a: argparse.Namespace) -> int:
    cfg = ScoreConfig(
        iou_thrs=_floats(a.iou),
        tau=a.thr,
        cover_thr=a.cover_thr,
        mask_frac=a.mask_frac,
        height_bins=_floats(a.height_bins),
        group_by=tuple(a.group_by or ()),
        only_queries=tuple(a.only_query or ()),
        only_predicted_queries=a.only_predicted_queries,
        tracking=not a.no_tracking,
        jitter_gap=a.jitter_gap,
        limit=a.limit or None,
        fuzzy_min_len=a.fuzzy_min_len,
        margin_px=a.margin_px,
        extra_margins=_floats(a.extra_margins),
        name=a.name or "",
    )
    rep = score(Path(a.eval), Path(a.pred), cfg)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        log.info("report written to %s", a.out)
    print(rpt.format_report(rep))
    return 0


def cmd_compare(a: argparse.Namespace) -> int:
    reps = [rpt.load_report(Path(p)) for p in a.reports]
    if a.names:
        for r, n in zip(reps, a.names):
            r["name"] = n
    print(rpt.compare_table(reps, op=a.op, fmt=a.format))
    if a.neg_kinds:
        print()
        print(rpt.negkind_table(reps, op=a.op, fmt=a.format))
    for spec in a.slice or []:
        print()
        print(rpt.slice_table(reps, spec, metric=a.metric, op=a.op, fmt=a.format))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m qts.eval", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score a prediction JSONL against an eval set")
    s.add_argument("--eval", required=True, help="eval-set root (index.jsonl + frames/)")
    s.add_argument("--pred", required=True, help="prediction JSONL")
    s.add_argument("--out", help="write the JSON report here")
    s.add_argument("--name", help="detector name used in tables (default: prediction file stem)")
    s.add_argument("--thr", type=float, default=0.5, help="fixed score threshold (default 0.5)")
    s.add_argument(
        "--iou", default="0.5,0.7", help="IoU thresholds, first one is the primary (default 0.5,0.7)"
    )
    s.add_argument("--cover-thr", type=float, default=0.9, help="a GT counts as covered above this coverage")
    s.add_argument(
        "--mask-frac", type=float, default=0.99, help="share of GT that must be covered for the mask op"
    )
    s.add_argument(
        "--group-by",
        action="append",
        metavar="SPEC",
        help="meta:<key> | height | kind | neg_kind ... (repeatable)",
    )
    s.add_argument("--height-bins", default="8,12,16,20,28,40", help="GT text-height bin edges in px")
    s.add_argument("--only-query", action="append", help="restrict to this query string (repeatable)")
    s.add_argument(
        "--fuzzy-min-len",
        type=int,
        default=0,
        help="leave out negative queries that are a one-edit variant with at least this many inked characters "
        "(fuzzy matching reports them on purpose); 0 = score them as negatives",
    )
    s.add_argument(
        "--margin-px",
        type=float,
        default=0.0,
        help="grow every detection outwards by this many px before coverage / spill (deployment margin; "
        "0 = bare boxes). Matching, corner error and jitter always use the bare boxes",
    )
    s.add_argument(
        "--extra-margins",
        default="",
        help="comma-separated px margins whose coverage / spill at --thr are added to the report under 'margins'",
    )
    s.add_argument(
        "--only-predicted-queries",
        action="store_true",
        help="only score queries that occur in the prediction file (e.g. the legacy detector knows one string)",
    )
    s.add_argument(
        "--jitter-gap",
        type=int,
        default=1,
        help="largest frame distance of a jitter pair (default 1: strictly consecutive frames)",
    )
    s.add_argument(
        "--limit", type=int, default=0, help="only the first N items of the index (match a prediction made with --limit)"
    )
    s.add_argument("--no-tracking", action="store_true", help="skip IDF1 / jitter")
    s.set_defaults(fn=cmd_score)

    c = sub.add_parser("compare", help="side-by-side table of several JSON reports")
    c.add_argument("reports", nargs="+")
    c.add_argument("--names", nargs="*", help="detector names (default: names stored in the reports)")
    c.add_argument(
        "--op", choices=["fixed", "best_f1", "mask"], default="fixed", help="operating point of the table"
    )
    c.add_argument("--format", choices=["md", "tsv", "json"], default="md")
    c.add_argument("--neg-kinds", action="store_true", help="also print the negative-query FPR by neg_kind")
    c.add_argument(
        "--slice", action="append", metavar="SPEC", help="also print a per-slice table (repeatable)"
    )
    c.add_argument(
        "--metric", default="recall", choices=sorted(rpt.SLICE_METRICS), help="metric of the slice table"
    )
    c.set_defaults(fn=cmd_compare)

    # heavier commands register themselves lazily
    for mod in ("baseline_ocr", "convert_old", "negatives"):
        try:
            m = __import__(f"qts.eval.{mod}", fromlist=["register"])
        except ImportError:  # module not written yet / optional deps missing
            continue
        m.register(sub)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr
    )
    args = build_parser().parse_args(argv)
    return int(args.fn(args) or 0)
