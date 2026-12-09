"""Human-readable tables for one report and side-by-side comparison of several reports."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)
OPS = ("fixed", "best_f1", "mask")
OP_LABEL = {"fixed": "fixed", "best_f1": "best-F1", "mask": "mask"}


def f(v: Any, nd: int = 3, pct: bool = False) -> str:
    if v is None:
        return "-"
    if isinstance(v, (int,)) and not isinstance(v, bool):
        return str(v)
    if pct:
        return f"{100 * v:.1f}%"
    return f"{v:.{nd}f}"


def dig(d: Any, *path: Any) -> Any:
    for p in path:
        if d is None:
            return None
        try:
            d = d[p]
        except (KeyError, IndexError, TypeError):
            return None
    return d


def load_report(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def _table(rows: list[list[str]], header: list[str]) -> str:
    w = [max(len(str(x)) for x in col) for col in zip(header, *rows)] if rows else [len(h) for h in header]
    line = lambda r: "  ".join(str(c).rjust(w[i]) if i else str(c).ljust(w[i]) for i, c in enumerate(r))
    return "\n".join([line(header), "  ".join("-" * x for x in w), *[line(r) for r in rows]])


def _iou_keys(rep: dict[str, Any]) -> list[str]:
    return [f"iou{int(round(t * 100))}" for t in rep["params"]["iou_thrs"]]


def op_row(rep: dict[str, Any], op: str) -> list[str] | None:
    b = dig(rep, "ops", op)
    if b is None:
        return None
    k0 = _iou_keys(rep)[0]
    k1 = _iou_keys(rep)[1] if len(_iou_keys(rep)) > 1 else k0
    i0, i1 = dig(b, "instance", k0), dig(b, "instance", k1)
    return [
        OP_LABEL[op],
        f(b["tau"], 2),
        f(i0["precision"]),
        f(i0["recall"]),
        f(i0["f1"]),
        f(i1["f1"]),
        f(dig(b, "coverage", "mean")),
        f(dig(b, "coverage", "frac_ge"), pct=True),
        f(dig(b, "spill", "ratio"), pct=True),
        f"{f(dig(b, 'corner_err', 'strict', 'mean'))}/{f(dig(b, 'corner_err', 'strict', 'p90'))}",
        f"{f(dig(b, 'corner_err', 'flip', 'mean'))}/{f(dig(b, 'corner_err', 'flip', 'p90'))}",
        f"{f(dig(b, 'tracking', 'jitter', 'mean'))}/{f(dig(b, 'tracking', 'jitter', 'p90'))}",
        f(dig(b, "tracking", "idf1")),
        f(dig(b, "query", "precision")),
        f(dig(b, "query", "recall")),
        f(dig(b, "query", "fpr")),
    ]


def format_report(rep: dict[str, Any]) -> str:
    keys = _iou_keys(rep)
    k0 = keys[0]
    k1 = keys[1] if len(keys) > 1 else keys[0]
    c = rep["counts"]
    out = [
        f"== {rep.get('name', '')}  eval={rep.get('eval_root', '-')}",
        f"cases {c['n_cases']} (positive {rep['n_pos_cases']}, ambiguous {c['n_ambiguous_cases']}), GT spans {rep['n_gt']}, "
        f"missing pred lines {c['n_missing_lines']}, extra {c['n_extra_lines']}",
        f"AP  {k0}: {f(dig(rep, 'ap', k0, 'ap'))}   {k1}: {f(dig(rep, 'ap', k1, 'ap'))}   "
        f"(positive queries only: {f(dig(rep, 'ap', k0 + '_pos', 'ap'))} / {f(dig(rep, 'ap', k1 + '_pos', 'ap'))})   "
        f"query AP: {f(dig(rep, 'ap', 'query', 'ap'))}",
    ]
    sp = rep.get("speed", {})
    if sp.get("n_frames"):
        out.append(
            f"speed: {f(sp['ms_per_frame_mean'], 1)} ms/frame mean, p50 {f(sp['ms_per_frame_p50'], 1)}, "
            f"p95 {f(sp['ms_per_frame_p95'], 1)} over {sp['n_frames']} frames"
        )
    pm = rep.get("params", {})
    if pm.get("margin_px"):
        out.append(f"coverage / spill below: boxes grown outwards by {pm['margin_px']:g} px first (--margin-px)")
    if rep.get("margins"):
        out.append(
            "coverage >= thr / spill at the fixed tau with grown boxes: "
            + "; ".join(
                f"+{m['margin_px']:g}px {f(dig(m, 'coverage', 'frac_ge'), pct=True)} / {f(dig(m, 'spill', 'ratio'), pct=True)}"
                for m in rep["margins"].values()
            )
        )
    mm = rep.get("mask_max_frac")
    header = [
        "op",
        "tau",
        f"P{k0[3:]}",
        f"R{k0[3:]}",
        f"F1_{k0[3:]}",
        f"F1_{k1[3:]}",
        "cov",
        "cov>=thr",
        "spill",
        "corner mean/p90",
        "corner(flip)",
        "jitter mean/p90",
        "IDF1",
        "qP",
        "qR",
        "qFPR",
    ]
    rows = [r for r in (op_row(rep, o) for o in OPS) if r]
    out += ["", _table(rows, header)]
    if rep["ops"].get("mask") is None:
        out.append(
            f"(mask op not reachable: best share of GT with coverage>={rep['params']['cover_thr']} is {f(mm, pct=True)})"
        )
    nb = dig(rep, "ops", "fixed", "query", "neg_by_kind") or {}
    if nb:
        rows = [[k, str(v["n"]), str(v["fp"]), f(v["fpr"], pct=True)] for k, v in nb.items()]
        out += [
            "",
            f"negative queries at the fixed threshold (tau={f(rep['ops']['fixed']['tau'], 2)})",
            _table(rows, ["neg_kind", "n", "false pos", "FPR"]),
        ]
    flip = dig(rep, "ops", "fixed", "corner_err", "flip_frac")
    if flip is not None:
        out.append(f"matched boxes whose corners fit better with the 180-degree flip: {f(flip, pct=True)}")
    for spec, groups in rep.get("slices", {}).items():
        out += ["", f"slice: {spec}"]
        if spec in ("height", "kind"):
            for op, g in groups.items():
                rows = [
                    [
                        name,
                        str(r["n_gt"]),
                        f(r["recall"]),
                        f(r["cov_mean"]),
                        f(r["cov_frac_ge"], pct=True),
                        f(r["corner_err_mean"]),
                        f(r.get("precision")),
                    ]
                    for name, r in g.items()
                ]
                out += [
                    f"  at {OP_LABEL[op]}:",
                    _table(rows, [spec, "n_gt", "recall", "cov", "cov>=thr", "corner", "prec"]),
                ]
        else:
            rows = []
            for name, b in groups.items():
                fx = dig(b, "ops", "fixed")
                bf = dig(b, "ops", "best_f1")
                rows.append(
                    [
                        name,
                        str(b["n_cases"]),
                        str(b["n_gt"]),
                        f(dig(b, "ap", k0, "ap")),
                        f(dig(fx, "instance", k0, "f1")),
                        f(dig(fx, "instance", k0, "recall")),
                        f(dig(bf, "instance", k0, "f1")),
                        f(dig(fx, "coverage", "frac_ge"), pct=True),
                        f(dig(fx, "spill", "ratio"), pct=True),
                    ]
                )
            out.append(
                _table(
                    rows, [spec, "cases", "GT", "AP", "F1@fixed", "R@fixed", "F1@best", "cov>=thr", "spill"]
                )
            )
    return "\n".join(out)


# ---------------------------------------------------------------------------------------- comparison
Getter = Callable[[dict[str, Any], str], Any]


def _col(*path: Any, pct: bool = False, nd: int = 3) -> Callable[[dict[str, Any], str], str]:
    def g(rep: dict[str, Any], op: str) -> str:
        p = [
            (
                op
                if x == "$op"
                else (_iou_keys(rep)[0] if x == "$i0" else (_iou_keys(rep)[-1] if x == "$i1" else x))
            )
            for x in path
        ]
        return f(dig(rep, *p), nd=nd, pct=pct)

    return g


def _pair(a: tuple, b: tuple) -> Callable[[dict[str, Any], str], str]:
    ga, gb = _col(*a), _col(*b)
    return lambda rep, op: f"{ga(rep, op)}/{gb(rep, op)}"


COMPARE_COLUMNS: list[tuple[str, Callable[[dict[str, Any], str], str]]] = [
    ("AP@.5", _col("ap", "$i0", "ap")),
    ("AP@.7", _col("ap", "$i1", "ap")),
    ("P", _col("ops", "$op", "instance", "$i0", "precision")),
    ("R", _col("ops", "$op", "instance", "$i0", "recall")),
    ("F1@.5", _col("ops", "$op", "instance", "$i0", "f1")),
    ("F1@.7", _col("ops", "$op", "instance", "$i1", "f1")),
    ("cov", _col("ops", "$op", "coverage", "mean")),
    ("cov>=.9", _col("ops", "$op", "coverage", "frac_ge", pct=True)),
    ("spill", _col("ops", "$op", "spill", "ratio", pct=True)),
    ("mask tau", _col("ops", "mask", "tau", nd=2)),
    ("mask spill", _col("ops", "mask", "spill", "ratio", pct=True)),
    (
        "corner m/p90",
        _pair(("ops", "$op", "corner_err", "strict", "mean"), ("ops", "$op", "corner_err", "strict", "p90")),
    ),
    (
        "jitter m/p90",
        _pair(("ops", "$op", "tracking", "jitter", "mean"), ("ops", "$op", "tracking", "jitter", "p90")),
    ),
    ("qAP", _col("ap", "query", "ap")),
    ("negFPR", _col("ops", "$op", "query", "fpr", pct=True)),
    ("IDF1", _col("ops", "$op", "tracking", "idf1")),
    ("ms/frame", lambda rep, op: f(dig(rep, "speed", "ms_per_frame_mean"), 1)),
]


def compare_table(reports: Sequence[dict[str, Any]], op: str = "fixed", fmt: str = "md") -> str:
    header = ["detector", *[c for c, _ in COMPARE_COLUMNS]]
    rows = [[r.get("name", "?"), *[g(r, op) for _, g in COMPARE_COLUMNS]] for r in reports]
    if fmt == "tsv":
        return "\n".join("\t".join(r) for r in [header, *rows])
    if fmt == "json":
        return json.dumps([dict(zip(header, r)) for r in rows], ensure_ascii=False, indent=1)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    return (
        f"operating point: {OP_LABEL[op]} (tau per detector: "
        + ", ".join(f"{r.get('name', '?')}={f(dig(r, 'ops', op, 'tau'), 2)}" for r in reports)
        + ")\n\n"
        + "\n".join(md)
    )


SLICE_METRICS = {
    "f1": ("instance", "$i0", "f1"),
    "precision": ("instance", "$i0", "precision"),
    "recall": ("instance", "$i0", "recall"),
    "cov": ("coverage", "mean"),
    "cov_frac_ge": ("coverage", "frac_ge"),
    "spill": ("spill", "ratio"),
    "corner": ("corner_err", "strict", "mean"),
}
GT_SLICE_KEYS = {
    "f1": None,
    "precision": "precision",
    "recall": "recall",
    "cov": "cov_mean",
    "cov_frac_ge": "cov_frac_ge",
    "spill": None,
    "corner": "corner_err_mean",
}


def slice_table(
    reports: Sequence[dict[str, Any]], spec: str, metric: str = "recall", op: str = "fixed", fmt: str = "md"
) -> str:
    """Rows = slice groups, columns = detectors, cells = ``metric`` at operating point ``op``."""
    groups: list[str] = []
    cells: dict[tuple[str, str], str] = {}
    for rep in reports:
        sl = dig(rep, "slices", spec)
        if sl is None:
            continue
        name = rep.get("name", "?")
        if spec in ("height", "kind"):
            key = GT_SLICE_KEYS.get(metric)
            for g, row in (sl.get(op) or {}).items():
                if g not in groups:
                    groups.append(g)
                cells[(g, name)] = f(row.get(key) if key else None, pct=metric == "cov_frac_ge")
                cells[(g, name + "#n")] = str(row["n_gt"])
        else:
            for g, b in sl.items():
                if g not in groups:
                    groups.append(g)
                path = [("$i0" if x == "$i0" else x) for x in SLICE_METRICS[metric]]
                path = [_iou_keys(rep)[0] if x == "$i0" else x for x in path]
                cells[(g, name)] = f(dig(b, "ops", op, *path), pct=metric in ("cov_frac_ge", "spill"))
                cells[(g, name + "#n")] = str(b["n_gt"])
    names = [r.get("name", "?") for r in reports]
    header = [spec, "n_gt", *names]
    rows = []
    for g in groups:
        n = next((cells[(g, nm + "#n")] for nm in names if (g, nm + "#n") in cells), "-")
        rows.append([g, n, *[cells.get((g, nm), "-") for nm in names]])
    if fmt == "tsv":
        return "\n".join("\t".join(r) for r in [header, *rows])
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * (len(header) - 1)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    return f"{metric} by {spec} at {OP_LABEL[op]}\n\n" + "\n".join(md)


def negkind_table(reports: Sequence[dict[str, Any]], op: str = "fixed", fmt: str = "md") -> str:
    """False-positive rate of the negative queries by ``neg_kind`` (query level), one column per detector."""
    kinds: list[str] = []
    for rep in reports:
        for k in dig(rep, "ops", op, "query", "neg_by_kind") or {}:
            if k not in kinds:
                kinds.append(k)
    names = [r.get("name", "?") for r in reports]
    rows = []
    for k in kinds:
        cells = []
        for rep in reports:
            v = dig(rep, "ops", op, "query", "neg_by_kind", k)
            cells.append(f"{f(v['fpr'], pct=True)} ({v['fp']}/{v['n']})" if v else "-")
        rows.append([k, *cells])
    header = ["neg_kind", *names]
    if fmt == "tsv":
        return "\n".join("\t".join(r) for r in [header, *rows])
    md = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] + ["---:"] * len(names)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    return f"negative-query false-positive rate at {OP_LABEL[op]}\n\n" + "\n".join(md)
