#!/usr/bin/env python
"""One-command final evaluation of a checkpoint: predict every eval set, score, compare with the OCR baselines.

    python tools/final_eval.py --ckpt runs/qts_s3/best.pt --name s3_best --out runs/final/s3_best [--device cuda]
        [--sets case_p2,ksp_subs] [--limit N] [--force] [--threads 4] [--thr 0.5]

Per eval set: ``qts.infer`` predicts the whole set (skipped when ``<out>/preds/<set>.jsonl`` is complete and was made by
the same checkpoint / limit / scales / decode), ``qts.eval.metrics.score`` scores it, and the OCR-pipeline baselines of the
set (if any) are scored with the same code and the same configuration. Everything is condensed into

* ``<out>/report.md``   hard line first (box accuracy), then the secondary numbers and the baseline comparison,
* ``<out>/summary.json`` the same numbers machine-readable (plus the verdicts),
* ``<out>/scores/<set>/<detector>.{json,txt}`` the full ``qts.eval`` reports, ``<out>/final_eval.log`` the log.

Operating point: the hard-line numbers are taken at the **fixed score threshold** ``--thr`` (default 0.5, the one the
in-training evaluation uses) so every detector is judged at one deployable setting; the report also lists the scorer's
``best_f1`` threshold and the ``mask`` threshold (highest threshold that still covers >= 99% of the targets with
coverage >= 90%). All metric definitions are those of ``qts.eval.metrics``; this script only reads them.
The decode config and input scales default to the run's ``config.yaml`` next to the checkpoint (the training-time
evaluation setting; fallback: the config stored inside the checkpoint).
"""

from __future__ import annotations

import os
import sys

# CPU thread caps have to be in the environment before numpy / torch / cv2 are imported.
_THREADS = "4"
for _i, _a in enumerate(sys.argv):
    if _a == "--threads" and _i + 1 < len(sys.argv):
        _THREADS = sys.argv[_i + 1]
    elif _a.startswith("--threads="):
        _THREADS = _a.split("=", 1)[1]
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = _THREADS

import argparse
import json
import logging
import time
import traceback
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qts.eval import report as rpt
from qts.eval.metrics import ScoreConfig, score
from qts.io import read_index

log = logging.getLogger("final_eval")

# ------------------------------------------------------------------------------------------------ hard line
# (key, label, comparison, threshold): the user's box-accuracy line (docs/DESIGN.md "约束与优先级").
HARD_LINE: tuple[tuple[str, str, str, float], ...] = (
    ("corner_mean", "corner err mean", "<=", 0.10),
    ("corner_p90", "corner err P90", "<=", 0.20),
    ("f1_gap", "F1@.5 - F1@.7", "<=", 0.05),
    ("jitter_mean", "jitter mean", "<=", 0.02),
    ("cov_frac", "targets covered >= 90%", ">=", 0.99),
)
OPTIONAL_CHECKS = {"jitter_mean"}  # only sets with clip sequences have it; absent = not applicable
BASE_DEVICE_DEFAULT = "OCR worker default (GPU if usable)"


@dataclass(frozen=True)
class BaselineSpec:
    """A detector the model is compared with. ``pred`` exists already, or is produced by ``qts.eval ocr-baseline``."""

    name: str
    pred: str | None = None  # existing prediction JSONL (repo-relative)
    from_raw: str | None = None  # OCR cache of the same frames: only the matching step runs (no OCR)
    generate: bool = False  # run OCR (CPU) when no prediction exists
    only_predicted_queries: bool = False  # the detector knows a few strings only (legacy): score those queries only
    device: str = BASE_DEVICE_DEFAULT
    match: str = "fuzzy"


@dataclass(frozen=True)
class SetSpec:
    name: str
    root: str
    group_by: tuple[str, ...] = ("height",)
    baselines: tuple[BaselineSpec, ...] = ()
    desc: str = ""


_P2 = "runs/eval_case_p2"
_P2_RAW = f"{_P2}/ocr_orig_fuzzy.ocr_raw_orig.jsonl"
_P2_BASELINES = (
    BaselineSpec("ocr_orig_fuzzy", pred=f"{_P2}/ocr_orig_fuzzy.jsonl"),
    BaselineSpec("ocr_orig_exact", pred=f"{_P2}/ocr_orig_exact.jsonl", match="exact"),
    BaselineSpec("legacy_v3", pred=f"{_P2}/legacy_v3.jsonl", only_predicted_queries=True, device="legacy OCR + template detector"),
)
SETS: tuple[SetSpec, ...] = (
    SetSpec("case_p2", "data/eval/case_p2", baselines=_P2_BASELINES, desc="case video, hand labelled frames"),
    SetSpec(
        "case_p2_tneg",
        "data/eval/case_p2_tneg",
        baselines=(BaselineSpec("ocr_orig_fuzzy", from_raw=_P2_RAW, generate=True),),
        desc="target string + its near-miss negatives",
    ),
    SetSpec(
        "case_p2_neg",
        "data/eval/case_p2_neg",
        baselines=(BaselineSpec("ocr_orig_fuzzy", from_raw=_P2_RAW, generate=True),),
        desc="many negative queries on the case frames",
    ),
    SetSpec(
        "ksp_subs",
        "data/eval/ksp_subs",
        baselines=(BaselineSpec("ocr_orig_fuzzy", generate=True, device="cpu"),),
        desc="subtitle tracking set, 4 clips",
    ),
    SetSpec("synth_heldout", "data/val/synth_heldout", desc="synthetic, held-out fonts / backgrounds"),
    SetSpec("lsvt_1k", "data/eval/lsvt_1k", desc="LSVT scene text"),
    SetSpec("ic15_500", "data/eval/ic15_500", desc="ICDAR 2015"),
    SetSpec("hiertext_500", "data/eval/hiertext_500", desc="HierText"),
)
SET_BY_NAME = {s.name: s for s in SETS}


def _abs(p: str | Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO / p


# ------------------------------------------------------------------------------------------------ prediction files
def expected_pairs(root: Path, limit: int | None = None) -> set[tuple[str, str]]:
    """(image, query) pairs a complete prediction file of the set contains (first ``limit`` items)."""
    out: set[tuple[str, str]] = set()
    for n, it in enumerate(read_index(root)):
        if limit is not None and n >= limit:
            break
        out.update((it.image, q.text) for q in it.queries)
    return out


def prediction_pairs(path: Path) -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    return set()  # truncated last line: incomplete
                out.add((d["image"], d["query"]))
    return out


def is_complete(path: Path, expected: set[tuple[str, str]]) -> bool:
    return path.exists() and expected <= prediction_pairs(path)


def _ckpt_id(ckpt: Path) -> dict[str, Any]:
    st = ckpt.stat()
    return {"path": str(ckpt), "size": st.st_size, "mtime": int(st.st_mtime)}


# ------------------------------------------------------------------------------------------------ model inference
class ModelRunner:
    """Loads the checkpoint once and predicts eval sets; the first image of a run is a warm-up (not timed)."""

    def __init__(
        self,
        ckpt: Path,
        device: str,
        threads: int,
        scales: str | None,
        amp: bool,
        use_ema: bool,
        config: Path | None = None,
        decode_over: dict[str, float] | None = None,
    ) -> None:
        import torch
        import yaml

        from qts.infer import Predictor, parse_scales
        from qts.model.decode import DecodeConfig

        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:  # already started
            pass
        import cv2

        cv2.setNumThreads(threads)
        raw = torch.load(str(ckpt), map_location="cpu", weights_only=False)
        cfg = raw.get("config") or {}
        # decode / scales: the run's config.yaml next to the checkpoint (what the in-training eval uses; the config stored
        # inside an older checkpoint can predate a later change of the decode threshold), else the stored one
        run_cfg = config or ckpt.parent / "config.yaml"
        self.config_source = "checkpoint"
        if run_cfg.exists():
            cfg = yaml.safe_load(run_cfg.read_text()) or cfg
            self.config_source = str(run_cfg)
        cfg = {**cfg, "decode": {**(cfg.get("decode") or {}), **(decode_over or {})}}
        dec = {k: v for k, v in (cfg.get("decode") or {}).items() if k in DecodeConfig.__dataclass_fields__}
        self.decode = DecodeConfig(**dec)
        train_scales = (cfg.get("train") or {}).get("eval_scales") or [1.0]
        self.scales = parse_scales(scales if scales else train_scales)
        self.step = raw.get("step")
        del raw
        if device.startswith("cuda"):
            torch.backends.cudnn.benchmark = True
        self.device = device
        self.predictor = Predictor.from_checkpoint(
            ckpt, device=device, use_ema=use_ema, amp=amp, decode=self.decode, scales=self.scales
        )
        self.weights = "ema" if use_ema else "raw"
        self._warm = False

    def config(self) -> dict[str, Any]:
        return {
            "decode": asdict(self.decode),
            "scales": list(self.scales),
            "weights": self.weights,
            "step": self.step,
            "config_source": self.config_source,
        }

    def warm_up(self, root: Path) -> None:
        if self._warm:
            return
        import cv2

        it = next(iter(read_index(root)))
        bgr = cv2.imread(str(root / it.image), cv2.IMREAD_COLOR)
        if bgr is not None:
            texts = list(dict.fromkeys(q.text for q in it.queries))[:4] or ["warm up"]
            for _ in range(2):
                self.predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), texts)
        self._warm = True

    def predict_set(self, root: Path, out: Path, limit: int | None) -> dict[str, float]:
        from qts.infer import run_evalset

        self.warm_up(root)
        return run_evalset(self.predictor, root, out, limit)


def predict_with_cache(
    runner: Any,
    spec: SetSpec,
    out_dir: Path,
    ckpt_id: dict[str, Any],
    limit: int | None,
    force: bool,
) -> tuple[Path, dict[str, Any]]:
    """Prediction file of ``spec`` (made now, or reused when complete and made with the same inputs)."""
    root = _abs(spec.root)
    pred = out_dir / "preds" / f"{spec.name}.jsonl"
    meta_path = pred.with_suffix(".meta.json")
    want = {"ckpt": ckpt_id, "limit": limit, **runner.config()}
    expected = expected_pairs(root, limit)
    if not force and meta_path.exists() and is_complete(pred, expected):
        have = json.loads(meta_path.read_text())
        if all(have.get(k) == v for k, v in want.items()):
            log.info("[%s] reuse complete prediction %s (%d lines)", spec.name, pred, len(expected))
            return pred, have
        log.info("[%s] existing prediction was made with other settings: redo", spec.name)
    t0 = time.time()
    summary = runner.predict_set(root, pred, limit)
    meta = {**want, "summary": summary, "device": runner.device, "seconds": round(time.time() - t0, 1)}
    if not is_complete(pred, expected):
        missing = len(expected - prediction_pairs(pred))
        raise RuntimeError(f"prediction {pred} is incomplete: {missing} of {len(expected)} (image, query) lines missing")
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    return pred, meta


# ------------------------------------------------------------------------------------------------ baselines
def ensure_baseline(
    b: BaselineSpec,
    spec: SetSpec,
    base_dir: Path,
    limit: int | None,
    threads: int,
    allow_generate: bool,
    force: bool,
) -> Path | None:
    """Prediction file of baseline ``b`` on ``spec`` or None (not available, reason logged)."""
    root = _abs(spec.root)
    expected = expected_pairs(root, limit)
    if b.pred:
        p = _abs(b.pred)
        if b.only_predicted_queries:  # knows a few strings only: it must have a line for every image of the set
            ok = p.exists() and {i for i, _ in expected} <= {i for i, _ in prediction_pairs(p)}
        else:
            ok = is_complete(p, expected)
        if ok:
            return p
        log.warning("[%s] baseline %s: %s missing or incomplete", spec.name, b.name, p)
        return None
    if not b.generate:
        return None
    full_expected = expected_pairs(root, None)
    full = base_dir / spec.name / f"{b.name}.jsonl"
    if not force and is_complete(full, full_expected):
        return full
    if not allow_generate:
        log.warning("[%s] baseline %s not generated yet (--no-baseline-gen)", spec.name, b.name)
        return None
    target = full if limit is None else base_dir.parent / f"baselines_limit{limit}" / spec.name / f"{b.name}.jsonl"
    if limit is not None and not force and is_complete(target, expected):
        return target
    from qts.eval.cli import main as eval_main

    argv = ["ocr-baseline", "--eval", str(root), "--out", str(target), "--config", "orig", "--match", b.match]
    if b.from_raw:
        argv += ["--raw", str(_abs(b.from_raw))]
    else:
        argv += ["--cpu", "--threads", str(threads)]
    if limit is not None:
        argv += ["--limit", str(limit)]
    if force and not b.from_raw:
        argv += ["--rerun"]
    log.info("[%s] generating baseline %s: %s", spec.name, b.name, " ".join(argv))
    t0 = time.time()
    eval_main(argv)
    log.info("[%s] baseline %s done in %.1f min", spec.name, b.name, (time.time() - t0) / 60)
    if not is_complete(target, expected):
        raise RuntimeError(f"baseline prediction {target} incomplete")
    return target


# ------------------------------------------------------------------------------------------------ metrics extraction
def _g(rep: dict[str, Any], *path: Any) -> Any:
    return rpt.dig(rep, *path)


def extract(rep: dict[str, Any], op: str = "fixed") -> dict[str, Any]:
    """Flat numbers of one ``qts.eval`` report at operating point ``op`` (everything is read, nothing recomputed)."""
    k0, k1 = rpt._iou_keys(rep)[0], rpt._iou_keys(rep)[-1]
    o = ["ops", op]
    f0, f1 = _g(rep, *o, "instance", k0, "f1"), _g(rep, *o, "instance", k1, "f1")
    row = {
        "op": op,
        "tau": _g(rep, *o, "tau"),
        "n_cases": rep.get("n_cases"),
        "n_pos_cases": rep.get("n_pos_cases"),
        "n_gt": rep.get("n_gt"),
        "n_missing_lines": _g(rep, "counts", "n_missing_lines"),
        "corner_mean": _g(rep, *o, "corner_err", "strict", "mean"),
        "corner_p90": _g(rep, *o, "corner_err", "strict", "p90"),
        "corner_n": _g(rep, *o, "corner_err", "strict", "n"),
        "p50": _g(rep, *o, "instance", k0, "precision"),
        "r50": _g(rep, *o, "instance", k0, "recall"),
        "f1_50": f0,
        "f1_70": f1,
        "f1_gap": (f0 - f1) if (f0 is not None and f1 is not None) else None,
        "p70": _g(rep, *o, "instance", k1, "precision"),
        "r70": _g(rep, *o, "instance", k1, "recall"),
        "ap50": _g(rep, "ap", k0, "ap"),
        "ap70": _g(rep, "ap", k1, "ap"),
        "jitter_mean": _g(rep, *o, "tracking", "jitter", "mean"),
        "jitter_p90": _g(rep, *o, "tracking", "jitter", "p90"),
        "jitter_n": _g(rep, *o, "tracking", "jitter", "n"),
        "cov_frac": _g(rep, *o, "coverage", "frac_ge"),
        "cov_mean": _g(rep, *o, "coverage", "mean"),
        "spill": _g(rep, *o, "spill", "ratio"),
        "idf1": _g(rep, *o, "tracking", "idf1"),
        "idsw": _g(rep, *o, "tracking", "idsw"),
        "query_ap": _g(rep, "ap", "query", "ap"),
        "query_fpr": _g(rep, *o, "query", "fpr"),
        "neg_by_kind": _g(rep, *o, "query", "neg_by_kind") or {},
        "ms_frame": _g(rep, "speed", "ms_per_frame_mean"),
        "ms_frame_p95": _g(rep, "speed", "ms_per_frame_p95"),
        "n_frames": _g(rep, "speed", "n_frames"),
    }
    return row


def extra_ops(rep: dict[str, Any]) -> dict[str, Any]:
    """The scorer's other operating points: best-F1 threshold and the mask threshold."""
    k0 = rpt._iou_keys(rep)[0]
    mk = _g(rep, "ops", "mask")
    return {
        "best_f1_tau": _g(rep, "ops", "best_f1", "tau"),
        "best_f1": _g(rep, "ops", "best_f1", "instance", k0, "f1"),
        "mask_tau": _g(mk, "tau") if mk else None,
        "mask_cov_frac": _g(mk, "coverage", "frac_ge") if mk else None,
        "mask_spill": _g(mk, "spill", "ratio") if mk else None,
        "mask_max_frac": rep.get("mask_max_frac"),
    }


def check_value(key: str, value: float | None) -> bool | None:
    """True / False against the hard line; None = not applicable (optional metric without data)."""
    for k, _label, cmp, thr in HARD_LINE:
        if k == key:
            if value is None:
                return None if key in OPTIONAL_CHECKS else False
            return value <= thr + 1e-12 if cmp == "<=" else value >= thr - 1e-12
    raise KeyError(key)


def verdict(row: dict[str, Any]) -> dict[str, Any]:
    checks = {k: check_value(k, row.get(k)) for k, *_ in HARD_LINE}
    applicable = {k: v for k, v in checks.items() if v is not None}
    return {"checks": checks, "pass": bool(applicable) and all(applicable.values()), "n_fail": sum(1 for v in applicable.values() if not v)}


# ------------------------------------------------------------------------------------------------ report
def _n(v: Any, nd: int = 3) -> str:
    return rpt.f(v, nd)


def _pct(v: Any) -> str:
    return rpt.f(v, pct=True)


def cell(row: dict[str, Any], key: str, fmt: Callable[[Any], str] = _n, ok: dict[str, Any] | None = None) -> str:
    s = fmt(row.get(key))
    if ok is None:
        return s
    c = ok.get(key)
    if c is None:
        return "n/a" if row.get(key) is None else s
    return f"{s} {'ok' if c else 'FAIL'}"


def hard_table(rows: Sequence[tuple[str, dict[str, Any]]]) -> str:
    head = [
        "set",
        "cases / GT",
        "corner mean (<=0.10)",
        "corner P90 (<=0.20)",
        "F1@.7",
        "F1@.5",
        "gap (<=0.05)",
        "jitter mean (<=0.02)",
        "covered>=90% (>=99%)",
        "spill",
        "verdict",
    ]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 2) + ["---"]) + "|"]
    for label, r in rows:
        v = verdict(r)
        c = v["checks"]
        jit = cell(r, "jitter_mean", _n, c)
        if r.get("jitter_n"):
            jit += f" (n={r['jitter_n']})"
        out.append(
            "| "
            + " | ".join(
                [
                    label,
                    f"{r.get('n_cases')} / {r.get('n_gt')}",
                    cell(r, "corner_mean", _n, c),
                    cell(r, "corner_p90", _n, c),
                    _n(r.get("f1_70")),
                    _n(r.get("f1_50")),
                    cell(r, "f1_gap", _n, c),
                    jit,
                    cell(r, "cov_frac", _pct, c),
                    _pct(r.get("spill")),
                    "PASS" if v["pass"] else f"FAIL ({v['n_fail']})",
                ]
            )
            + " |"
        )
    return "\n".join(out)


def prf_table(rows: Sequence[tuple[str, dict[str, Any], dict[str, Any]]]) -> str:
    head = ["set", "tau", "P@.5", "R@.5", "F1@.5", "AP@.5", "P@.7", "R@.7", "F1@.7", "AP@.7", "mask tau", "mask covered", "mask spill", "best-F1 tau"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for label, r, x in rows:
        if x.get("mask_tau") is None:
            mask = ["n/r", f"max {_pct(x.get('mask_max_frac'))}", "-"]
        else:
            mask = [_n(x["mask_tau"], 2), _pct(x["mask_cov_frac"]), _pct(x["mask_spill"])]
        out.append(
            "| "
            + " | ".join(
                [label, _n(r.get("tau"), 2)]
                + [_n(r.get(k)) for k in ("p50", "r50", "f1_50", "ap50", "p70", "r70", "f1_70", "ap70")]
                + mask
                + [_n(x.get("best_f1_tau"), 2)]
            )
            + " |"
        )
    return "\n".join(out)


def negkind_table(items: Sequence[tuple[str, dict[str, Any]]]) -> str:
    kinds: list[str] = []
    for _, r in items:
        for k in r.get("neg_by_kind") or {}:
            if k not in kinds:
                kinds.append(k)
    if not kinds:
        return "(no negative queries in the evaluated sets)"
    head = ["neg_kind", *[n for n, _ in items]]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * len(items)) + "|"]
    for k in kinds:
        cells = []
        for _, r in items:
            v = (r.get("neg_by_kind") or {}).get(k)
            cells.append(f"{_pct(v['fpr'])} ({v['fp']}/{v['n']})" if v else "-")
        out.append("| " + " | ".join([k, *cells]) + " |")
    return "\n".join(out)


def secondary_table(rows: Sequence[tuple[str, dict[str, Any], str]]) -> str:
    head = ["set", "IDF1", "ID switches", "query AP", "neg-query FPR", "ms / frame (mean)", "p95", "frames", "device"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 2) + ["---"]) + "|"]
    for label, r, dev in rows:
        out.append(
            "| "
            + " | ".join(
                [
                    label,
                    _n(r.get("idf1")),
                    str(r["idsw"]) if r.get("idsw") is not None else "-",
                    _n(r.get("query_ap")),
                    _pct(r.get("query_fpr")),
                    _n(r.get("ms_frame"), 1),
                    _n(r.get("ms_frame_p95"), 1),
                    str(r.get("n_frames") or "-"),
                    dev,
                ]
            )
            + " |"
        )
    return "\n".join(out)


def compare_table(entries: Sequence[tuple[str, dict[str, Any], str]]) -> str:
    head = [
        "detector",
        "corner mean / P90",
        "F1@.5",
        "F1@.7",
        "gap",
        "P@.5",
        "R@.5",
        "AP@.5",
        "AP@.7",
        "jitter mean",
        "covered>=90%",
        "spill",
        "IDF1",
        "neg FPR",
        "ms / frame (device)",
    ]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for label, r, dev in entries:
        out.append(
            "| "
            + " | ".join(
                [
                    label,
                    f"{_n(r.get('corner_mean'))} / {_n(r.get('corner_p90'))}",
                    _n(r.get("f1_50")),
                    _n(r.get("f1_70")),
                    _n(r.get("f1_gap")),
                    _n(r.get("p50")),
                    _n(r.get("r50")),
                    _n(r.get("ap50")),
                    _n(r.get("ap70")),
                    _n(r.get("jitter_mean")),
                    _pct(r.get("cov_frac")),
                    _pct(r.get("spill")),
                    _n(r.get("idf1")),
                    _pct(r.get("query_fpr")),
                    f"{_n(r.get('ms_frame'), 1)} ({dev})",
                ]
            )
            + " |"
        )
    return "\n".join(out)


@dataclass
class SetResult:
    spec: SetSpec
    row: dict[str, Any] | None = None  # model metrics at the fixed op
    extra: dict[str, Any] = field(default_factory=dict)
    verdict: dict[str, Any] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    score_json: str = ""
    baselines: dict[str, dict[str, Any]] = field(default_factory=dict)  # name -> {row, extra, device, note, score_json}
    baseline_notes: dict[str, str] = field(default_factory=dict)
    error: str | None = None
    same_query_row: dict[str, Any] | None = None  # model restricted to a query-limited baseline (legacy)


def model_device_label(meta: dict[str, Any]) -> str:
    dev = meta.get("device", "?")
    return f"{dev}, {meta.get('threads')} threads" if dev == "cpu" and meta.get("threads") else str(dev)


def build_report(
    name: str, args: dict[str, Any], model_cfg: dict[str, Any], results: Sequence[SetResult], thr: float
) -> str:
    ok = [r for r in results if r.row]
    L: list[str] = []
    L.append(f"# Final evaluation: {name}")
    L.append("")
    L.append(
        f"- checkpoint `{args['ckpt']}` (step {model_cfg.get('step')}, {model_cfg.get('weights')} weights), generated {datetime.now():%Y-%m-%d %H:%M}"
    )
    L.append(
        f"- device `{args['device']}`, CPU threads {args['threads']}, input scales {model_cfg.get('scales')}, "
        f"decode `bin_thr={model_cfg.get('decode', {}).get('bin_thr')} min_score={model_cfg.get('decode', {}).get('min_score')}` "
        f"(from {model_cfg.get('config_source')})"
        + (f", **limit {args['limit']} frames per set (smoke run, not a final number)**" if args.get("limit") else "")
    )
    L.append(
        f"- operating point of every table: **fixed score threshold tau = {thr}** (`qts.eval score --thr`); the mask and best-F1 "
        "thresholds are listed in table 2. Metrics are those of `qts.eval.metrics` (instance level, all queries pooled, "
        "IoU 0.5 matching for corner error / jitter; corner error and jitter in units of the target text height)."
    )
    L.append("")
    L.append("## 1. Hard line: boxes must hug the text")
    L.append("")
    L.append(
        "A cell reads `value ok|FAIL` against the line. corner error = mean distance of matched corners (IoU >= 0.5) / text height; "
        "F1 gap = F1@IoU0.5 - F1@IoU0.7; jitter = frame-to-frame corner displacement minus GT motion, tracked GT in consecutive "
        "frames only (n/a without clip sequences); covered = share of GT boxes whose area is >= 90% covered by the kept "
        "predictions; spill = predicted area outside every GT box. A missing value on a required metric counts as FAIL."
    )
    L.append("")
    L.append(hard_table([(r.spec.name, r.row) for r in ok]) if ok else "(no set evaluated)")
    L.append("")
    L.append("## 2. Detection quality and operating points")
    L.append("")
    L.append(
        prf_table([(r.spec.name, r.row, r.extra) for r in ok])
        if ok
        else "-"
    )
    L.append("")
    L.append(
        "`mask tau` = highest threshold at which >= 99% of the GT boxes are covered >= 90% (n/r: not reachable, best share shown); "
        "`mask covered` / `mask spill` are measured at that threshold."
    )
    L.append("")
    L.append("## 3. Secondary")
    L.append("")
    L.append("### Negative-query false-positive rate by `neg_kind` (query level, fixed tau)")
    L.append("")
    L.append(negkind_table([(r.spec.name, r.row) for r in ok]))
    L.append("")
    L.append("### IDF1, speed")
    L.append("")
    L.append(
        secondary_table([(r.spec.name, r.row, model_device_label(r.meta)) for r in ok])
        if ok
        else "-"
    )
    L.append("")
    L.append(
        "ms / frame = whole frame including all its queries (backbone + alignment/decoding of every query of the set, query "
        "encoding of strings not seen before); not the 1-query deployment figure. Per-set backbone / per-query split: "
        "`summary.json` -> `sets.<set>.meta.summary`."
    )
    L.append("")
    L.append("## 4. Against the OCR-pipeline baselines (same scorer, same tau, same query set)")
    L.append("")
    any_base = False
    for r in results:
        if not r.row:
            continue
        L.append(f"### {r.spec.name}")
        L.append("")
        if not r.baselines:
            note = "; ".join(f"{k}: {v}" for k, v in r.baseline_notes.items()) or "no OCR baseline run for this set"
            L.append(f"Baseline not run ({note}).")
            L.append("")
            continue
        any_base = True
        ent: list[tuple[str, dict[str, Any], str]] = [(name, r.row, model_device_label(r.meta))]
        for bname, b in r.baselines.items():
            if b.get("restricted_model_row") is not None:
                ent.append((f"{name} [only {b['n_queries']} query string(s) the {bname} knows]", b["restricted_model_row"], model_device_label(r.meta)))
            ent.append((bname + (" [its own query strings only]" if b.get("only_predicted_queries") else ""), b["row"], b["device"]))
        L.append(compare_table(ent))
        L.append("")
        for bname, note in r.baseline_notes.items():
            L.append(f"- {bname}: {note}")
        if r.baseline_notes:
            L.append("")
    if not any_base:
        L.append("(no baseline available in this run)")
        L.append("")
    failed = [r for r in results if r.error]
    if failed:
        L.append("## Failed sets")
        L.append("")
        for r in failed:
            L.append(f"- `{r.spec.name}`: {r.error}")
        L.append("")
    L.append("## Files")
    L.append("")
    L.append("- `summary.json`: every number above plus verdicts; `scores/<set>/<detector>.json|txt`: full scorer reports; `preds/<set>.jsonl`: model predictions (+ `.meta.json`); `final_eval.log`.")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ driver
def score_pred(
    spec: SetSpec, pred: Path, name: str, out_dir: Path, thr: float, limit: int | None, only_predicted: bool = False, only_queries: Sequence[str] = ()
) -> dict[str, Any]:
    cfg = ScoreConfig(
        tau=thr,
        name=name,
        group_by=spec.group_by,
        limit=limit,
        only_predicted_queries=only_predicted,
        only_queries=tuple(only_queries),
    )
    t0 = time.time()
    rep = score(_abs(spec.root), pred, cfg)
    d = out_dir / "scores" / spec.name
    d.mkdir(parents=True, exist_ok=True)
    stem = name.replace("/", "_")
    (d / f"{stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (d / f"{stem}.txt").write_text(rpt.format_report(rep) + "\n", encoding="utf-8")
    log.info("[%s] scored %s in %.1fs", spec.name, name, time.time() - t0)
    return rep


def evaluate_set(
    spec: SetSpec,
    runner: Any,
    ckpt_id: dict[str, Any],
    a: argparse.Namespace,
    out_dir: Path,
    model_label: str,
) -> SetResult:
    res = SetResult(spec)
    limit = a.limit or None
    try:
        pred, meta = predict_with_cache(runner, spec, out_dir, ckpt_id, limit, a.force)
        meta = {**meta, "threads": a.threads}
        res.meta = meta
        rep = score_pred(spec, pred, model_label, out_dir, a.thr, limit)
        res.row, res.extra = extract(rep), extra_ops(rep)
        res.verdict = verdict(res.row)
        res.score_json = str((out_dir / "scores" / spec.name / f"{model_label}.json").relative_to(out_dir))
    except Exception as exc:
        log.error("[%s] model evaluation failed: %s\n%s", spec.name, exc, traceback.format_exc())
        res.error = f"{type(exc).__name__}: {exc}"
        return res
    if a.no_baselines:
        return res
    base_dir = _abs(a.baseline_dir)
    for b in spec.baselines:
        try:
            if b.generate and b.from_raw is None and spec.name in a.skip_baseline_gen:
                res.baseline_notes[b.name] = "not run (OCR on the CPU is too slow for this set; use --baseline-sets to include it)"
                continue
            bp = ensure_baseline(b, spec, base_dir, limit, a.threads, not a.no_baseline_gen, a.force_baselines)
            if bp is None:
                res.baseline_notes[b.name] = "no prediction available (not run)"
                continue
            brep = score_pred(spec, bp, b.name, out_dir, a.thr, limit, only_predicted=b.only_predicted_queries)
            entry: dict[str, Any] = {
                "row": extract(brep),
                "extra": extra_ops(brep),
                "device": b.device,
                "pred": str(bp),
                "only_predicted_queries": b.only_predicted_queries,
            }
            tj = bp.with_suffix(".timing.json")
            if tj.exists():
                t = json.loads(tj.read_text())
                if t.get("device"):
                    entry["device"] = f"cpu, {t['threads']} threads" if t.get("device") == "cpu" and t.get("threads") else t["device"]
            if b.only_predicted_queries:
                queries = sorted({k[1] for k in prediction_pairs(bp)})
                entry["n_queries"] = len(queries)
                mrep = score_pred(spec, pred, f"{model_label}__only_{b.name}_queries", out_dir, a.thr, limit, only_queries=queries)
                entry["restricted_model_row"] = extract(mrep)
                res.baseline_notes[b.name] = f"scored on the {len(queries)} query string(s) it knows; the model is re-scored on the same strings for a like-for-like row"
            res.baselines[b.name] = entry
        except Exception as exc:
            log.error("[%s] baseline %s failed: %s\n%s", spec.name, b.name, exc, traceback.format_exc())
            res.baseline_notes[b.name] = f"failed: {type(exc).__name__}: {exc}"
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint (e.g. runs/qts_s3/best.pt)")
    ap.add_argument("--name", required=True, help="detector name in the tables, e.g. s3_best")
    ap.add_argument("--out", required=True, help="output directory (e.g. runs/final/s3_best)")
    ap.add_argument("--device", default="cuda", help="cuda | cuda:N | cpu (default cuda)")
    ap.add_argument("--sets", default="all", help=f"comma-separated subset of: {', '.join(SET_BY_NAME)} (default all)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames of every set (smoke test)")
    ap.add_argument("--force", action="store_true", help="redo the model predictions even when complete")
    ap.add_argument("--thr", type=float, default=0.5, help="fixed score threshold of the hard-line numbers (default 0.5)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of this process and of the OCR worker (default 4)")
    ap.add_argument("--config", default=None, help="training config.yaml for decode / scales (default: <ckpt dir>/config.yaml, else the one stored in the checkpoint)")
    ap.add_argument("--min-score", type=float, default=None, help="override decode min_score")
    ap.add_argument("--bin-thr", type=float, default=None, help="override decode bin_thr")
    ap.add_argument("--scales", default=None, help="input scales, e.g. 1.0,0.5 (default: eval_scales stored in the checkpoint)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-ema", action="store_true", help="raw weights instead of the EMA")
    ap.add_argument("--no-baselines", action="store_true", help="model only")
    ap.add_argument("--no-baseline-gen", action="store_true", help="use existing baseline predictions only, never run OCR")
    ap.add_argument("--force-baselines", action="store_true", help="regenerate the generated baselines (re-runs the OCR)")
    ap.add_argument(
        "--baseline-sets",
        default="",
        help="sets whose OCR baseline may be generated by running OCR (comma-separated). Default: only those that "
        "need no OCR run or are cheap enough (see DEFAULT_OCR_SETS)",
    )
    ap.add_argument("--baseline-dir", default="runs/final/baselines", help="shared cache of generated baseline predictions")
    return ap.parse_args(argv)


DEFAULT_OCR_SETS = ("ksp_subs",)  # sets where running the OCR on the CPU is acceptable; others report "baseline not run"


def run(a: argparse.Namespace, runner: Any | None = None) -> int:
    out_dir = _abs(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out_dir / "final_eval.log", encoding="utf-8")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stderr), fh],
        force=True,
    )
    names = list(SET_BY_NAME) if a.sets == "all" else [s.strip() for s in a.sets.split(",") if s.strip()]
    unknown = [n for n in names if n not in SET_BY_NAME]
    if unknown:
        raise SystemExit(f"unknown set(s) {unknown}; choose from {list(SET_BY_NAME)}")
    ocr_sets = set(DEFAULT_OCR_SETS) | {s.strip() for s in a.baseline_sets.split(",") if s.strip()}
    a.skip_baseline_gen = {s.name for s in SETS if any(b.generate and not b.from_raw for b in s.baselines)} - ocr_sets
    log.info("final eval %s: ckpt=%s device=%s threads=%d limit=%s sets=%s", a.name, a.ckpt, a.device, a.threads, a.limit or "all", names)
    ckpt = _abs(a.ckpt)
    if runner is None:
        over = {k: v for k, v in (("min_score", a.min_score), ("bin_thr", a.bin_thr)) if v is not None}
        runner = ModelRunner(
            ckpt, a.device, a.threads, a.scales, not a.no_amp, not a.no_ema, _abs(a.config) if a.config else None, over
        )
    ckpt_id = _ckpt_id(ckpt)
    t0 = time.time()
    results = [evaluate_set(SET_BY_NAME[n], runner, ckpt_id, a, out_dir, a.name) for n in names]
    args_d = {"ckpt": a.ckpt, "device": a.device, "threads": a.threads, "limit": a.limit or None}
    md = build_report(a.name, args_d, runner.config(), results, a.thr)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    summary = {
        "name": a.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "args": args_d,
        "tau": a.thr,
        "model": runner.config(),
        "hard_line": [{"key": k, "label": lab, "cmp": c, "thr": t} for k, lab, c, t in HARD_LINE],
        "sets": {
            r.spec.name: {
                "root": r.spec.root,
                "error": r.error,
                "metrics": r.row,
                "operating_points": r.extra,
                "verdict": r.verdict,
                "meta": r.meta,
                "score_json": r.score_json,
                "baselines": r.baselines,
                "baseline_notes": r.baseline_notes,
            }
            for r in results
        },
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=str) + "\n", encoding="utf-8")
    log.info("wrote %s and %s (%.1f min)", out_dir / "report.md", out_dir / "summary.json", (time.time() - t0) / 60)
    return 1 if any(r.error for r in results) else 0


def main(argv: Sequence[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
