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

Scoring conventions (all detectors, one setting): ``--fuzzy-min-len`` (default 6, 0 = strict) leaves one-edit variants of
on-screen strings with >= N inked characters out of the false positives (docs/DESIGN.md "模糊匹配") and the report lists
their hit rate instead; the hard-line table scores only each set's ``hard_queries`` (the hand-labelled ones, see
``SetSpec``); "targets covered >= 90%" is judged with detections grown outwards by the deployment margin (1 px, the
``qts.track`` default) and listed bare / +1 px / +2 px.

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
import hashlib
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
from qts.eval.by_query import QueryRow, load_dets, span_stats, summarize
from qts.eval.fuzzy import variant_hit_stats
from qts.eval.metrics import ScoreConfig, margin_key, score
from qts.io import read_index

log = logging.getLogger("final_eval")

# ------------------------------------------------------------------------------------------------ hard line
# (key, label, comparison, threshold): the user's box-accuracy line (docs/DESIGN.md "约束与优先级").
HARD_LINE: tuple[tuple[str, str, str, float], ...] = (
    ("corner_mean", "corner err mean", "<=", 0.10),
    ("corner_p90", "corner err P90", "<=", 0.20),
    ("f1_gap", "F1@.5 - F1@.7", "<=", 0.05),
    ("jitter_mean", "jitter mean", "<=", 0.02),
    ("cov_frac_m1", "targets covered >= 90% (+1 px margin)", ">=", 0.99),
)
DEPLOY_MARGIN = 1.0  # px; the hard-line coverage is judged with the boxes grown by this (qts.track PostConfig.margin_px at 720p)
MARGINS = (1.0, 2.0)  # px; coverage with the grown boxes is listed for these (bare is always there)
THR_SWEEP = (0.3, 0.4, 0.5)  # thresholds of the target-name table (the masking threshold is chosen there)
FUZZY_MIN_LEN = 6  # default of --fuzzy-min-len (docs/DESIGN.md "模糊匹配")
BY_QUERY_MAX_ROWS = 30
TARGET_NAME = "大汉奸陈睿开拍 现招募大汉三名"  # the one hand-labelled query of the case video (only used in SETS below)
OPTIONAL_CHECKS = {"jitter_mean"}  # only sets with clip sequences have it; absent = not applicable
BASE_DEVICE_DEFAULT = "OCR worker default (GPU if usable)"
# OCR-baseline settings the script passes explicitly (never left to the worker's defaults) and records in the baseline metadata
OCR_CONFIG, OCR_VERSION, OCR_MODEL, OCR_DET_THRESH, OCR_BOX_THRESH, OCR_MIN_RATIO = "orig", "v6", "medium", 0.3, 0.5, 0.5
TIMING_BASIS = (
    "steady-state inference: `torch.backends.cudnn.benchmark` is OFF (no cuDNN algorithm search inside the timed calls, also on "
    "the variable-size sets), the first frame of every set is run twice untimed as warm-up, CUDA is synchronised around every "
    "timed stage"
)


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
    """An eval set. ``hard_queries``: the queries whose ground truth is reliable (hand labelled); the hard-line numbers
    of the set are taken on these only (empty = every query of the set). The other positives (OCR generated) have boxes
    that include neighbouring icons: they only appear in the full-set rows of the secondary part, without a verdict."""

    name: str
    root: str
    group_by: tuple[str, ...] = ("height",)
    baselines: tuple[BaselineSpec, ...] = ()
    desc: str = ""
    hard_queries: tuple[str, ...] = ()
    in_hard_table: bool = True  # False: the set has no hard-line row (its hard queries are scored in another set)
    auto_gt: bool = False  # the full set also holds OCR-generated positives (unreliable boxes)
    thr_sweep: bool = False  # extra table of the hard queries at THR_SWEEP thresholds
    by_query: bool = False  # per-query box table at the end of the report (hard queries, else all)


_P2 = "runs/eval_case_p2"
_P2_RAW = f"{_P2}/ocr_orig_fuzzy.ocr_raw_orig.jsonl"
_P2_BASELINES = (
    BaselineSpec("ocr_orig_fuzzy", pred=f"{_P2}/ocr_orig_fuzzy.jsonl"),
    BaselineSpec("ocr_orig_exact", pred=f"{_P2}/ocr_orig_exact.jsonl", match="exact"),
    BaselineSpec("legacy_v3", pred=f"{_P2}/legacy_v3.jsonl", only_predicted_queries=True, device="legacy OCR + template detector"),
)
SETS: tuple[SetSpec, ...] = (
    SetSpec(
        "case_p2",
        "data/eval/case_p2",
        baselines=_P2_BASELINES,
        desc="case video, hand labelled target name",
        hard_queries=(TARGET_NAME,),
        auto_gt=True,
        thr_sweep=True,
        by_query=True,
    ),
    SetSpec(
        "case_p2_tneg",
        "data/eval/case_p2_tneg",
        baselines=(BaselineSpec("ocr_orig_fuzzy", from_raw=_P2_RAW, generate=True),),
        desc="target string + its near-miss negatives",
        hard_queries=(TARGET_NAME,),
        in_hard_table=False,
    ),
    SetSpec(
        "case_p2_neg",
        "data/eval/case_p2_neg",
        baselines=(BaselineSpec("ocr_orig_fuzzy", from_raw=_P2_RAW, generate=True),),
        desc="many negative queries on the case frames (positives besides the target are OCR generated)",
        hard_queries=(TARGET_NAME,),
        in_hard_table=False,
        auto_gt=True,
    ),
    SetSpec(
        "ksp_subs",
        "data/eval/ksp_subs",
        baselines=(BaselineSpec("ocr_orig_fuzzy", generate=True, device="cpu"),),
        desc="subtitle tracking set, 4 clips",
        by_query=True,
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


def _file_id(path: Path) -> dict[str, Any]:
    """Cheap identity of a file whose content may change under the same path (size + mtime)."""
    st = path.stat()
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


def _ckpt_id(ckpt: Path) -> dict[str, Any]:
    """Cache identity of a checkpoint: the content hash (``best.pt`` is overwritten by the training under the same path);
    path and mtime are informational only."""
    h = hashlib.sha256()
    with ckpt.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "size": ckpt.stat().st_size, "path": str(ckpt), "mtime": int(ckpt.stat().st_mtime)}


def _ckpt_key(ckpt_id: dict[str, Any]) -> dict[str, Any]:
    return {"sha256": ckpt_id.get("sha256"), "size": ckpt_id.get("size")}


def _set_key(root: Path) -> dict[str, Any]:
    """Identity of the eval set a prediction file belongs to (its index; frames are referenced by name)."""
    idx = root / "index.jsonl"
    return _file_id(idx) if idx.exists() else {}


def _diff_keys(want: dict[str, Any], have: dict[str, Any]) -> list[str]:
    return [k for k, v in want.items() if have.get(k) != v]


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
        dec_all = cfg.get("decode") or {}
        dec = {k: v for k, v in dec_all.items() if k in DecodeConfig.__dataclass_fields__}
        if len(dec) != len(dec_all):
            log.warning("decode keys not known to DecodeConfig are ignored: %s", sorted(set(dec_all) - set(dec)))
        self.decode = DecodeConfig(**dec)
        train_scales = (cfg.get("train") or {}).get("eval_scales") or [1.0]
        self.scales = parse_scales(scales if scales else train_scales)
        self.step = raw.get("step")
        del raw
        # benchmark mode would run a cuDNN algorithm search for every new input shape inside the timed calls; the variable-size
        # sets (every image a different size) would then report search time as inference time
        torch.backends.cudnn.benchmark = False
        self.device = device
        self.threads = threads
        self.torch_version = torch.__version__
        self.predictor = Predictor.from_checkpoint(
            ckpt, device=device, use_ema=use_ema, amp=amp, decode=self.decode, scales=self.scales
        )
        self.weights = "ema" if use_ema else "raw"
        self.amp = bool(self.predictor.amp)  # effective: Predictor ignores amp off the GPU
        self._warm: set[str] = set()

    def config(self) -> dict[str, Any]:
        """Everything that changes the predictions or their timings: part of the prediction-cache key."""
        cpu = self.device == "cpu"
        return {
            "decode": asdict(self.decode),
            "scales": list(self.scales),
            "weights": self.weights,
            "step": self.step,
            "config_source": self.config_source,
            "amp": self.amp,
            "device": self.device,
            "threads": self.threads if cpu else None,  # CPU timings depend on it (GPU ones do not)
            "cudnn_benchmark": False,
            "torch": self.torch_version,
        }

    def warm_up(self, root: Path) -> None:
        """Two untimed passes on the first frame of every set (per set: other image sizes, other first-use costs)."""
        if str(root) in self._warm:
            return
        import cv2

        it = next(iter(read_index(root)))
        bgr = cv2.imread(str(root / it.image), cv2.IMREAD_COLOR)
        if bgr is not None:
            texts = list(dict.fromkeys(q.text for q in it.queries))[:4] or ["warm up"]
            for _ in range(2):
                self.predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), texts)
        self._warm.add(str(root))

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
    """Prediction file of ``spec`` (made now, or reused when complete and made with the same inputs).

    Cache key = checkpoint content hash, limit, eval-set index identity, and everything ``runner.config()`` lists (decode,
    scales, weights, effective amp, device, CPU threads, cuDNN mode, torch version, config source)."""
    root = _abs(spec.root)
    pred = out_dir / "preds" / f"{spec.name}.jsonl"
    meta_path = pred.with_suffix(".meta.json")
    want = {"ckpt": _ckpt_key(ckpt_id), "limit": limit, "set": _set_key(root), "device": runner.device, **runner.config()}
    expected = expected_pairs(root, limit)
    if not force and meta_path.exists() and is_complete(pred, expected):
        have = json.loads(meta_path.read_text())
        diff = _diff_keys(want, have)
        if not diff:
            log.info("[%s] reuse complete prediction %s (%d lines)", spec.name, pred, len(expected))
            return pred, have
        log.info("[%s] existing prediction was made with other settings (%s differ): redo", spec.name, ", ".join(diff))
    meta_path.unlink(missing_ok=True)  # a half-written run must not leave metadata of the previous one behind
    t0 = time.time()
    summary = runner.predict_set(root, pred, limit)
    meta = {**want, "ckpt_path": ckpt_id.get("path"), "ckpt_mtime": ckpt_id.get("mtime"), "summary": summary, "seconds": round(time.time() - t0, 1)}
    if not is_complete(pred, expected):
        missing = len(expected - prediction_pairs(pred))
        raise RuntimeError(f"prediction {pred} is incomplete: {missing} of {len(expected)} (image, query) lines missing")
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")
    return pred, meta


# ------------------------------------------------------------------------------------------------ baselines
def baseline_want(b: BaselineSpec) -> dict[str, Any]:
    """Settings that decide the content of a generated baseline prediction file (compared before every reuse)."""
    raw = _abs(b.from_raw) if b.from_raw else None
    return {
        "config": OCR_CONFIG,
        "ocr_model": f"PP-OCR{OCR_VERSION}-{OCR_MODEL}",
        "det_thresh": OCR_DET_THRESH,
        "box_thresh": OCR_BOX_THRESH,
        "match": b.match,
        "min_ratio": OCR_MIN_RATIO,
        "from_raw": b.from_raw,
        "raw": _file_id(raw) if raw is not None and raw.exists() else None,
    }


# keys whose change leaves the OCR cache valid: only the matching step has to run again
_MATCH_ONLY_KEYS = {"match", "min_ratio"}


def baseline_meta_path(pred: Path) -> Path:
    return pred.with_suffix(".meta.json")


def check_baseline_meta(pred: Path, want: dict[str, Any]) -> tuple[bool, list[str], str]:
    """(ok, differing keys, reason): the baseline file next to its metadata must have been made with ``want``."""
    mp = baseline_meta_path(pred)
    if not mp.exists():
        return False, list(want), "no metadata file (made with unknown settings)"
    try:
        have = json.loads(mp.read_text())
    except json.JSONDecodeError:
        return False, list(want), "unreadable metadata file"
    diff = _diff_keys(want, have)
    return (not diff), diff, ("settings differ: " + ", ".join(f"{k} {have.get(k)!r} -> {want[k]!r}" for k in diff)) if diff else ""


def write_baseline_meta(pred: Path, want: dict[str, Any], **extra: Any) -> None:
    meta = {**want, **extra, "created": datetime.now().isoformat(timespec="seconds")}
    baseline_meta_path(pred).write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")


def archive_stale(pred: Path, with_raw: bool) -> None:
    """Move a stale baseline aside (``.stale-<time>`` suffix) instead of overwriting it; the raw OCR cache only when asked."""
    stamp = datetime.now().strftime("%Y%m%d%H%M%S")
    names = [pred, pred.with_suffix(".timing.json"), baseline_meta_path(pred)]
    if with_raw:
        names.append(pred.with_suffix(f".ocr_raw_{OCR_CONFIG}.jsonl"))
    for p in names:
        if p.exists():
            q = p.with_name(p.name + f".stale-{stamp}")
            p.rename(q)
            log.warning("moved stale baseline file %s -> %s", p, q.name)


def ensure_baseline(
    b: BaselineSpec,
    spec: SetSpec,
    base_dir: Path,
    limit: int | None,
    threads: int,
    allow_ocr: bool,
    force: bool,
    ocr_gpu: bool = False,
) -> tuple[Path | None, str]:
    """(prediction file of baseline ``b`` on ``spec`` or None, note for the report).

    ``allow_ocr`` is the one switch for really running the OCR: a baseline that needs an OCR run (no usable cache) is not
    produced without it. A ``from_raw`` baseline never runs OCR (matching on a cache that has to exist and cover every
    image). Every OCR run gets the script's device / thread options. Generated baselines are reused only when the
    metadata next to them equals ``baseline_want``; otherwise they are rebuilt (stale files are moved aside) or, when that
    needs an OCR run that is not allowed, reported as stale."""
    root = _abs(spec.root)
    expected = expected_pairs(root, limit)
    if b.pred:
        p = _abs(b.pred)
        if b.only_predicted_queries:  # knows a few strings only: it must have a line for every image of the set
            ok = p.exists() and {i for i, _ in expected} <= {i for i, _ in prediction_pairs(p)}
        else:
            ok = is_complete(p, expected)
        if ok:
            return p, ""
        log.warning("[%s] baseline %s: %s missing or incomplete", spec.name, b.name, p)
        return None, f"prediction file {p} missing or incomplete"
    if not b.generate:
        return None, "no prediction available (not run)"
    raw_path = _abs(b.from_raw) if b.from_raw else None
    if raw_path is not None:
        if not raw_path.exists():
            msg = f"OCR cache {b.from_raw} not found; baseline not built (this tool never runs OCR for a cache-based baseline)"
            log.error("[%s] baseline %s: %s", spec.name, b.name, msg)
            return None, msg
        from qts.eval.baseline_ocr import read_raw

        missing_imgs = {i for i, _ in expected} - set(read_raw(raw_path))
        if missing_imgs:
            msg = f"OCR cache {b.from_raw} lacks {len(missing_imgs)} of the set's frames (e.g. {min(missing_imgs)}); baseline not built"
            log.error("[%s] baseline %s: %s", spec.name, b.name, msg)
            return None, msg
    want = baseline_want(b)
    full_expected = expected_pairs(root, None)
    full = base_dir / spec.name / f"{b.name}.jsonl"
    target = full if limit is None else base_dir.parent / f"baselines_limit{limit}" / spec.name / f"{b.name}.jsonl"
    cands = [(full, full_expected)] + ([(target, expected)] if limit is not None else [])
    stale: list[tuple[Path, list[str], str]] = []
    if not force:
        for cand, exp in cands:
            if not is_complete(cand, exp):
                continue
            ok, diff, why = check_baseline_meta(cand, want)
            if ok:
                log.info("[%s] baseline %s: reuse %s", spec.name, b.name, cand)
                return cand, ""
            log.warning("[%s] baseline %s: existing %s is stale: %s", spec.name, b.name, cand, why)
            stale.append((cand, diff, why))
    # a rebuild from the existing OCR cache (match setting changed only) needs no OCR; anything else does
    own_raw = target.with_suffix(f".ocr_raw_{OCR_CONFIG}.jsonl")
    cache_ok = bool(stale) and not force and all(c == target and set(d) <= _MATCH_ONLY_KEYS for c, d, _ in stale) and own_raw.exists()
    needs_ocr = raw_path is None and not cache_ok
    if needs_ocr and not allow_ocr:
        if stale:
            why = stale[0][2]
            msg = f"baseline stale ({why}), not rerun (OCR is switched off for this set: --no-baseline-gen or not in --baseline-sets)"
        else:
            msg = "not generated yet and OCR is switched off for this set (--no-baseline-gen, or not in --baseline-sets)"
        log.warning("[%s] baseline %s: %s", spec.name, b.name, msg)
        return None, msg
    if stale or force:
        archive_stale(target, with_raw=needs_ocr)
    from qts.eval.cli import main as eval_main

    argv = [
        "ocr-baseline", "--eval", str(root), "--out", str(target),
        "--config", OCR_CONFIG, "--match", b.match, "--min-ratio", str(OCR_MIN_RATIO),
        "--ocr-version", OCR_VERSION, "--ocr-model", OCR_MODEL,
        "--det-thresh", str(OCR_DET_THRESH), "--box-thresh", str(OCR_BOX_THRESH),
        "--threads", str(threads),
    ]  # fmt: skip
    if not ocr_gpu:
        argv.append("--cpu")
    if raw_path is not None:
        argv += ["--raw", str(raw_path)]
    if limit is not None:
        argv += ["--limit", str(limit)]
    log.info("[%s] %s baseline %s: %s", spec.name, "running OCR for" if needs_ocr else "rebuilding (no OCR)", b.name, " ".join(argv))
    t0 = time.time()
    eval_main(argv)
    log.info("[%s] baseline %s done in %.1f min", spec.name, b.name, (time.time() - t0) / 60)
    if not is_complete(target, expected):
        raise RuntimeError(f"baseline prediction {target} incomplete")
    write_baseline_meta(
        target, want, limit=limit, ocr_ran=needs_ocr, ocr_device=("gpu" if ocr_gpu else "cpu") if needs_ocr else None,
        ocr_threads=threads if needs_ocr else None, argv=argv,
    )  # fmt: skip
    return target, ""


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
        **{f"cov_frac_m{margin_key(m)}": _g(rep, "margins", margin_key(m), "coverage", "frac_ge") for m in MARGINS},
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
            return bool(value <= thr + 1e-12) if cmp == "<=" else bool(value >= thr - 1e-12)  # plain bool: summary.json must not stringify numpy bools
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


def hard_table(rows: Sequence[tuple[str, dict[str, Any]]], verdicts: bool = True) -> str:
    """Hard-line table. ``verdicts=False``: the same numbers without ok / FAIL / PASS (rows whose ground truth is not reliable)."""
    head = [
        "set",
        "cases / GT",
        "corner mean (<=0.10)",
        "corner P90 (<=0.20)",
        "F1@.7",
        "F1@.5",
        "gap (<=0.05)",
        "jitter mean (<=0.02)",
        "covered>=90% bare (shown only)",
        f"covered>=90% +{DEPLOY_MARGIN:g} px = deployed margin (>=99%)",
        "covered>=90% +2 px (shown only)",
        "spill (bare)",
    ]
    if verdicts:
        head.append("verdict")
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - (2 if verdicts else 1))) + ("|---|" if verdicts else "|")]
    for label, r in rows:
        v = verdict(r)
        c = v["checks"] if verdicts else None
        jit = cell(r, "jitter_mean", _n, c)
        if r.get("jitter_n"):
            jit += f" (n={r['jitter_n']})"
        cells = [
            label,
            f"{r.get('n_cases')} / {r.get('n_gt')}",
            cell(r, "corner_mean", _n, c),
            cell(r, "corner_p90", _n, c),
            _n(r.get("f1_70")),
            _n(r.get("f1_50")),
            cell(r, "f1_gap", _n, c),
            jit,
            _pct(r.get("cov_frac")),
            cell(r, "cov_frac_m1", _pct, c),
            _pct(r.get("cov_frac_m2")),
            _pct(r.get("spill")),
        ]
        if verdicts:
            cells.append("PASS" if v["pass"] else f"FAIL ({v['n_fail']})")
        out.append("| " + " | ".join(cells) + " |")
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
        f"covered>=90% bare / +{DEPLOY_MARGIN:g} px",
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
                    f"{_pct(r.get('cov_frac'))} / {_pct(r.get('cov_frac_m1'))}",
                    _pct(r.get("spill")),
                    _n(r.get("idf1")),
                    _pct(r.get("query_fpr")),
                    f"{_n(r.get('ms_frame'), 1)} ({dev})",
                ]
            )
            + " |"
        )
    return "\n".join(out)


def thr_table(rows: Sequence[tuple[float, dict[str, Any]]]) -> str:
    """Hard queries at several score thresholds (the masking threshold is picked here)."""
    head = ["tau", "P@.5", "R@.5", "F1@.5", "F1@.7", "covered>=90% bare", f"+{MARGINS[0]:g} px", f"+{MARGINS[1]:g} px", "spill (bare)"]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---:"] * len(head)) + "|"]
    for tau, r in rows:
        cells = [_n(tau, 2), *(_n(r.get(k)) for k in ("p50", "r50", "f1_50", "f1_70"))]
        cells += [_pct(r.get("cov_frac")), _pct(r.get("cov_frac_m1")), _pct(r.get("cov_frac_m2")), _pct(r.get("spill"))]
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def variant_table(items: Sequence[tuple[str, dict[str, dict[str, Any]]]]) -> str:
    """``items``: (set, {detector: variant_hit_stats}); one row per set and neg_kind of the variants."""
    dets: list[str] = []
    for _, d in items:
        for k in d:
            if k not in dets:
                dets.append(k)
    head = ["set", "variant kind", *dets]
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---", "---"] + ["---:"] * len(dets)) + "|"]

    def one(st: dict[str, Any] | None) -> str:
        return "-" if not st or not st.get("n") else f"{_pct(st['rate'])} ({st['hit']}/{st['n']})"

    for sname, d in items:
        out.append("| " + " | ".join([sname, "**all**", *(one(d.get(k)) for k in dets)]) + " |")
        kinds = sorted({k for st in d.values() for k in st.get("by_kind", {})})
        for kind in kinds:
            out.append("| " + " | ".join(["", kind, *(one((d.get(k) or {}).get("by_kind", {}).get(kind)) for k in dets)]) + " |")
    return "\n".join(out)


def by_query_table(rows: Sequence[QueryRow], cov_deploy: dict[str, float | None], total: dict[str, Any], max_rows: int = BY_QUERY_MAX_ROWS) -> str:
    """Per-query box table (``qts.eval.by_query``): signed edge offsets in text heights, positive = outwards for
    right / bottom, inwards for left / top."""
    head = [
        "query", "n", "missed", "mean coverage", "covered>=90% (of all n)", f"covered>=90% +{DEPLOY_MARGIN:g} px",
        "text inside box (prec)", "height px", "left", "right", "top", "bottom",
    ]  # fmt: skip
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    for r in rows[:max_rows]:
        q = r.query if len(r.query) <= 30 else r.query[:29] + "…"
        if r.cov is None:
            out.append(f"| {q} | {r.n} | {r.miss} (all) | - | - | - | - | - | - | - | - | - |")
            continue
        out.append(
            "| " + " | ".join(
                [q, str(r.n), str(r.miss), _n(r.cov, 2), _pct(r.cov_ge), _pct(cov_deploy.get(r.query)), _n(r.prec, 2), _n(r.h, 0),
                 *(f"{v:+.2f}" for v in (r.left, r.right, r.top, r.bottom))]
            ) + " |"
        )  # fmt: skip
    if len(rows) > max_rows:
        out.append(f"| ({len(rows) - max_rows} more queries, in summary.json) |" + " |" * (len(head) - 1))
    out.append(
        f"| **total** | {total['n']} | {round(total['n'] * (1 - total['hit']))} | | {_pct(total['cov_ge'])} | {_pct(total.get('cov_ge_deploy'))} |" + " |" * (len(head) - 6)
    )
    return "\n".join(out)


@dataclass
class SetResult:
    spec: SetSpec
    row: dict[str, Any] | None = None  # model metrics at the fixed op, on the hard queries of the set (all queries when none)
    full_row: dict[str, Any] | None = None  # same on every query of the set (differs from ``row`` only with hard_queries)
    extra: dict[str, Any] = field(default_factory=dict)
    variants: dict[str, dict[str, Any]] = field(default_factory=dict)  # detector -> fuzzy-variant hit rate
    thr_rows: list[tuple[float, dict[str, Any]]] = field(default_factory=list)  # hard queries at THR_SWEEP thresholds
    by_query: dict[str, Any] | None = None  # per-query box rows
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


def _label(r: SetResult) -> str:
    """Row label of a set: the hard-query rows say so."""
    if r.spec.hard_queries and r.spec.in_hard_table:
        return f"{r.spec.name} (hand-labelled target name)" if r.spec.auto_gt else f"{r.spec.name} (hard-line queries)"
    return r.spec.name


def build_report(
    name: str, args: dict[str, Any], model_cfg: dict[str, Any], results: Sequence[SetResult], thr: float, fuzzy_min_len: int = FUZZY_MIN_LEN
) -> str:
    ok = [r for r in results if r.row]
    hard = [r for r in ok if r.spec.in_hard_table]
    L: list[str] = []
    L.append(f"# Final evaluation: {name}")
    L.append("")
    L.append(
        f"- checkpoint `{args['ckpt']}` (step {model_cfg.get('step')}, {model_cfg.get('weights')} weights), generated {datetime.now():%Y-%m-%d %H:%M}"
    )
    L.append(
        f"- device `{args['device']}`, amp {'on' if model_cfg.get('amp') else 'off'}, CPU threads {args['threads']}, input scales {model_cfg.get('scales')}, "
        f"decode `bin_thr={model_cfg.get('decode', {}).get('bin_thr')} min_score={model_cfg.get('decode', {}).get('min_score')}` "
        f"(from {model_cfg.get('config_source')})"
        + (f", **limit {args['limit']} frames per set (smoke run, not a final number)**" if args.get("limit") else "")
    )
    L.append(
        f"- operating point of every table: **fixed score threshold tau = {thr}** (`qts.eval score --thr`); the mask and best-F1 "
        "thresholds are listed in table 2. Metrics are those of `qts.eval.metrics` (instance level, all queries pooled, "
        "IoU 0.5 matching for corner error / jitter; corner error and jitter in units of the target text height)."
    )
    if fuzzy_min_len > 0:
        L.append(
            f"- **fuzzy-matching convention (user decision, docs/DESIGN.md section 1): `--fuzzy-min-len {fuzzy_min_len}`** for the model and every "
            f"baseline. A query that differs from an on-screen string by one edit (substitute / confusable / swap / insert / delete) and has "
            f">= {fuzzy_min_len} inked characters is wanted to hit: it is **left out of the false positives** and its hit rate is reported "
            "in section 3 (\"variant hit rate\"). Shorter variants, shuffles, other-image and random strings, and `multi_edit` strings stay negatives."
        )
    else:
        L.append("- **strict convention (`--fuzzy-min-len 0`)**: every one-edit variant of an on-screen string counts as a negative query; there is no variant hit-rate table.")
    L.append(
        f"- **coverage convention**: \"covered >= 90%\" is shown with the bare boxes, with the boxes grown outwards by {MARGINS[0]:g} px and by "
        f"{MARGINS[1]:g} px (the masking step `qts.track` grows by `margin_px`, {DEPLOY_MARGIN:g} px at 720p, so **the verdict uses the +{DEPLOY_MARGIN:g} px column**); "
        "corner error, F1, jitter, IDF1 and the mask threshold's matching stay on the bare boxes."
    )
    hq = [(r.spec.name, r.spec.hard_queries) for r in results if r.spec.hard_queries]
    if hq:
        L.append("- **hard-line queries** (hand-labelled ground truth; per-set setting `SetSpec.hard_queries`, empty = all queries of the set):")
        for sname, qs in hq:
            L.append(f"    - `{sname}`: " + ", ".join(f"`{q}`" for q in qs))
    L.append("")
    L.append("## 1. Hard line: boxes must hug the text")
    L.append("")
    L.append(
        "A cell reads `value ok|FAIL` against the line. corner error = mean distance of matched corners (IoU >= 0.5) / text height; "
        "F1 gap = F1@IoU0.5 - F1@IoU0.7; jitter = frame-to-frame corner displacement minus GT motion, tracked GT in consecutive "
        "frames only (n/a without clip sequences); covered = share of GT boxes whose area is >= 90% covered by the kept "
        f"predictions (union), bare / grown by {MARGINS[0]:g} px / grown by {MARGINS[1]:g} px, only the +{DEPLOY_MARGIN:g} px column is judged; "
        "spill = predicted area outside every GT box (bare boxes). A missing value on a required metric counts as FAIL. "
        "The case video is scored on its hand-labelled target name only (the other positives of that set are OCR generated, see section 3)."
    )
    L.append("")
    L.append(hard_table([(_label(r), r.row) for r in hard]) if hard else "(no set evaluated)")
    L.append("")
    L.append("## 2. Detection quality and operating points")
    L.append("")
    L.append(prf_table([(_label(r), r.row, r.extra) for r in hard]) if hard else "-")
    L.append("")
    L.append(
        "`mask tau` = highest threshold at which >= 99% of the GT boxes are covered >= 90% (bare boxes; n/r: not reachable, best share shown); "
        "`mask covered` / `mask spill` are measured at that threshold."
    )
    L.append("")
    for r in ok:
        if r.thr_rows:
            L.append(f"### {r.spec.name}: hard queries at other thresholds (choose the masking threshold here)")
            L.append("")
            L.append(thr_table(r.thr_rows))
            L.append("")
            L.append("P / R / F1 at IoU 0.5 (F1 also at 0.7); the three coverage columns are the shares of target boxes covered >= 90% by the kept detections, bare and grown.")
            L.append("")
    L.append("## 3. Secondary")
    L.append("")
    var_items = [(r.spec.name, r.variants) for r in ok if any(st.get("n") for st in r.variants.values())]
    L.append("### Variant hit rate (wanted behaviour: higher = closer to the user's intent; not a false-positive rate)")
    L.append("")
    if fuzzy_min_len <= 0:
        L.append("(strict convention: variants are negatives, see the neg_kind table)")
    elif var_items:
        L.append(
            f"One-edit variants (>= {fuzzy_min_len} inked characters) of strings that are on screen in the same frame, left out of the false positives by "
            f"`--fuzzy-min-len {fuzzy_min_len}`; **hit = the detector outputs a detection with score >= tau = {thr} for the variant** "
            "(any box on the frame, location not checked). A high number means the detector also marks near-identical strings, which is intended."
        )
        L.append("")
        L.append(variant_table(var_items))
    else:
        L.append("(no variant queries in the evaluated sets)")
    L.append("")
    L.append("### Negative-query false-positive rate by `neg_kind` (query level, fixed tau, true negatives only)")
    L.append("")
    if fuzzy_min_len > 0:
        L.append(
            f"Variant kinds (`substitute`, `confusable`, `swap`, `insert`, `delete`) appear here only for variants shorter than {fuzzy_min_len} inked "
            "characters (a short word with one wrong character is another word); the longer ones are in the table above."
        )
        L.append("")
    L.append(negkind_table([(r.spec.name, r.full_row or r.row) for r in ok]))
    L.append("")
    L.append("### IDF1, speed")
    L.append("")
    L.append(secondary_table([(_label(r), r.row, model_device_label(r.meta)) for r in ok]) if ok else "-")
    L.append("")
    L.append(
        "ms / frame = whole frame including all its queries (backbone + alignment/decoding of every query of the set, query "
        "encoding of strings not seen before); not the 1-query deployment figure. Per-set backbone / per-query split: "
        "`summary.json` -> `sets.<set>.meta.summary`."
    )
    L.append("")
    L.append(f"Timing basis: {TIMING_BASIS}. The warm-up frame's query strings are encoded before timing starts.")
    L.append("")
    full = [r for r in ok if r.spec.hard_queries]
    if full:
        L.append("### Full-set rows (every query of the set; no verdict)")
        L.append("")
        L.append(
            "Same columns as section 1 but over **all** queries of the set. "
            + "Sets marked *OCR-generated GT*: besides the hand-labelled target, their positive queries come from the OCR baseline pipeline "
            "(`meta.extra_queries = ocr_auto`, not human reviewed); the boxes include the icon next to the name, so corner error, F1 "
            "and coverage of these rows are unreliable and favour the OCR pipeline that made them. They are listed for completeness, never judged."
        )
        L.append("")
        rows = []
        for r in full:
            rows.append((f"{r.spec.name} ({'OCR-generated GT, unreliable' if r.spec.auto_gt else 'all positives hand-labelled'})", r.full_row or r.row))
            for bname, b in r.baselines.items():
                if b.get("full_row"):
                    rows.append((f"{r.spec.name} / {bname}", b["full_row"]))
        L.append(hard_table(rows, verdicts=False))
        L.append("")
    for r in ok:
        if r.by_query:
            bq = r.by_query
            L.append(f"### Per-query box quality: {r.spec.name} ({bq['what']}, tau {thr}, best single detection per GT span)")
            L.append("")
            L.append(
                "n = GT spans; missed = spans without any overlapping detection; text inside box = share of the detection area inside the GT box; "
                "left / right / top / bottom = signed offsets of the box edges from the GT edges in text heights (reading direction; "
                "positive left / top = box starts later / lower than the text, positive right / bottom = box extends beyond the text end / downwards). "
                "Computed with `qts.eval.by_query` (the engine of `tools/diag/by_query.py`)."
            )
            L.append("")
            L.append(by_query_table([QueryRow(**d) for d in bq["rows"]], bq["cov_deploy"], bq["total"]))
            L.append("")
    L.append("## 4. Against the OCR-pipeline baselines (same scorer, same tau, same query set)")
    L.append("")
    any_base = False
    for r in results:
        if not r.row:
            continue
        L.append(f"### {_label(r)}")
        L.append("")
        if not r.baselines:
            note = "; ".join(f"{k}: {v}" for k, v in r.baseline_notes.items()) or "no OCR baseline run for this set"
            L.append(f"Baseline not run ({note}).")
            L.append("")
            continue
        any_base = True
        if r.spec.hard_queries and r.spec.in_hard_table:
            L.append("Scored on the hard-line queries only (the OCR-generated ground truth of the other queries comes from the OCR pipeline itself).")
            L.append("")
        elif r.spec.auto_gt:
            L.append("Over every query of the set, whose positives besides the target are OCR generated: the OCR baseline is advantaged here, for reference only.")
            L.append("")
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
    L.append("- `summary.json`: every number above plus verdicts; `scores/<set>/<detector>.json|txt`: full scorer reports (`<detector>__hard` = hard queries only, `__hard_thr<tau>` = threshold table); `preds/<set>.jsonl`: model predictions (+ `.meta.json`); `final_eval.log`.")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ driver
def score_pred(
    spec: SetSpec,
    pred: Path,
    name: str,
    out_dir: Path,
    thr: float,
    limit: int | None,
    only_predicted: bool = False,
    only_queries: Sequence[str] = (),
    fuzzy_min_len: int = FUZZY_MIN_LEN,
) -> dict[str, Any]:
    cfg = ScoreConfig(
        tau=thr,
        name=name,
        group_by=spec.group_by,
        limit=limit,
        only_predicted_queries=only_predicted,
        only_queries=tuple(only_queries),
        fuzzy_min_len=fuzzy_min_len,
        extra_margins=MARGINS,
    )
    t0 = time.time()
    rep = score(_abs(spec.root), pred, cfg)
    d = out_dir / "scores" / spec.name
    d.mkdir(parents=True, exist_ok=True)
    stem = name.replace("/", "_")
    (d / f"{stem}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    (d / f"{stem}.txt").write_text(rpt.format_report(rep) + "\n", encoding="utf-8")
    log.info("[%s] scored %s in %.1fs (fuzzy_min_len %d, %d query filter)", spec.name, name, time.time() - t0, fuzzy_min_len, len(only_queries))
    return rep


def _restrict(spec: SetSpec) -> tuple[str, ...]:
    """Queries the hard-line numbers of ``spec`` are taken on (empty = all)."""
    return spec.hard_queries if spec.in_hard_table else ()


def by_query_block(spec: SetSpec, pred: Path, thr: float, limit: int | None) -> dict[str, Any]:
    """Per-query box rows of the model on ``spec`` (hard queries, else all) at the fixed threshold, plus the coverage with the deployment margin."""
    items = list(read_index(_abs(spec.root)))
    items = items[:limit] if limit else items
    dets = load_dets(pred)
    qs = list(spec.hard_queries) or None
    rows, tot = summarize(span_stats(items, dets, thr, 0.0, 0.0, qs))
    rows_m, tot_m = summarize(span_stats(items, dets, thr, DEPLOY_MARGIN, 0.0, qs))
    tot["cov_ge_deploy"] = tot_m["cov_ge"]
    return {
        "what": "hand-labelled target name" if qs else "all queries",
        "thr": thr,
        "rows": [asdict(r) for r in rows],
        "cov_deploy": {r.query: r.cov_ge for r in rows_m},
        "total": tot,
    }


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
    fz = a.fuzzy_min_len
    hq = _restrict(spec)
    try:
        pred, meta = predict_with_cache(runner, spec, out_dir, ckpt_id, limit, a.force)
        meta = {**meta, "threads": a.threads}
        res.meta = meta
        rep = score_pred(spec, pred, model_label, out_dir, a.thr, limit, fuzzy_min_len=fz)
        res.full_row, res.extra = extract(rep), extra_ops(rep)
        if hq:  # hard-line numbers on the hand-labelled queries only
            hrep = score_pred(spec, pred, f"{model_label}__hard", out_dir, a.thr, limit, only_queries=hq, fuzzy_min_len=fz)
            res.row, res.extra = extract(hrep), extra_ops(hrep)
            res.score_json = str((out_dir / "scores" / spec.name / f"{model_label}__hard.json").relative_to(out_dir))
        else:
            res.row = res.full_row
            res.score_json = str((out_dir / "scores" / spec.name / f"{model_label}.json").relative_to(out_dir))
        res.verdict = verdict(res.row)
        res.variants[model_label] = variant_hit_stats(_abs(spec.root), pred, a.thr, fz, limit)
    except Exception as exc:
        log.error("[%s] model evaluation failed: %s\n%s", spec.name, exc, traceback.format_exc())
        res.error = f"{type(exc).__name__}: {exc}"
        return res
    if spec.thr_sweep and hq:
        try:
            for t in THR_SWEEP:
                trep = score_pred(spec, pred, f"{model_label}__hard_thr{t:g}", out_dir, t, limit, only_queries=hq, fuzzy_min_len=fz)
                res.thr_rows.append((t, extract(trep)))
        except Exception as exc:
            log.error("[%s] threshold table failed: %s\n%s", spec.name, exc, traceback.format_exc())
    if spec.by_query:
        try:
            res.by_query = by_query_block(spec, pred, a.thr, limit)
        except Exception as exc:
            log.error("[%s] per-query table failed: %s\n%s", spec.name, exc, traceback.format_exc())
    if a.no_baselines:
        return res
    base_dir = _abs(a.baseline_dir)
    allow_ocr = (not a.no_baseline_gen) and spec.name in ocr_sets(a)
    for b in spec.baselines:
        try:
            bp, note = ensure_baseline(b, spec, base_dir, limit, a.threads, allow_ocr, a.force_baselines, a.ocr_gpu)
            if bp is None:
                res.baseline_notes[b.name] = note or "no prediction available (not run)"
                continue
            op = b.only_predicted_queries
            brep = score_pred(spec, bp, b.name, out_dir, a.thr, limit, only_predicted=op, fuzzy_min_len=fz)
            full_row = extract(brep)
            if hq:
                brep = score_pred(spec, bp, f"{b.name}__hard", out_dir, a.thr, limit, only_predicted=op, only_queries=hq, fuzzy_min_len=fz)
            entry: dict[str, Any] = {
                "row": extract(brep),
                "full_row": full_row if hq else None,
                "extra": extra_ops(brep),
                "device": b.device,
                "pred": str(bp),
                "only_predicted_queries": op,
            }
            if baseline_meta_path(bp).exists():
                entry["meta"] = json.loads(baseline_meta_path(bp).read_text())
            tj = bp.with_suffix(".timing.json")
            if tj.exists():
                t = json.loads(tj.read_text())
                if t.get("device"):
                    entry["device"] = f"cpu, {t['threads']} threads" if t.get("device") == "cpu" and t.get("threads") else t["device"]
            if op:
                queries = sorted({k[1] for k in prediction_pairs(bp)} & (set(hq) if hq else {k[1] for k in prediction_pairs(bp)}))
                entry["n_queries"] = len(queries)
                mrep = score_pred(spec, pred, f"{model_label}__only_{b.name}_queries", out_dir, a.thr, limit, only_queries=queries, fuzzy_min_len=fz)
                entry["restricted_model_row"] = extract(mrep)
                res.baseline_notes[b.name] = f"scored on the {len(queries)} query string(s) it knows; the model is re-scored on the same strings for a like-for-like row"
            else:  # a detector that knows a few strings only has no say about variants of the others
                res.variants[b.name] = variant_hit_stats(_abs(spec.root), bp, a.thr, fz, limit)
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
    ap.add_argument(
        "--fuzzy-min-len",
        type=int,
        default=FUZZY_MIN_LEN,
        help="one-edit variants of on-screen strings with at least this many inked characters are wanted hits, not false "
        f"positives (docs/DESIGN.md fuzzy matching); their hit rate is reported separately. Same value for the model and all "
        f"baselines; 0 = strict, every variant is a negative (default {FUZZY_MIN_LEN})",
    )
    ap.add_argument("--threads", type=int, default=4, help="CPU threads of this process and of the OCR worker (default 4)")
    ap.add_argument("--config", default=None, help="training config.yaml for decode / scales (default: <ckpt dir>/config.yaml, else the one stored in the checkpoint)")
    ap.add_argument("--min-score", type=float, default=None, help="override decode min_score")
    ap.add_argument("--bin-thr", type=float, default=None, help="override decode bin_thr")
    ap.add_argument("--scales", default=None, help="input scales, e.g. 1.0,0.5 (default: eval_scales stored in the checkpoint)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-ema", action="store_true", help="raw weights instead of the EMA")
    ap.add_argument("--no-baselines", action="store_true", help="model only")
    ap.add_argument("--no-baseline-gen", action="store_true", help="use existing baseline predictions only, never run OCR")
    ap.add_argument("--force-baselines", action="store_true", help="regenerate the generated baselines (re-runs the OCR where one is allowed; the old files are moved aside, not deleted)")
    ap.add_argument("--ocr-gpu", action="store_true", help="let the OCR worker use the GPU (default: the OCR always runs on the CPU with --threads)")
    ap.add_argument(
        "--baseline-sets",
        default="",
        help="sets whose OCR baseline may be generated by running OCR (comma-separated). Default: only those that "
        "need no OCR run or are cheap enough (see DEFAULT_OCR_SETS)",
    )
    ap.add_argument("--baseline-dir", default="runs/final/baselines", help="shared cache of generated baseline predictions")
    return ap.parse_args(argv)


DEFAULT_OCR_SETS = ("ksp_subs",)  # sets where running the OCR on the CPU is acceptable; others report "baseline not run"


def ocr_sets(a: argparse.Namespace) -> set[str]:
    """Sets whose baseline may be produced by really running the OCR."""
    return set(DEFAULT_OCR_SETS) | {s.strip() for s in a.baseline_sets.split(",") if s.strip()}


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
    bad = sorted({x.strip() for x in a.baseline_sets.split(",") if x.strip()} - set(SET_BY_NAME))
    if bad:
        raise SystemExit(f"unknown set(s) in --baseline-sets: {bad}; choose from {list(SET_BY_NAME)}")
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
    args_d = {"ckpt": a.ckpt, "device": a.device, "threads": a.threads, "limit": a.limit or None, "ocr_device": "gpu" if a.ocr_gpu else "cpu", "fuzzy_min_len": a.fuzzy_min_len}
    md = build_report(a.name, args_d, runner.config(), results, a.thr, a.fuzzy_min_len)
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    summary = {
        "name": a.name,
        "created": datetime.now().isoformat(timespec="seconds"),
        "args": args_d,
        "tau": a.thr,
        "fuzzy_min_len": a.fuzzy_min_len,
        "deploy_margin_px": DEPLOY_MARGIN,
        "margins_px": list(MARGINS),
        "model": runner.config(),
        "timing_basis": TIMING_BASIS,
        "hard_line": [{"key": k, "label": lab, "cmp": c, "thr": t} for k, lab, c, t in HARD_LINE],
        "sets": {
            r.spec.name: {
                "root": r.spec.root,
                "hard_queries": list(r.spec.hard_queries),
                "in_hard_table": r.spec.in_hard_table,
                "auto_gt": r.spec.auto_gt,
                "error": r.error,
                "metrics": r.row,
                "metrics_full_set": r.full_row,
                "variant_hits": r.variants,
                "threshold_table": [{"tau": t, **row} for t, row in r.thr_rows],
                "by_query": r.by_query,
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
