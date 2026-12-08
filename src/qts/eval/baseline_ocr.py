"""OCR-pipeline baseline: full-frame OCR + per-query fuzzy substring match, boxes cropped to the matched characters.

Pipeline (independent of every detector of the old pipeline and of the model under test)
    1. ``qts.eval.ocr_worker`` (run in ``.venv-ocr`` by subprocess) reads every image once with RapidOCR +
       PP-OCRv6 medium (onnxruntime-gpu) and writes lines with per-character boxes and the time per frame;
    2. here, every query is aligned against every OCR line (semi-global edit-distance alignment, whitespace
       ignored); the matched character range is turned into a quad that covers only those characters
       (interpolated along the line's own top / bottom edges, so rotated lines work too);
    3. a prediction line per (image, query) is written; score = (1 - weighted edit cost / query length) x mean
       character confidence. Substitutions the OCR is unsure about cost less than confident ones, deletions cost 1.

``ms`` convention: the first query line of each image carries OCR time + matching time of the whole frame, the
other lines of that image carry 0.0 (see ``PredLine``).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qts.eval.predictions import PredLine, write_predictions
from qts.io import EvalItem, read_index
from qts.types import Detection, QueryTarget

log = logging.getLogger(__name__)
REPO = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------------------- characters of a line
def _weight(ch: str) -> float:
    o = ord(ch)
    if o >= 0x2E80:
        return 1.0
    return 0.55 if ch.isalnum() else 0.4


def line_chars(line: dict[str, Any]) -> tuple[list[str], list[float], list[tuple[float, float]]]:
    """Non-space characters of an OCR line, their confidences and their extent (f0, f1) along the line (0..1)."""
    quad = np.asarray(line["quad"], dtype=np.float64).reshape(4, 2)
    tl, tr = quad[0], quad[1]
    u = tr - tl
    w2 = float(u @ u)
    chars = line.get("chars")
    text = "".join(ch for ch in line["text"] if not ch.isspace())
    if chars and "".join(c["c"] for c in chars if not c["c"].isspace()) == text and w2 > 1e-9:
        cs, ss, ext = [], [], []
        for c in chars:
            if c["c"].isspace():
                continue
            proj = (np.asarray(c["quad"], dtype=np.float64).reshape(4, 2) - tl) @ u / w2
            cs.append(c["c"])
            ss.append(float(c["s"]))
            ext.append((float(np.clip(proj.min(), 0, 1)), float(np.clip(proj.max(), 0, 1))))
        return cs, ss, ext
    # no usable per-character boxes: spread the line width over the characters by typographic weight
    cs = list(text)
    wts = np.array([_weight(c) for c in cs]) if cs else np.zeros(0)
    edges = np.r_[0.0, np.cumsum(wts)] / max(float(wts.sum()), 1e-9) if cs else np.zeros(1)
    return (
        cs,
        [float(line["score"])] * len(cs),
        [(float(edges[i]), float(edges[i + 1])) for i in range(len(cs))],
    )


# ---------------------------------------------------------------------------------------- alignment
def fit_align(q: str, t: str, conf: Sequence[float]) -> tuple[int, int, int, float] | None:
    """Best alignment of all of ``q`` to some substring ``t[s:e]``.

    Returns ``(s, e, edits, weighted_cost)`` where ``edits`` is the unit-cost edit distance (substitution,
    missing query char, extra text char) and ``weighted_cost`` weighs substitutions / extras by the OCR
    confidence of the text character involved (deletions weigh 1).
    """
    m, n = len(q), len(t)
    if m == 0 or n == 0:
        return None
    d = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        d[i][0] = i
    for i in range(1, m + 1):
        qi = q[i - 1]
        di, dp = d[i], d[i - 1]
        for j in range(1, n + 1):
            c = dp[j - 1] + (qi != t[j - 1])
            a = dp[j] + 1
            b = di[j - 1] + 1
            di[j] = c if c <= a and c <= b else (min(a, b))
    best_j = min(range(n + 1), key=lambda j: (d[m][j], abs(j - m)))
    edits = d[m][best_j]
    # trace back to the start of the window and collect the confidence-weighted cost
    i, j, cost = m, best_j, 0.0
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (q[i - 1] != t[j - 1]):
            if q[i - 1] != t[j - 1]:
                cost += min(1.0, max(0.3, conf[j - 1]))
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            cost += 1.0
            i -= 1
        else:
            cost += min(1.0, max(0.3, conf[j - 1])) if j > 0 else 1.0
            j -= 1
    if best_j <= j:
        return None
    return j, best_j, edits, cost


def match_line(
    q: str,
    chars: Sequence[str],
    conf: Sequence[float],
    min_ratio: float = 0.5,
    exact: bool = False,
    max_occ: int = 3,
) -> list[tuple[int, int, float, float]]:
    """All (non-overlapping) matches of ``q`` in the line: ``(start, end, ratio, mean_conf)`` on ``chars``."""
    m = len(q)
    if m == 0:
        return []
    max_edits = 0 if (exact or m <= 2) else min(int(m * (1 - min_ratio) + 1e-9), m - 2)
    out: list[tuple[int, int, float, float]] = []

    def rec(lo: int, hi: int, depth: int) -> None:
        if hi - lo < max(1, m - max_edits) or depth >= max_occ:
            return
        seg = "".join(chars[lo:hi])
        # cheap necessary condition: enough query characters occur in the segment
        pool: dict[str, int] = {}
        for ch in seg:
            pool[ch] = pool.get(ch, 0) + 1
        common = 0
        for ch in q:
            if pool.get(ch, 0) > 0:
                pool[ch] -= 1
                common += 1
        if m - common > max_edits:
            return
        if exact:
            k = seg.find(q)
            if k < 0:
                return
            s, e, cost = lo + k, lo + k + m, 0.0
        else:
            r = fit_align(q, seg, conf[lo:hi])
            if r is None or r[2] > max_edits:
                return
            s, e, cost = lo + r[0], lo + r[1], r[3]
        ratio = max(0.0, 1.0 - cost / m)
        mc = float(np.mean(conf[s:e])) if e > s else 0.0
        out.append((s, e, ratio, mc))
        rec(lo, s, depth + 1)
        rec(e, hi, depth + 1)

    rec(0, len(chars), 0)
    return out


def match_quad(line: dict[str, Any], ext: Sequence[tuple[float, float]], s: int, e: int) -> np.ndarray:
    quad = np.asarray(line["quad"], dtype=np.float64).reshape(4, 2)
    tl, tr, br, bl = quad
    f0 = min(x[0] for x in ext[s:e])
    f1 = max(x[1] for x in ext[s:e])
    return np.array(
        [tl + (tr - tl) * f0, tl + (tr - tl) * f1, bl + (br - bl) * f1, bl + (br - bl) * f0], dtype=np.float32
    )


def _geom(line: dict[str, Any]) -> tuple[float, np.ndarray, np.ndarray, float]:
    """(height, centre, unit reading direction, width) of an OCR line quad."""
    q = np.asarray(line["quad"], dtype=np.float64).reshape(4, 2)
    w = float(np.linalg.norm(q[1] - q[0]))
    h = 0.5 * float(np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return h, q.mean(axis=0), (q[1] - q[0]) / max(w, 1e-9), w


def wrap_chains(lines: Sequence[dict[str, Any]], max_len: int = 3) -> list[list[int]]:
    """Chains of 2..``max_len`` lines that plausibly are one wrapped paragraph (next line right below, same size)."""
    g = [_geom(ln) for ln in lines]
    nxt: dict[int, int] = {}
    for i, (hi, ci, ui, wi) in enumerate(g):
        best, best_gap = -1, 1e18
        ni = np.array([-ui[1], ui[0]])
        for j, (hj, cj, uj, wj) in enumerate(g):
            if i == j or not (0.7 <= hj / max(hi, 1e-9) <= 1.4) or float(ui @ uj) < 0.985:
                continue
            d = cj - ci
            gap = float(d @ ni)  # centre-to-centre distance along the normal
            if not (0.6 * hi <= gap <= 2.2 * hi):
                continue
            along = float(d @ ui)  # offset along the reading direction
            overlaps = abs(along) < 0.5 * (wi + wj)  # the two lines overlap along the reading direction
            share = (min(0.5 * wi, along + 0.5 * wj) - max(-0.5 * wi, along - 0.5 * wj)) / max(
                min(wi, wj), 1e-9
            )
            if share < 0.15 and abs(along) > 2.5 * hi:
                continue
            if overlaps and gap < best_gap:
                best, best_gap = j, gap
        if best >= 0:
            nxt[i] = best
    chains: list[list[int]] = []
    for i in nxt:
        c = [i]
        while c[-1] in nxt and len(c) < max_len and nxt[c[-1]] not in c:
            c.append(nxt[c[-1]])
        for k in range(2, len(c) + 1):
            chains.append(c[:k])
    return chains


def detect(
    lines: Sequence[dict[str, Any]],
    query: str,
    min_ratio: float = 0.5,
    exact: bool = False,
    cross_line: bool = True,
) -> list[Detection]:
    """Detections of ``query``: one quad per matched character range; a match that continues over a line break gives
    one quad per line (same score), mirroring the ``Span`` semantics of wrapped paragraphs."""
    qn = "".join(ch for ch in query if not ch.isspace())
    parsed = [line_chars(ln) for ln in lines]
    dets: list[Detection] = []
    for line, (chars, conf, ext) in zip(lines, parsed):
        for s, e, ratio, mc in match_line(qn, chars, conf, min_ratio, exact):
            dets.append(Detection(quad=match_quad(line, ext, s, e), score=float(ratio * min(1.0, mc))))
    if cross_line and len(qn) > 3:
        from qts.eval.geometry import areas, intersection_areas, quad_poly

        multi: list[Detection] = []
        for chain in wrap_chains(lines):
            allc = [c for i in chain for c in parsed[i][0]]
            allf = [f for i in chain for f in parsed[i][1]]
            bounds = np.cumsum([0] + [len(parsed[i][0]) for i in chain])
            for s, e, ratio, mc in match_line(qn, allc, allf, min_ratio, exact):
                segs = [
                    (k, max(s, int(bounds[k])) - int(bounds[k]), min(e, int(bounds[k + 1])) - int(bounds[k]))
                    for k in range(len(chain))
                    if max(s, int(bounds[k])) < min(e, int(bounds[k + 1]))
                ]
                if len(segs) < 2:
                    continue  # inside one line: already found above
                sc = float(ratio * min(1.0, mc))
                for k, a, b in segs:
                    multi.append(
                        Detection(quad=match_quad(lines[chain[k]], parsed[chain[k]][2], a, b), score=sc)
                    )
        if multi:
            mp = [quad_poly(d.quad) for d in multi]
            dp = [quad_poly(d.quad) for d in dets]
            keep = []
            if dp:
                inter = intersection_areas(dp, mp)
                da, ma = areas(dp), areas(mp)
                for i, d in enumerate(dets):
                    sub = [
                        j
                        for j in range(len(mp))
                        if inter[i, j] / max(min(da[i], ma[j]), 1e-9) > 0.5 and multi[j].score >= d.score
                    ]
                    if not sub:
                        keep.append(d)
                dets = keep
            seen: set[tuple] = set()
            for d in multi:  # chains share suffixes: drop identical segments
                key = tuple(np.round(np.asarray(d.quad).ravel(), 1))
                if key not in seen:
                    seen.add(key)
                    dets.append(d)
    dets.sort(key=lambda d: -d.score)
    return dets


def build_predictions(
    items: Sequence[EvalItem],
    raw: dict[str, dict[str, Any]],
    min_ratio: float = 0.5,
    exact: bool = False,
    cross_line: bool = True,
) -> list[PredLine]:
    out: list[PredLine] = []
    for it in items:
        rec = raw.get(it.image)
        t0 = time.perf_counter()
        per_query = []
        for q in it.queries:
            per_query.append(detect(rec["lines"], q.text, min_ratio, exact, cross_line) if rec else [])
        match_ms = (time.perf_counter() - t0) * 1000
        frame_ms = (float(rec["ms"]) if rec else 0.0) + match_ms
        for k, (q, dets) in enumerate(zip(it.queries, per_query)):
            out.append(PredLine(image=it.image, query=q.text, dets=dets, ms=frame_ms if k == 0 else 0.0))
    return out


def read_raw(path: Path) -> dict[str, dict[str, Any]]:
    raw: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                raw[d["image"]] = d
    return raw


# ---------------------------------------------------------------------------------------- driver
def ocr_python() -> str:
    return os.environ.get("QTS_OCR_PYTHON", str(REPO / ".venv-ocr" / "bin" / "python"))


def run_worker(args: list[str], python: str | None = None) -> None:
    py = python or ocr_python()
    env = dict(os.environ)
    if "--threads" in args:  # also cap the BLAS / OpenMP pools of the worker process
        n = args[args.index("--threads") + 1]
        env.update(OMP_NUM_THREADS=n, MKL_NUM_THREADS=n, OPENBLAS_NUM_THREADS=n)
    env["PYTHONPATH"] = str(REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [py, "-m", "qts.eval.ocr_worker", *args]
    log.info("running OCR worker: %s", " ".join(cmd))
    subprocess.run(cmd, check=True, env=env)


def draw(image_path: Path, rec: dict[str, Any], dets: dict[str, list[Detection]], out: Path) -> None:
    import cv2

    img = cv2.imread(str(image_path))
    if img is None:
        return
    for ln in rec["lines"]:
        cv2.polylines(img, [np.asarray(ln["quad"], dtype=np.int32)], True, (160, 160, 160), 1)
    for k, (q, ds) in enumerate(dets.items()):
        for d in ds:
            p = np.asarray(d.quad, dtype=np.int32)
            cv2.polylines(img, [p], True, (0, 255, 0), 2)
            cv2.putText(
                img,
                f"{d.score:.2f}",
                (int(p[0, 0]), max(12, int(p[0, 1]) - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                1,
            )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), img)


def run(a: argparse.Namespace) -> int:
    out = Path(a.out)
    if a.eval:
        root = Path(a.eval)
        items = list(read_index(root))
        if a.limit:
            items = items[: a.limit]
        worker_args = ["--eval", str(root)]
        if a.limit:
            worker_args += ["--limit", str(a.limit)]
        resolve = lambda name: root / name
    else:
        items = [
            EvalItem(image=str(Path(p)), queries=[QueryTarget(text=t, spans=[]) for t in a.query])
            for p in a.images
        ]
        worker_args = ["--images", *[str(Path(p)) for p in a.images]]
        resolve = lambda name: Path(name)
    raw_path = Path(a.raw) if a.raw else out.with_suffix(f".ocr_raw_{a.config}.jsonl")
    if a.rerun or not raw_path.exists():
        run_worker(
            [
                *worker_args,
                "--config",
                a.config,
                "--out",
                str(raw_path),
                "--version",
                a.ocr_version,
                "--model",
                a.ocr_model,
                "--det-thresh",
                str(a.det_thresh),
                "--box-thresh",
                str(a.box_thresh),
                *(["--cls"] if a.cls else []),
                *(["--cpu"] if a.cpu else []),
                *(["--threads", str(a.threads)] if a.threads else []),
            ],
            a.ocr_python,
        )
    raw = read_raw(raw_path)
    lines = build_predictions(items, raw, a.min_ratio, a.match == "exact", not a.no_cross_line)
    write_predictions(out, lines)
    ms = [ln.ms for ln in lines if ln.ms]
    timing = {
        "config": a.config,
        "ocr_model": f"PP-OCR{a.ocr_version}-{a.ocr_model}",
        "n_frames": len(ms),
        "device": "cpu" if a.cpu else "OCR worker default (GPU if usable)",
        "threads": a.threads or None,
        "ms_per_frame_mean": float(np.mean(ms)) if ms else None,
        "ms_per_frame_p95": float(np.percentile(ms, 95)) if ms else None,
    }
    out.with_suffix(".timing.json").write_text(json.dumps(timing, indent=1))
    n_det = sum(1 for ln in lines if ln.dets)
    print(
        f"{len(lines)} prediction lines ({n_det} with detections) -> {out}; "
        f"{timing['ms_per_frame_mean']:.1f} ms/frame (OCR + matching)"
        if ms
        else f"{len(lines)} lines -> {out}"
    )
    if a.viz:
        by_image: dict[str, dict[str, list[Detection]]] = {}
        for ln in lines:
            by_image.setdefault(ln.image, {})[ln.query] = [d for d in ln.dets if d.score >= a.viz_min_score]
        for it in items:
            if it.image in raw:
                draw(
                    resolve(it.image),
                    raw[it.image],
                    by_image.get(it.image, {}),
                    Path(a.viz) / (Path(it.image).stem + f"_{a.config}.png"),
                )
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    p = sub.add_parser(
        "ocr-baseline", help="OCR pipeline baseline (RapidOCR PP-OCRv6 + fuzzy substring match)"
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--eval", help="eval-set root: every (image, query) of its index gets a prediction line")
    g.add_argument("--images", nargs="+", help="ad hoc images (combine with --query)")
    p.add_argument("--query", nargs="*", default=[], help="query strings for --images")
    p.add_argument("--out", required=True, help="prediction JSONL")
    p.add_argument(
        "--config",
        choices=["orig", "x2", "tiles"],
        default="orig",
        help="orig = native resolution, x2 = frame upscaled 2x, tiles = overlapping tiles upscaled 2x",
    )
    p.add_argument("--match", choices=["fuzzy", "exact"], default="fuzzy")
    p.add_argument(
        "--min-ratio", type=float, default=0.5, help="minimum 1 - edits/len(query) of a fuzzy match"
    )
    p.add_argument(
        "--no-cross-line", action="store_true", help="do not join wrapped lines (one quad per line otherwise)"
    )
    p.add_argument(
        "--raw", help="OCR cache JSONL (default <out>.ocr_raw_<config>.jsonl); reused when it exists"
    )
    p.add_argument("--rerun", action="store_true", help="redo the OCR even when the cache exists")
    p.add_argument("--limit", type=int, default=0, help="only the first N items (smoke tests)")
    p.add_argument("--ocr-python", help="interpreter of the OCR environment (default .venv-ocr/bin/python)")
    p.add_argument("--ocr-version", choices=["v4", "v5", "v6"], default="v6")
    p.add_argument("--ocr-model", choices=["tiny", "small", "medium", "mobile", "server"], default="medium")
    p.add_argument("--det-thresh", type=float, default=0.3)
    p.add_argument("--box-thresh", type=float, default=0.5)
    p.add_argument(
        "--cls", action="store_true", help="enable the 0/180 degree line classifier (off: upright text)"
    )
    p.add_argument("--cpu", action="store_true", help="run the OCR worker on the CPU provider only (no GPU)")
    p.add_argument("--threads", type=int, default=0, help="CPU threads of the OCR worker (0 = all cores)")
    p.add_argument("--viz", help="write overlay images (OCR lines grey, matches green) to this directory")
    p.add_argument("--viz-min-score", type=float, default=0.0)
    p.set_defaults(fn=run)
