"""End-to-end evaluation of detect -> track -> margin: the polygons ``qts.apply mask`` would fill, scored on an eval set.

The pipeline half is exactly ``qts.apply``'s (``build_traces`` with the same tracker / post-processing configs); only the
rendering is left out. Per eval frame it reports, for the given target queries:

  cover90   share of GT instances whose area is covered >= 90 % by the final polygons (target >= 99 %)
  missed    GT instances with < 5 % coverage (target 0)
  spill     share of polygon area outside the GT of that frame (positive frames; the official scorer's ``spill.ratio_pos``)
  neg       negative frames (no span, no ignore span of the query) that still get a polygon
  per query (ksp): cover90, missed frames, id switches along the GT frames, jitter (official scorer)

    python tools/e2e_eval.py case --video assets/kaorou-p2/p2_src.mp4 --dets runs/final/e2e/case/dets_min010.jsonl \\
        --eval-root data/eval/case_p2_tneg --query '大汉奸陈睿开拍 现招募大汉三名' \\
        [--variant 'name:min_score=0.3,tracker.high_score=0.5,post.margin_px=1' ...] [--worst 8]
    python tools/e2e_eval.py ksp --video data/eval_src/yt_J6ZHrNRN6UQ/src.mp4 --dets-dir runs/final/e2e/ksp --eval-root data/eval/ksp_subs

``--variant NAME:k=v,k=v`` (repeatable) overrides ``tracker.*`` / ``post.*`` fields (dataclass defaults otherwise) and
``min_score`` (detections below it are dropped before tracking, so one low-threshold ``qts.video`` run serves every
threshold). Results go to stdout as a table and, with ``--json``, to a file.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from qts.apply import build_traces, write_eval_pred
from qts.eval.metrics import ScoreConfig, score
from qts.io import read_index
from qts.track import PostConfig, TrackerConfig, _set_dotted
from qts.video import list_frame_times

log = logging.getLogger("e2e_eval")
SS = 4  # supersampling of the coverage rasters
NEAR = 3  # a negative frame this close (frames) to a labelled positive is the deliberate head / tail extension, not a false mask


# ------------------------------------------------------------------------------------------------ helpers
def filter_dets(src: Path, min_score: float, cache: Path) -> Path:
    """``src`` with every detection below ``min_score`` removed (cached next to ``cache``)."""
    out = cache / f"{src.stem}.min{min_score:.3f}.jsonl"
    if out.exists() and out.stat().st_mtime >= src.stat().st_mtime:
        return out
    cache.mkdir(parents=True, exist_ok=True)
    with src.open(encoding="utf-8") as f, out.open("w", encoding="utf-8") as g:
        for ln in f:
            d = json.loads(ln)
            d["dets"] = [x for x in d["dets"] if x["score"] >= min_score]
            g.write(json.dumps(d, ensure_ascii=False) + "\n")
    return out


def parse_variant(spec: str) -> tuple[str, dict[str, str]]:
    name, _, rest = spec.partition(":")
    kv = dict(p.split("=", 1) for p in rest.split(",") if p)
    return name, kv


def configs(overrides: dict[str, str]) -> tuple[TrackerConfig, PostConfig, float | None]:
    tcfg, pcfg = TrackerConfig(), PostConfig()
    min_score = None
    for k, v in overrides.items():
        if k == "min_score":
            min_score = float(v)
        else:
            _set_dotted({"tracker": tcfg, "post": pcfg}, f"{k}={v}")
    return tcfg, pcfg, min_score


def raster(quads: list[np.ndarray], box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    m = np.zeros(((y1 - y0) * SS, (x1 - x0) * SS), np.uint8)
    for q in quads:
        pts = np.round((np.asarray(q, np.float64) - [x0, y0]) * SS).astype(np.int32)
        cv2.fillConvexPoly(m, pts, 1)
    return m


def coverage(gt: np.ndarray, preds: list[np.ndarray]) -> float:
    """Share of the GT quad's area covered by the union of ``preds``."""
    pad = 2
    allq = [gt, *preds]
    x0 = int(np.floor(min(q[:, 0].min() for q in allq))) - pad
    y0 = int(np.floor(min(q[:, 1].min() for q in allq))) - pad
    x1 = int(np.ceil(max(q[:, 0].max() for q in allq))) + pad
    y1 = int(np.ceil(max(q[:, 1].max() for q in allq))) + pad
    g = raster([gt], (x0, y0, x1, y1)).astype(bool)
    if not g.any():
        return 1.0
    p = raster(preds, (x0, y0, x1, y1)).astype(bool) if preds else np.zeros_like(g)
    return float((g & p).sum() / g.sum())


def load_pred(path: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    out: dict[tuple[str, str], list[dict[str, Any]]] = {}
    with path.open(encoding="utf-8") as f:
        for ln in f:
            d = json.loads(ln)
            out[(d["image"], d["query"])] = d["dets"]
    return out


# ------------------------------------------------------------------------------------------------ analysis
def analyse(eval_root: Path, pred: Path, queries: list[str], clip: str | None = None) -> dict[str, Any]:
    """Per-instance coverage, misses, negative frames and id switches of ``pred`` (final polygons) against the GT."""
    pr = load_pred(pred)
    items = [it for it in read_index(eval_root) if clip is None or it.clip == clip]
    per_q: dict[str, dict[str, Any]] = {q: {"inst": [], "neg": 0, "neg_total": 0, "neg_frames": [], "ids": []} for q in queries}
    near: dict[tuple[str, str], list[int]] = collections.defaultdict(list)  # (clip, query) -> frames with a span / ignore span
    for it in items:
        for qt in it.queries:
            if qt.spans or qt.ignore_spans:
                near[(it.clip, qt.text)].append(it.frame)
    for it in sorted(items, key=lambda i: (i.clip, i.frame)):
        for qt in it.queries:
            if qt.text not in per_q:
                continue
            s = per_q[qt.text]
            polys = [np.asarray(d["quad"], np.float64) for d in pr.get((it.image, qt.text), [])]
            if qt.spans:
                best_id = None
                for sp in qt.spans:
                    gq = np.asarray(sp.quad, np.float64)
                    cov = coverage(gq, polys)
                    s["inst"].append({"image": it.image, "frame": it.frame, "t": it.t, "cov": cov, "h": float(np.linalg.norm(gq[3] - gq[0])), "window": it.meta.get("window")})
                    if cov > 0.05:
                        ds = pr[(it.image, qt.text)]
                        # id of the polygon that covers most of this span
                        cs = [coverage(gq, [np.asarray(d["quad"], np.float64)]) for d in ds]
                        best_id = ds[int(np.argmax(cs))].get("track_id", -1)
                s["ids"].append((it.frame, best_id))
            elif not qt.ignore_spans:
                s["neg_total"] += 1
                if polys:
                    s["neg"] += 1
                    pf = near.get((it.clip, qt.text), [])
                    s["neg_frames"].append((it.frame, round(it.t, 2), len(polys), min((abs(it.frame - f) for f in pf), default=-1)))
    res: dict[str, Any] = {}
    for q, s in per_q.items():
        cov = np.array([i["cov"] for i in s["inst"]]) if s["inst"] else np.zeros(0)
        seq = [i for _f, i in s["ids"] if i is not None]
        sw = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        res[q] = {
            "n_gt": int(len(cov)),
            "cover90": float((cov >= 0.9).mean()) if len(cov) else None,
            "missed": int((cov < 0.05).sum()),
            "missed_frames": int(sum(1 for _f, i in s["ids"] if i is None)),
            "cov_mean": float(cov.mean()) if len(cov) else None,
            "neg_frames": int(s["neg"]),
            "neg_far": int(sum(1 for x in s["neg_frames"] if x[3] < 0 or x[3] > NEAR)),
            "neg_total": int(s["neg_total"]),
            "id_switches": int(sw),
            "n_ids": len(set(seq)),
            "worst": sorted(s["inst"], key=lambda i: i["cov"])[:20],
            "neg_list": s["neg_frames"],
        }
    return res


def official(eval_root: Path, pred: Path, queries: list[str], tracking: bool) -> dict[str, Any]:
    cfg = ScoreConfig(tau=1e-6, only_queries=tuple(queries), fuzzy_min_len=6, tracking=tracking, name="e2e")
    rep = score(eval_root, pred, cfg)
    op = rep["ops"]["fixed"]
    out = {
        "cover90_official": op["coverage"]["frac_ge"],
        "cov_mean_official": op["coverage"]["mean"],
        "spill_pos": op["spill"]["ratio_pos"],
        "spill_all": op["spill"]["ratio"],
        "corner_mean": op["corner_err"]["strict"]["mean"],
    }
    tr = op.get("tracking") or {}
    if tr:
        out["jitter_mean"] = (tr.get("jitter") or {}).get("mean")
        out["idf1"] = tr.get("idf1")
        out["idsw"] = tr.get("idsw")
    return out


# ------------------------------------------------------------------------------------------------ runners
def run_clip(video: Path, dets: Path, eval_root: Path, clip: str | None, start: float, end: float | None, scale: float,
             tcfg: TrackerConfig, pcfg: PostConfig, queries: list[str], out_pred: Path, times: np.ndarray) -> dict[str, int]:
    traces, clock = build_traces(dets, video, start, end, None, queries, tcfg, pcfg, clock_times=times)
    write_eval_pred(out_pred, eval_root, traces, clock, queries, scale=scale, clip=clip)
    return {"traces": len(traces), "polygons": int(sum(int((t.kind >= 0).sum()) for t in traces))}


def _case_variant(spec: str, a: argparse.Namespace, times: np.ndarray) -> dict[str, Any]:
    video, dets, root, work = Path(a.video), Path(a.dets), Path(a.eval_root), Path(a.work)
    name, ov = parse_variant(spec)
    tcfg, pcfg, ms = configs(ov)
    d = filter_dets(dets, ms, work) if ms is not None else dets
    pred = work / f"pred_{name}.jsonl"
    vol = run_clip(video, d, root, None, 0.0, None, 1.0, tcfg, pcfg, a.query, pred, times)
    row = {"name": name, "overrides": ov, **vol, **official(root, pred, a.query, tracking=False)}
    an = analyse(root, pred, a.query)[a.query[0]]
    cov = sorted(i["cov"] for i in an["worst"])
    row.update({k: an[k] for k in ("n_gt", "cover90", "missed", "cov_mean", "neg_frames", "neg_far", "neg_total", "id_switches", "worst", "neg_list")})
    row["cov_min"] = cov[0] if cov else None
    row["n_lt95"] = int(sum(1 for c in cov if c < 0.95))
    return row


def _pmap(fn: Any, specs: list[str], jobs: int) -> list[dict[str, Any]]:
    if jobs <= 1 or len(specs) == 1:
        return [fn(s) for s in specs]
    import multiprocessing as mp

    with mp.get_context("fork").Pool(min(jobs, len(specs))) as pool:
        return pool.map(fn, specs)


def case_main(a: argparse.Namespace) -> list[dict[str, Any]]:
    import functools

    video, dets = Path(a.video), Path(a.dets)
    times = list_frame_times(video)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    for spec in a.variant or ["base:"]:  # build the filtered detection files once, before the workers start
        _, ms = parse_variant(spec)[0], configs(parse_variant(spec)[1])[2]
        if ms is not None:
            filter_dets(dets, ms, Path(a.work))
    return _pmap(functools.partial(_case_variant, a=a, times=times), a.variant or ["base:"], a.jobs)


def ksp_main(a: argparse.Namespace) -> list[dict[str, Any]]:
    video, root, ddir = Path(a.video), Path(a.eval_root), Path(a.dets_dir)
    items = list(read_index(root))
    clips: dict[str, list[Any]] = collections.defaultdict(list)
    for it in items:
        clips[it.clip].append(it)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    scale = 720.0 / 1080.0
    qs_all = {c: [q.text for q in v[0].queries] for c, v in clips.items()}
    all_queries = sorted({q for v in qs_all.values() for q in v})
    rows = []
    for spec in a.variant or ["base:"]:
        name, ov = parse_variant(spec)
        tcfg, pcfg, ms = configs(ov)
        preds = []
        for c, v in clips.items():
            t0, t1 = min(i.t for i in v), max(i.t for i in v)
            start, end = t0 - 0.0, t1 + 1.0 / 30 * 0.5  # [start, end) holds exactly the labelled frames
            times = list_frame_times(video, start, end)
            d = ddir / f"dets_{c}.jsonl"
            if ms is not None:
                d = filter_dets(d, ms, work)
            p = work / f"pred_{name}_{c}.jsonl"
            run_clip(video, d, root, c, start, end, scale, tcfg, pcfg, all_queries, p, times)
            preds.append(p)
        merged = work / f"pred_{name}.jsonl"
        with merged.open("w", encoding="utf-8") as g:
            for p in preds:
                g.write(p.read_text(encoding="utf-8"))
        per: dict[str, Any] = {}
        for c, qs in qs_all.items():
            an = analyse(root, merged, qs, clip=c)
            for q in qs:
                off = official(root, merged, [q], tracking=True)
                per[q] = {"clip": c, **{k: an[q][k] for k in ("n_gt", "cover90", "missed", "missed_frames", "cov_mean", "neg_frames", "neg_far", "neg_total", "id_switches", "n_ids", "worst", "neg_list")}, **off}
        rows.append({"name": name, "overrides": ov, "per_query": per})
    return rows


def md_case(rows: list[dict[str, Any]]) -> str:
    h = "| variant | cover90 | cover90 (scorer) | missed | cov min / mean | spill(pos) | neg frames | traces / polygons (full video) |\n|---|---|---|---|---|---|---|---|\n"
    return h + "\n".join(
        f"| {r['name']} | {r['cover90']:.4f} | {r['cover90_official']:.4f} | {r['missed']} | {r['cov_min']:.3f} / {r['cov_mean']:.4f} / <.95: {r['n_lt95']} | {r['spill_pos']:.3f} | {r['neg_frames']} (far {r['neg_far']})/{r['neg_total']} | {r['traces']} / {r['polygons']} |" for r in rows
    )


def ksp_summary(rows: list[dict[str, Any]]) -> str:
    out = ["| variant | GT-weighted cover90 | missed frames | min cover | neg far (excl. cross-hits*) | id switches | mean jitter | mean spill |", "|---|---|---|---|---|---|---|---|"]
    cross = {"Bob's Mun rocket", "Bill's Mun Rocket", "GILLY", "EVE"}  # known cross hits (similar subtitle / lower-case twin), listed separately
    for r in rows:
        pq = r["per_query"]
        n = sum(v["n_gt"] for v in pq.values())
        c = sum(v["n_gt"] * v["cover90"] for v in pq.values()) / n
        mn = min(w["cov"] for v in pq.values() for w in v["worst"][:1])
        far = sum(v["neg_far"] for q, v in pq.items() if q not in cross)
        farx = sum(v["neg_far"] for q, v in pq.items() if q in cross)
        jit = [v["jitter_mean"] for v in pq.values() if v.get("jitter_mean") is not None]
        out.append(f"| {r['name']} | {c:.4f} | {sum(v['missed_frames'] for v in pq.values())} | {mn:.3f} | {far} (+{farx}) | {sum(v['id_switches'] for v in pq.values())} | {np.mean(jit):.4f} | {np.mean([v['spill_pos'] for v in pq.values()]):.3f} |")
    return "\n".join(out)


def md_ksp(rows: list[dict[str, Any]]) -> str:
    out = []
    for r in rows:
        out.append(f"### {r['name']} {r['overrides']}\n")
        out.append("| clip | subtitle | GT frames | cover90 | missed frames (cov<5%) | neg frames | id switches (ids) | jitter | spill |\n|---|---|---|---|---|---|---|---|---|")
        for q, v in r["per_query"].items():
            j = v.get("jitter_mean")
            out.append(
                f"| {v['clip']} | {q[:40]} | {v['n_gt']} | {v['cover90']:.3f} | {v['missed']} | {v['neg_frames']} (far {v['neg_far']})/{v['neg_total']} | {v['id_switches']} ({v['n_ids']}) | "
                f"{'-' if j is None else f'{j:.3f}'} | {v['spill_pos']:.3f} |"
            )
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("case", "ksp"):
        s = sub.add_parser(n)
        s.add_argument("--video", required=True)
        s.add_argument("--eval-root", required=True)
        s.add_argument("--variant", action="append")
        s.add_argument("--work", default=str(Path(tempfile.gettempdir()) / "e2e_eval"))
        s.add_argument("--json", default=None)
        s.add_argument("--jobs", type=int, default=6, help="variants evaluated in parallel")
        s.add_argument("--md", default=None, help="write the table here")
        if n == "case":
            s.add_argument("--dets", required=True)
            s.add_argument("--query", action="append", required=True)
            s.add_argument("--worst", type=int, default=0)
        else:
            s.add_argument("--summary", action="store_true", help="one line per variant instead of the per-subtitle tables")
            s.add_argument("--dets-dir", required=True, help="dets_<clip>.jsonl per eval-set clip (qts.video over the clip's time range, all queries)")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    logging.getLogger("qts").setLevel(logging.WARNING)
    rows = case_main(a) if a.cmd == "case" else ksp_main(a)
    text = md_case(rows) if a.cmd == "case" else (ksp_summary(rows) if a.summary else md_ksp(rows))
    print(text)
    if a.cmd == "case" and a.worst:
        for r in rows:
            print(f"\n{r['name']}: worst instances")
            for w in r["worst"][: a.worst]:
                print(f"  frame {w['frame']} t={w['t']:.2f} window={w['window']} h={w['h']:.1f} cov={w['cov']:.3f}")
            print(f"{r['name']}: negative frames with polygons: {r['neg_list'][:a.worst]}")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if a.md:
        Path(a.md).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
