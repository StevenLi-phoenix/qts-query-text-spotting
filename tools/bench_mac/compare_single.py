"""n8 side of the single-graph check: decode boxes from the PyTorch reference and from every Core ML tier, compare them.

    .venv-coreml/bin/python tools/bench_mac/compare_single.py --export runs/bench_m4/single_160000/export \
        --mac runs/bench_m4/single_160000/mac --out runs/bench_m4/single_160000/report.json

``--mac`` is the result directory of ``bench_single_mac.py`` (``results.json`` + ``<name>.<tier>.out.npz``). Both sides go
through ``qts.model.decode.decode_query`` (default ``DecodeConfig``); boxes are paired greedily by mean corner distance.
The report holds, per package and tier: detections per side, the pairing, max / mean corner deviation in pixels (network
input coordinates), score differences, the match-probability differences measured on the Mac, the latency block of
``results.json``, and the best IoU of the reference boxes with the ground-truth spans of the frame (when its eval-set
``index.jsonl`` is found). Exit status 1 when any tier has a different box count or a corner deviation above ``--tol-px``.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from qts.model.decode import DecodeConfig, decode_query, quad_iou  # noqa: E402

log = logging.getLogger("bench_mac.compare_single")
TIERS = ("NE", "GPU", "ALL")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def decode(out: np.ndarray, cfg: DecodeConfig) -> list:
    """out (13, h, w) logit + geometry -> detections (network input pixels)."""
    return decode_query(sigmoid(out[0]), out[1:].astype(np.float32), cfg)


def pair_boxes(ref: list, got: list) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Greedy pairing by mean corner distance; returns (pairs, distance matrix)."""
    if not ref or not got:
        return [], np.zeros((len(ref), len(got)))
    d = np.array([[np.linalg.norm(r.quad - g.quad, axis=1).mean() for g in got] for r in ref])
    pairs, used_r, used_g = [], set(), set()
    for flat in np.argsort(d, axis=None):
        i, j = divmod(int(flat), d.shape[1])
        if i not in used_r and j not in used_g:
            pairs.append((i, j))
            used_r.add(i)
            used_g.add(j)
    return sorted(pairs), d


def gt_quads(frame: str | None, query: str) -> list[np.ndarray] | None:
    """Ground-truth span quads of ``query`` in the eval-set index next to ``frames/`` (None when not found)."""
    if not frame:
        return None
    p = Path(frame)
    root = next((a for a in p.parents if (a / "index.jsonl").exists()), None)
    if root is None:
        return None
    rel = p.relative_to(root).as_posix()
    for line in (root / "index.jsonl").open(encoding="utf-8"):
        item = json.loads(line)
        if item["image"] == rel:
            return [np.array(s["quad"], np.float32) for q in item["queries"] if q["text"] == query for s in q["spans"]]
    return None


def det_json(d) -> dict:
    return {"score": round(float(d.score), 4), "quad": [[round(float(x), 2) for x in c] for c in d.quad]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--mac", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tol-px", type=float, default=1.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = DecodeConfig()
    manifest = json.loads((args.export / "manifest.json").read_text())
    mac = json.loads((args.mac / "results.json").read_text())
    report: dict = {"meta": manifest["meta"], "machine": mac["machine"], "bench_args": mac["args"], "decode": cfg.__dict__, "tol_px": args.tol_px, "packages": {}}
    ok = True
    for rec in manifest["packages"]:
        name = rec["name"]
        res = mac["packages"].get(name)
        if res is None:
            continue
        entry: dict = {"query": rec["query"], "size": rec["size"], "latency_ms": {t: {k: round(v, 3) for k, v in e.items() if k in ("median", "p90", "mean", "min", "max", "n")}
                                                                                    for t, e in res["tiers"].items() if "median" in e},
                       "uptime_before": res["uptime_before"], "uptime_after": res["uptime_after"]}
        if rec.get("ref"):
            ref = np.load(args.export / rec["ref"])
            ref_dets = decode(ref["out"][0], cfg)
            gts = gt_quads(rec.get("frame"), rec["query"])
            entry.update(frame=rec.get("frame"), reference={"n": len(ref_dets), "dets": [det_json(d) for d in ref_dets]})
            if gts is not None:
                entry["reference"]["n_gt"] = len(gts)
                entry["reference"]["best_iou_per_gt"] = [round(max((quad_iou(g, d.quad) for d in ref_dets), default=0.0), 3) for g in gts]
            entry["tiers"] = {}
            for t in TIERS:
                fp = args.mac / f"{name}.{t}.out.npz"
                if not fp.exists():
                    continue
                got = decode(np.load(fp)["out"].astype(np.float32), cfg)
                pairs, _ = pair_boxes(ref_dets, got)
                dev = [np.linalg.norm(ref_dets[i].quad - got[j].quad, axis=1) for i, j in pairs]
                t_rep = {"n_coreml": len(got), "n_ref": len(ref_dets), "same_count": len(got) == len(ref_dets), "paired": len(pairs),
                         "corner_dev_px_max": round(float(max((d.max() for d in dev), default=0.0)), 4),
                         "corner_dev_px_mean": round(float(np.mean([d.mean() for d in dev])) if dev else 0.0, 4),
                         "score_abs_diff_max": round(float(max((abs(ref_dets[i].score - got[j].score) for i, j in pairs), default=0.0)), 5),
                         "numerics": res["tiers"][t].get("numerics"), "dets": [det_json(d) for d in got]}
                t_rep["pass"] = t_rep["same_count"] and t_rep["corner_dev_px_max"] <= args.tol_px
                ok &= bool(t_rep["pass"])
                entry["tiers"][t] = t_rep
                log.info("%s %-3s boxes ref %d / coreml %d, corner dev max %.3f px mean %.3f px, score diff max %.4f -> %s", name, t, len(ref_dets), len(got),
                         t_rep["corner_dev_px_max"], t_rep["corner_dev_px_mean"], t_rep["score_abs_diff_max"], "PASS" if t_rep["pass"] else "FAIL")
        report["packages"][name] = entry
    report["all_pass"] = ok
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    log.info("report -> %s (all_pass=%s)", args.out, ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
