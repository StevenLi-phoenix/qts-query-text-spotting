"""Mac side of the single-graph benchmark: per-frame latency per compute-unit tier + numeric check against the reference.

Needs only numpy + coremltools (no cv2, no torch). Run on the Mac next to the directory ``export_single.py`` wrote:

    UV_PYTHON_DOWNLOADS=never uv run --python 3.12 --with coremltools --with numpy \
        bench_single_mac.py --dir <export dir> --out <result dir>

For every package in ``manifest.json`` and every tier (CPU_AND_NE, CPU_AND_GPU, ALL) it loads the model, warms up,
times ``--runs`` calls of ``MLModel.predict`` (inputs fp16, as the app would feed them; the real frame when the package
has a reference, random pixels otherwise) and reports median / P90 / mean / min / max in ms. For packages with a reference
it also compares the output of that tier with the PyTorch fp32 output (match probability map: max / mean abs
difference, sign flips of the logit on the reference's positive cells; geometry difference on those cells) and stores the raw
fp16 output as ``<result dir>/<name>.<tier>.out.npz`` for ``compare_single.py`` (box decoding runs on n8).
Writes ``<result dir>/results.json`` (partial results are flushed after every package) and prints ``uptime`` before / after each package.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import coremltools as ct
import numpy as np

TIERS = {"NE": "CPU_AND_NE", "GPU": "CPU_AND_GPU", "ALL": "ALL"}


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def machine_info() -> dict:
    return {"platform": platform.platform(), "python": sys.version.split()[0], "chip": sh("sysctl -n machdep.cpu.brand_string"),
            "macos": sh("sw_vers -productVersion"), "mem_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1),
            "cores": sh("sysctl -n hw.ncpu"), "coremltools": ct.__version__, "thermal": sh("pmset -g therm | tail -n 3"),
            "low_power_mode": sh("pmset -g | grep -i lowpowermode"), "uptime_start": sh("uptime")}


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "mean": float(a.mean()), "min": float(a.min()),
            "max": float(a.max()), "std": float(a.std()), "n": int(a.size)}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))


def compare(out: np.ndarray, ref: np.ndarray) -> dict:
    """out / ref (13, h, w): channel 0 match logit, 1..12 geometry (signed-log offsets)."""
    pr, po = sigmoid(ref[0]), sigmoid(out[0])
    pos = pr > 0.3  # cells the decoder would take from the reference
    res = {"finite": bool(np.isfinite(out).all()), "prob_max_abs_diff": float(np.abs(po - pr).max()),
           "prob_mean_abs_diff": float(np.abs(po - pr).mean()), "ref_cells_prob_gt_0.3": int(pos.sum()),
           "sign_flips_of_logit": int(((out[0] > 0) != (ref[0] > 0)).sum()),
           "logit_max_abs_diff": float(np.abs(out[0] - ref[0]).max())}
    if pos.any():
        d = np.abs(out[1:][:, pos] - ref[1:][:, pos])
        res.update(geo_max_abs_diff_on_pos=float(d.max()), geo_mean_abs_diff_on_pos=float(d.mean()),
                   prob_max_abs_diff_on_pos=float(np.abs(po - pr)[pos].max()))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, required=True, help="export directory (manifest.json + packages + refs)")
    ap.add_argument("--out", type=Path, required=True, help="result directory")
    ap.add_argument("--tiers", default="NE,GPU,ALL")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--only", default="", help="only packages whose name contains this")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.dir / "manifest.json").read_text())
    pkgs = [p for p in manifest["packages"] if p["status"] == "ok" and args.only in p["name"]]
    tiers = args.tiers.split(",")
    info = machine_info()
    results: dict = {"machine": info, "args": {"runs": args.runs, "warmup": args.warmup, "tiers": tiers}, "meta": manifest["meta"], "packages": {}}
    log(f"{len(pkgs)} packages, tiers {tiers}, runs {args.runs} (+{args.warmup} warmup); {info['chip']} macOS {info['macos']}; {info['uptime_start']}")
    rpath = args.out / "results.json"

    for n, rec in enumerate(pkgs, 1):
        name = rec["name"]
        ref = np.load(args.dir / rec["ref"]) if rec.get("ref") else None
        h, w = rec["size"][1], rec["size"][0]
        if ref is not None:
            feed = {"image": ref["img"].astype(np.float16)[None], "tok": ref["tok"].astype(np.float16), "q": ref["q"].astype(np.float16)}
        else:
            rng = np.random.default_rng(0)
            feed = {"image": rng.uniform(0, 255, (1, 3, h, w)).astype(np.float16),
                    "tok": rng.standard_normal((1, 1, rec["length"], 192)).astype(np.float16), "q": rng.standard_normal((1, 1, 192)).astype(np.float16)}
            for spec in rec["inputs"]:  # real tok / q shapes from the package spec
                if spec["name"] in ("tok", "q"):
                    feed[spec["name"]] = rng.standard_normal(spec["shape"]).astype(np.float16)
        entry: dict = {"query": rec["query"], "size": rec["size"], "uptime_before": sh("uptime"), "tiers": {}}
        log(f"[{n}/{len(pkgs)}] {name}  ({rec['query']!r}, {w}x{h}, input {'real frame' if ref is not None else 'random'})")
        for t in tiers:
            e: dict = {}
            try:
                t0 = time.perf_counter()
                model = ct.models.MLModel(str(args.dir / rec["file"]), compute_units=getattr(ct.ComputeUnit, TIERS[t]))
                e["load_s"] = round(time.perf_counter() - t0, 2)
                for _ in range(args.warmup):
                    model.predict(feed)
                ms = []
                for _ in range(args.runs):
                    t1 = time.perf_counter()
                    model.predict(feed)
                    ms.append((time.perf_counter() - t1) * 1e3)
                e.update(stats(ms))
                if ref is not None:
                    out = model.predict(feed)["out"].astype(np.float16)
                    np.savez_compressed(args.out / f"{name}.{t}.out.npz", out=out[0])
                    e["numerics"] = compare(out[0].astype(np.float32), ref["out"][0])
                log(f"      {t:3s} median {e['median']:7.2f} ms  p90 {e['p90']:7.2f}  min {e['min']:7.2f}  max {e['max']:7.2f}  (load {e['load_s']} s)"
                    + (f"  prob max|d| {e['numerics']['prob_max_abs_diff']:.4f} mean {e['numerics']['prob_mean_abs_diff']:.6f}" if "numerics" in e else ""))
            except Exception as ex:
                e["error"] = f"{type(ex).__name__}: {ex}"[:400]
                log(f"      {t:3s} FAILED {e['error']}")
            entry["tiers"][t] = e
        entry["uptime_after"] = sh("uptime")
        results["packages"][name] = entry
        rpath.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        log("      load:", entry["uptime_after"])
    log("done ->", rpath)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
