"""QTS Core ML latency benchmark for Apple silicon (written for a Mac mini M4).

Usage (from the unpacked folder, one command, nothing else to install):

    uv run --with coremltools --with numpy bench.py

Options:  --dist DIR (default: ./dist)  --runs 60  --warmup 10  --only SUBSTR  --units ALL,CPU_AND_NE,CPU_AND_GPU,CPU_ONLY
          --budget 16.6  --out results.json  --no-plan  --no-check  --selftest (fake timings, no Core ML; tests the report code)

What it does: for every .mlpackage listed in dist/manifest.json and each compute-unit setting it loads the model, warms up,
runs >= 50 predictions on random inputs and reports median / P90 milliseconds. It then prints
  1. a table sorted by best median latency (one column per compute unit, GFLOPs, params, output size),
  2. the share of ops Core ML puts on the Neural Engine / GPU / CPU under ComputeUnit.ALL, and which op types fall back,
  3. estimates for  backbone + 1 query head + (0 / 1 / 4) verifier candidates,
  4. a numeric check of the real-weight model (fp16 Core ML vs the fp32 PyTorch reference stored in dist/).
Everything is also written to results.json. A package that fails to load / compile / run is reported and skipped.
Timings are Python `predict()` wall times: they include copying the inputs / outputs between numpy and Core ML
(the backbone returns ~21 MB), so they are an upper bound of what a native pipeline sees. Keep the machine awake and
cool (`caffeinate -i uv run ...`), nothing else heavy running.
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

UNITS = {"ALL": "ALL", "NE": "CPU_AND_NE", "GPU": "CPU_AND_GPU", "CPU": "CPU_ONLY"}  # short name -> ct.ComputeUnit member
HERE = Path(__file__).resolve().parent


def log(*a) -> None:
    print(*a, flush=True)


def sh(cmd: str) -> str:
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def machine_info() -> dict:
    info = {
        "platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0],
        "chip": sh("sysctl -n machdep.cpu.brand_string") or platform.processor(),
        "macos": sh("sw_vers -productVersion"), "build": sh("sw_vers -buildVersion"),
        "mem_gb": round(int(sh("sysctl -n hw.memsize") or 0) / 2**30, 1),
        "cores": sh("sysctl -n hw.ncpu"), "thermal": sh("pmset -g therm | tail -n 3"),
        "low_power_mode": sh("pmset -g | grep -i lowpowermode"),
    }
    try:
        import coremltools as ct
        info["coremltools"] = ct.__version__
    except Exception:
        info["coremltools"] = None
    return info


# ----------------------------------------------------------------------------- inputs / timing
def make_inputs(specs: list[dict], seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    out = {}
    for s in specs:
        shape, dt = tuple(s["shape"]), np.dtype(s["dtype"])
        if s["name"] == "image" or s["name"] == "strip":
            a = rng.uniform(0, 255 if s["name"] == "image" else 1, shape)
        elif s["name"] == "p_hat":
            a = rng.standard_normal(shape)
            a /= np.linalg.norm(a, axis=1, keepdims=True)
        else:
            a = rng.standard_normal(shape)
        out[s["name"]] = a.astype(dt)
    return out


def stats(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "mean": float(a.mean()), "min": float(a.min()),
            "max": float(a.max()), "std": float(a.std()), "n": int(a.size)}


def time_model(model, inputs: dict, warmup: int, runs: int) -> dict:
    for _ in range(warmup):
        model.predict(inputs)
    ms = []
    for _ in range(runs):
        t = time.perf_counter()
        model.predict(inputs)
        ms.append((time.perf_counter() - t) * 1e3)
    return stats(ms)


def op_placement(model) -> dict:
    """Which device Core ML assigns each op of the (ComputeUnit.ALL) model to; cost-weighted shares + fallback op types."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(path=model.get_compiled_model_path(), compute_units=ct.ComputeUnit.ALL)
    fn = plan.model_structure.program.functions["main"]
    share, count, nonane = Counter(), Counter(), Counter()
    for op in fn.block.operations:
        if op.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        if usage is None:
            continue
        dev = type(usage.preferred_compute_device).__name__
        dev = "ANE" if "NeuralEngine" in dev else "GPU" if "GPU" in dev else "CPU"
        cost = plan.get_estimated_cost_for_mlprogram_operation(op)
        w = float(cost.weight) if cost is not None and cost.weight is not None else 0.0
        share[dev] += w
        count[dev] += 1
        if dev != "ANE":
            nonane[f"{op.operator_name}@{dev}"] += w or 1e-9
    tot = sum(share.values()) or 1.0
    return {"cost_share": {k: round(v / tot, 4) for k, v in share.items()}, "op_count": dict(count),
            "top_non_ane": [[k, round(v / tot, 4)] for k, v in nonane.most_common(8)]}


def bench_package(rec: dict, dist: Path, units: list[str], warmup: int, runs: int, plan: bool) -> dict:
    import coremltools as ct

    path = dist / rec["file"]
    inputs = make_inputs(rec["inputs"])
    res: dict = {"units": {}}
    for u in units:
        entry: dict = {}
        try:
            t0 = time.perf_counter()
            model = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, UNITS[u]))
            entry["load_s"] = round(time.perf_counter() - t0, 2)
            entry.update(time_model(model, inputs, warmup, runs))
            if u == "ALL" and plan:
                try:
                    res["placement"] = op_placement(model)
                except Exception as e:  # needs macOS 14.4+
                    res["placement_error"] = f"{type(e).__name__}: {e}"[:300]
        except Exception as e:
            entry["error"] = f"{type(e).__name__}: {e}"[:400]
        res["units"][u] = entry
        if "median" in entry:
            log(f"      {u:4s} median {entry['median']:8.2f} ms  p90 {entry['p90']:8.2f}  (load {entry['load_s']} s)")
        else:
            log(f"      {u:4s} FAILED: {entry.get('error')}")
    return res


def fake_package(rec: dict, units: list[str]) -> dict:
    rnd = random.Random(rec["name"])
    g = rec["gflops"]
    f = {"ALL": 0.20, "NE": 0.22, "GPU": 0.35, "CPU": 2.0}
    res = {"units": {}}
    for u in units:
        if rnd.random() < 0.05:
            res["units"][u] = {"error": "RuntimeError: fake failure"}
            continue
        m = (0.3 + g * f[u]) * rnd.uniform(0.9, 1.1)
        res["units"][u] = {"median": m, "p90": m * 1.08, "mean": m, "min": m * 0.95, "max": m * 1.3, "std": m * 0.03, "n": 60, "load_s": 1.0}
    res["placement"] = {"cost_share": {"ANE": 0.8, "GPU": 0.15, "CPU": 0.05}, "op_count": {"ANE": 100, "GPU": 10, "CPU": 5},
                        "top_non_ane": [["matmul@GPU", 0.1], ["softmax@CPU", 0.04]]}
    return res


# ----------------------------------------------------------------------------- numeric check
def numeric_check(dist: Path, results: dict, units: list[str]) -> dict | None:
    ref = dist / "ref_cur_1280x736.npz"
    names = ("bb_cur_1280x736", "match_cur_L16_1280x736")
    if not ref.exists() or any(n not in results for n in names):
        return None
    import coremltools as ct

    z = np.load(ref)
    out_ref = z["out"].astype(np.float32)[0]  # (13, h, w)
    img = z["img"].astype(np.float16)[None]
    res = {}
    for u in [x for x in ("ALL", "CPU") if x in units]:
        try:
            cu = getattr(ct.ComputeUnit, UNITS[u])
            bb = ct.models.MLModel(str(dist / f"{names[0]}.mlpackage"), compute_units=cu)
            mm = ct.models.MLModel(str(dist / f"{names[1]}.mlpackage"), compute_units=cu)
            f = bb.predict({"image": img})
            o = mm.predict({**f, "tok": z["tok"].astype(np.float16), "q": z["q"].astype(np.float16)})["out"].astype(np.float32)[0]
            d = np.abs(o - out_ref)
            res[u] = {"finite": bool(np.isfinite(o).all()), "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                      "match_logit_max_abs_diff": float(d[0].max()), "geo_max_abs_diff": float(d[1:].max()),
                      "ref_max_abs": float(np.abs(out_ref).max()),
                      "match_corr": float(np.corrcoef(o[0].ravel(), out_ref[0].ravel())[0, 1])}
        except Exception as e:
            res[u] = {"error": f"{type(e).__name__}: {e}"[:300]}
    return res


# ----------------------------------------------------------------------------- report
def med(results: dict, name: str, unit: str) -> float | None:
    return results.get(name, {}).get("units", {}).get(unit, {}).get("median")


def best_unit(results: dict, name: str, units: list[str]) -> tuple[str | None, float | None]:
    c = [(med(results, name, u), u) for u in units if med(results, name, u) is not None]
    return (min(c)[1], min(c)[0]) if c else (None, None)


def fmt(v: float | None, w: int = 8) -> str:
    return f"{v:{w}.2f}" if v is not None else " " * (w - 3) + "n/a"


def print_table(rows: list[tuple], header: str, head: list[str]) -> None:
    log("\n" + header)
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) for i, h in enumerate(head)] if rows else [len(h) for h in head]
    log("  ".join(str(h).ljust(w) if i == 0 else str(h).rjust(w) for i, (h, w) in enumerate(zip(head, widths))))
    for r in rows:
        log("  ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths))))


def per_package_table(recs: dict[str, dict], results: dict, units: list[str]) -> list[dict]:
    rows, out = [], []
    for name, rec in recs.items():
        bu, bm = best_unit(results, name, units)
        cells = []
        for u in units:
            e = results.get(name, {}).get("units", {}).get(u, {})
            cells.append(f"{e['median']:.2f}/{e['p90']:.2f}" if "median" in e else ("FAIL" if "error" in e else "-"))
        pl = results.get(name, {}).get("placement", {}).get("cost_share", {})
        ane = f"{100 * pl['ANE']:.0f}%" if "ANE" in pl else "-"
        rows.append((bm if bm is not None else 1e9, (name, f"{rec['gflops']:.2f}", f"{rec['params_m']:.2f}", f"{rec['out_mb']:.1f}", *cells, bu or "-", ane)))
        out.append({"name": name, "gflops": rec["gflops"], "params_m": rec["params_m"], "best_unit": bu, "best_median_ms": bm})
    rows.sort(key=lambda r: r[0])
    print_table([r[1] for r in rows], "Per-package latency, ms (median/P90), sorted by best median; ANE = share of op cost placed on the Neural Engine under ALL",
                ["package", "GFLOPs", "Mparam", "outMB", *[f"{u} med/p90" for u in units], "best", "ANE"])
    return sorted(out, key=lambda r: (r["best_median_ms"] is None, r["best_median_ms"]))


def combos(recs: dict[str, dict], results: dict, units: list[str], budget: float, vname: str, top: int = 30) -> list[dict]:
    """backbone + 1 query head + n verifier candidates (n = 0, 1, 4)."""
    bbs = [n for n, r in recs.items() if r["kind"] == "backbone"]
    mms = [n for n, r in recs.items() if r["kind"] == "match"]

    def cands(prefix: str) -> list[str]:
        return [n for n, r in recs.items() if r["kind"] == "verifier" and n.startswith(prefix)]

    def cost(parts: list[tuple[str, int]], unit: str | None) -> float | None:
        """parts = [(package, multiplicity)]; unit None -> best unit per component (models may run on different units)."""
        tot = 0.0
        for n, k in parts:
            m = med(results, n, unit) if unit else best_unit(results, n, units)[1]
            if m is None:
                return None
            tot += k * m
        return tot

    def verif_parts(prefix: str, n: int) -> list[list[tuple[str, int]]]:
        """options for n candidates: n single runs, or one batch-4 run when n == 4."""
        if n == 0:
            return [[]]
        opts = [[(f"{prefix}_b1", n)]] if f"{prefix}_b1" in recs else []
        if n == 4 and f"{prefix}_b4" in recs:
            opts.append([(f"{prefix}_b4", 1)])
        return opts

    pairs = []
    default_match = {recs[m]["res_tag"]: m for m in mms if m.startswith("match_cur_L16")}
    for b in bbs:
        m = default_match.get(recs[b]["res_tag"])
        if m:
            pairs.append((b, m))
    by_tag: dict[str, list[str]] = {}
    for b in bbs:
        by_tag.setdefault(recs[b]["res_tag"], []).append(b)
    for tag, group in by_tag.items():
        fast = sorted(group, key=lambda n: best_unit(results, n, units)[1] or 1e9)[:3]
        cur = [n for n in group if n.startswith("bb_cur")]
        for b in dict.fromkeys(fast + cur):
            for m in mms:
                if recs[m]["res_tag"] == tag:
                    pairs.append((b, m))
    pairs = list(dict.fromkeys(pairs))

    rows = []
    for b, m in pairs:
        row = {"backbone": b, "match": m, "verifier": vname, "gflops": round(recs[b]["gflops"] + recs[m]["gflops"], 2), "totals": {}}
        for u in [None, *units]:
            key = "mix" if u is None else u
            tot = {}
            for n in (0, 1, 4):
                best = None
                for opt in verif_parts(vname, n):
                    c = cost([(b, 1), (m, 1), *opt], u)
                    if c is not None and (best is None or c < best):
                        best = c
                tot[str(n)] = best
            row["totals"][key] = tot
        rows.append(row)
    rows.sort(key=lambda r: (r["totals"]["mix"]["0"] is None, r["totals"]["mix"]["0"]))
    show = []
    for r in rows[:top]:
        t = r["totals"]
        mark = lambda v: ("*" if v is not None and v <= budget else " ")  # noqa: E731
        cell = lambda d, n: f"{d[n]:.1f}{mark(d[n])}" if d[n] is not None else "n/a"  # noqa: E731
        show.append((r["backbone"].replace("bb_", ""), r["match"].replace("match_", ""), f"{r['gflops']:.1f}",
                     *[cell(t["mix"], n) for n in ("0", "1", "4")], *[cell(t[u], "0") for u in units]))
    print_table(show, f"Estimated ms per frame = backbone + 1 query head + n verifier candidates ({vname}); '*' = within {budget} ms budget.\n"
                "'mix' = each model on its fastest compute unit; right-hand columns = everything on one unit, 0 candidates. Sorted by mix, 0 candidates.\n"
                "Excludes decode / tracking / video decode / geometry post-processing. Backbone slim8/ctx8 channels (96) differ from the agg_* heads (a8 48/64):\n"
                "that 1x1 conv costs < 0.6 GFLOPs and is ignored in the pairing.",
                ["backbone", "match", "GFLOPs", "mix+0", "mix+1", "mix+4", *[f"{u}+0" for u in units]])
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", type=Path, default=HERE / "dist")
    ap.add_argument("--runs", type=int, default=60)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--only", default="", help="only packages whose name contains this")
    ap.add_argument("--units", default="ALL,CPU_AND_NE,CPU_AND_GPU,CPU_ONLY")
    ap.add_argument("--budget", type=float, default=16.6)
    ap.add_argument("--verifier", default="verif_s", help="verifier family for the combination table (verif_s | verif_m)")
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    ap.add_argument("--no-plan", action="store_true", help="skip the op placement report")
    ap.add_argument("--no-check", action="store_true", help="skip the numeric check")
    ap.add_argument("--selftest", action="store_true", help="fake timings, no Core ML (tests parsing / tables)")
    args = ap.parse_args()

    inv = {v: k for k, v in UNITS.items()}
    units = [inv.get(u.strip(), u.strip()) for u in args.units.split(",")]
    bad = [u for u in units if u not in UNITS]
    if bad:
        ap.error(f"unknown units {bad}; use {list(UNITS.values())}")
    if args.runs < 50:
        log(f"warning: --runs {args.runs} < 50, medians are less reliable")
    mpath = args.dist / "manifest.json"
    if not mpath.exists():
        log(f"no manifest at {mpath}: run from the unpacked folder or pass --dist")
        return 2
    manifest = json.loads(mpath.read_text())
    recs = {r["name"]: r for r in manifest["packages"] if r.get("status") == "ok" and args.only in r["name"]
            and (args.selftest or (args.dist / r["file"]).exists())}
    skipped = [r["name"] for r in manifest["packages"] if r.get("status") != "ok"]
    info = machine_info()
    log("=" * 100)
    log("QTS Core ML benchmark   " + time.strftime("%Y-%m-%d %H:%M:%S"))
    for k, v in info.items():
        if v:
            log(f"  {k:14s} {v}")
    log(f"  packages: {len(recs)}  units: {units}  runs: {args.runs} (+{args.warmup} warmup)  export meta: {manifest.get('meta', {}).get('coremltools')} / torch {manifest.get('meta', {}).get('torch')}")
    if skipped:
        log(f"  not exported (conversion failed on n8, see manifest): {skipped}")
    log("=" * 100)
    if not args.selftest:
        try:
            import coremltools  # noqa: F401
        except Exception as e:
            log(f"coremltools import failed: {e}")
            return 2

    results: dict = {}
    order = sorted(recs, key=lambda n: ({"backbone": 0, "match": 1, "verifier": 2}[recs[n]["kind"]], recs[n]["gflops"]))
    interrupted = False
    try:
        for i, name in enumerate(order, 1):
            log(f"[{i:2d}/{len(order)}] {name}  ({recs[name]['gflops']} GFLOPs)")
            try:
                results[name] = fake_package(recs[name], units) if args.selftest else bench_package(recs[name], args.dist, units, args.warmup, args.runs, not args.no_plan)
            except Exception as e:  # never abort the whole run for one package
                results[name] = {"units": {u: {"error": f"{type(e).__name__}: {e}"[:300]} for u in units}}
                log(f"      FAILED: {e}")
            args.out.write_text(json.dumps({"machine": info, "partial": True, "results": results}, indent=1))
    except KeyboardInterrupt:
        interrupted = True
        log("\ninterrupted: reporting what finished")

    recs = {n: recs[n] for n in order if n in results}
    table = per_package_table(recs, results, units)
    log("\nOp placement under ComputeUnit.ALL (cost-weighted share; top ops that are NOT on the Neural Engine):")
    for n in recs:
        p = results[n].get("placement")
        if p:
            cs = " ".join(f"{k} {100 * v:.0f}%" for k, v in p["cost_share"].items())
            log(f"  {n:34s} {cs:30s} off-ANE: " + ", ".join(f"{k} {100 * v:.1f}%" for k, v in p["top_non_ane"][:5]))
        elif results[n].get("placement_error"):
            log(f"  {n:34s} unavailable: {results[n]['placement_error']}")
    comb = combos(recs, results, units, args.budget, args.verifier)
    check = None
    if not args.no_check and not args.selftest and not interrupted:
        check = numeric_check(args.dist, results, units)
        if check:
            log("\nNumeric check, real weights (fp16 Core ML backbone->match vs fp32 PyTorch on the stored frame):")
            for u, r in check.items():
                log(f"  {u:4s} {r}")
    args.out.write_text(json.dumps({"machine": info, "args": {k: str(v) for k, v in vars(args).items()}, "partial": interrupted,
                                    "export_meta": manifest.get("meta"), "packages": {n: {**recs[n], **results[n]} for n in recs},
                                    "ranking": table, "combos": comb, "numeric_check": check}, indent=1, ensure_ascii=False))
    log(f"\nwrote {args.out}  -- send this file back.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
