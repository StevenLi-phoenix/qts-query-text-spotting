"""Throughput benchmark + content statistics of the synthetic generator.

Usage:
    python tools/synth/bench.py --n 40 --T 3                 # single process
    python tools/synth/bench.py --n 400 --T 3 --workers 24   # aggregate over worker processes
    python tools/synth/bench.py --n 30 --profile             # cProfile top functions

Reports clips/s, mean per-stage times, and distribution stats over generated labels:
instances per frame, px-size bins, element kinds, segment roles (share of player names), query
length bins / positive share / negative kinds.
"""

from __future__ import annotations

import argparse
import cProfile
import json
import logging
import multiprocessing as mp
import pstats
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from qts.synth import SynthConfig, SynthGenerator, sample_queries

log = logging.getLogger("bench")


def _run(args: tuple[int, int, int, str]) -> dict:
    seed0, n, T, split = args
    gen = SynthGenerator(SynthConfig(), split=split)
    gen.generate(np.random.default_rng(10**6 + seed0), T=T)  # warm-up (fonts, caches)
    st: dict = {"timing": Counter(), "kinds": Counter(), "roles": Counter(), "px": Counter(), "inst": [], "q_len": Counter(),
                "q_pos": 0, "q_n": 0, "q_neg": Counter(), "q_ign": 0, "q_cross": 0, "frame_types": Counter()}
    t0 = time.perf_counter()
    for i in range(n):
        rng = np.random.default_rng(seed0 + i)
        clip = gen.generate(rng, T=T)
        for k, v in gen.last_timing.items():
            st["timing"][k] += v
        for inst in clip.labels[0].instances:  # what is actually on screen in frame 0
            st["kinds"][inst.kind] += 1
            px = float(inst.style.get("px", 0))
            cpx = [c for c in inst.style.get("char_px", []) if c is not None]
            eff = float(np.median(cpx)) if cpx else px
            st["px"]["<9" if eff < 9 else "9-24" if eff <= 24 else "25-40" if eff <= 40 else ">40"] += 1
            roles = {r for _, _, r in inst.style.get("fields", [])} or {"misc"}
            for r in roles:
                st["roles"][r] += 1
            st["roles"]["_lines"] += 1
        st["frame_types"][clip.meta["codec"].get("frame_type", "-")] += 1
        st["inst"].append(len(clip.labels[0].instances))
        qs = sample_queries(clip.labels[0], rng, 8)
        for q in qs:
            L = len(q.text)
            st["q_len"]["1-2" if L <= 2 else "3-8" if L <= 8 else "9-20" if L <= 20 else "21-32" if L <= 32 else "33-64"] += 1
            st["q_n"] += 1
            st["q_pos"] += int(q.present)
            st["q_ign"] += int(not q.present and q.neg_kind is None)
            if q.neg_kind:
                st["q_neg"][q.neg_kind] += 1
            if q.present and len({s.instance_index for s in q.spans}) < len(q.spans) or any(
                sum(c is not None for c in s.char_quads) < sum(not ch.isspace() for ch in q.text) for s in q.spans
            ):
                st["q_cross"] += 0
            if q.present and len(q.spans) >= 2 and len({clip.labels[0].instances[s.instance_index].block_id for s in q.spans} - {-1}) == 1:
                st["q_cross"] += 1
    st["wall"] = time.perf_counter() - t0
    st["n"] = n
    return st


def _merge(parts: list[dict]) -> dict:
    out: dict = {"timing": Counter(), "kinds": Counter(), "roles": Counter(), "px": Counter(), "inst": [], "q_len": Counter(),
                 "q_pos": 0, "q_n": 0, "q_neg": Counter(), "q_ign": 0, "q_cross": 0, "frame_types": Counter(), "n": 0}
    for p in parts:
        for k in ("timing", "kinds", "roles", "px", "q_len", "q_neg", "frame_types"):
            out[k].update(p[k])
        out["inst"] += p["inst"]
        for k in ("q_pos", "q_n", "q_ign", "q_cross", "n"):
            out[k] += p[k]
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--T", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--split", default="train")
    ap.add_argument("--profile", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    log.setLevel(logging.INFO)
    t0 = time.perf_counter()
    if a.profile:
        pr = cProfile.Profile()
        pr.enable()
        res = _run((0, a.n, a.T, a.split))
        pr.disable()
        ps = pstats.Stats(pr).sort_stats("cumulative")
        ps.print_stats(35)
        ps.sort_stats("tottime").print_stats(25)
    elif a.workers <= 1:
        res = _run((0, a.n, a.T, a.split))
    else:
        per = a.n // a.workers
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.workers) as pool:
            parts = pool.map(_run, [(i * 100_000, per, a.T, a.split) for i in range(a.workers)])
        res = _merge(parts)
        res["agg_wall"] = max(p["wall"] for p in parts)
    wall = time.perf_counter() - t0
    n = res["n"]
    tm = {k: round(v / n * 1e3, 1) for k, v in res["timing"].items()}
    if a.workers > 1:
        rate = n / res["agg_wall"]
    else:
        rate = n / res["wall"]
    lines = sum(res["kinds"].values())
    roles_tot = max(1, res["roles"].pop("_lines", 0))
    summary = {
        "clips": n,
        "T": a.T,
        "workers": a.workers,
        "clips_per_s": round(rate, 2),
        "ms_per_clip_stage": tm,
        "instances_per_frame_mean": round(float(np.mean(res["inst"])), 1),
        "px_bins": {k: round(v / max(1, sum(res["px"].values())), 3) for k, v in sorted(res["px"].items())},
        "kinds": {k: round(v / lines, 3) for k, v in res["kinds"].most_common()},
        "role_share_of_lines": {k: round(v / roles_tot, 3) for k, v in res["roles"].most_common()},
        "query_len": {k: round(v / max(1, res["q_n"]), 3) for k, v in sorted(res["q_len"].items())},
        "query_pos_share": round(res["q_pos"] / max(1, res["q_n"]), 3),
        "query_ignore_only": res["q_ign"],
        "query_cross_line_pos": res["q_cross"],
        "neg_kinds": dict(res["q_neg"].most_common()),
        "frame_types": dict(res["frame_types"]),
        "wall_s": round(wall, 1),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    if a.json:
        a.json.write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
