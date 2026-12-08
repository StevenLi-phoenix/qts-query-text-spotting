"""Frame-level size / length / rotation statistics of the synthetic generator.

Usage:
    python tools/synth/dist.py --n 400 --workers 4            # distribution table
    python tools/synth/dist.py --timing 100                   # single-process ms per frame

For every frame it asks "is there at least one line with property X" (an instance counts when its
mean character visibility is >= 0.5), so the numbers are comparable with the target distribution
of docs/DESIGN.md section 4 (big text, long lines, rotated text). Small text (line height < 20 px)
is reported as instances per frame so changes to the game-UI part are visible.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time

import numpy as np

from qts.synth import SynthConfig, SynthGenerator
from qts.types import TextInstance

log = logging.getLogger("dist")

MIN_VIS = 0.5


def line_geometry(inst: TextInstance) -> tuple[float, float, float]:
    """(height px, width px, reading angle in degrees [0, 360)) of a line quad (tl, tr, br, bl)."""
    q = np.asarray(inst.quad, np.float64)
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    t = q[1] - q[0]
    return float(h), float(w), float(np.degrees(np.arctan2(t[1], t[0])) % 360.0)


def _visible(inst: TextInstance) -> bool:
    v = [c.vis for c in inst.chars if c is not None]
    return bool(v) and float(np.mean(v)) >= MIN_VIS


def frame_flags(insts: list[TextInstance]) -> dict[str, int]:
    f = dict.fromkeys(
        ["h64", "h90_160", "w640", "w900", "len32", "rot90", "rot_other", "rot_any", "rot90_h20_120", "rot_other_h20_120"], 0
    )
    for inst in insts:
        if not _visible(inst):
            continue
        h, w, a = line_geometry(inst)
        n = len(inst.text)
        f["h64"] |= h >= 64
        f["h90_160"] |= 90 <= h <= 160
        f["w640"] |= w > 640
        f["w900"] |= w > 900
        f["len32"] |= n > 32
        dev = min(a, 360 - a)  # deviation from upright reading
        near90 = 60 <= a <= 120 or 240 <= a <= 300
        f["rot90"] |= near90
        f["rot_other"] |= (dev > 15) and not near90
        f["rot_any"] |= dev > 15
        f["rot90_h20_120"] |= near90 and 20 <= h <= 120
        f["rot_other_h20_120"] |= (dev > 15) and not near90 and 20 <= h <= 120
    return {k: int(v) for k, v in f.items()}


def _work(args: tuple[list[int], int, str, bool]) -> dict:
    seeds, T, kind, clean = args
    gen = SynthGenerator(SynthConfig(clean=clean), split="train")
    out: dict = {"flags": [], "small": [], "n_inst": [], "heights": [], "lens": [], "max_len": 0, "px": [], "cap": [], "geo": []}
    for s in seeds:
        clip = gen.generate(np.random.default_rng(s), T)
        lab = clip.labels[0]
        out["flags"].append(frame_flags(lab.instances))
        if kind:  # flags of one instance kind only (e.g. the captions added by synth.captions)
            out["cap"].append(frame_flags([i for i in lab.instances if i.kind == kind]))
        vis = [i for i in lab.instances if _visible(i)]
        geo = [line_geometry(i) for i in vis]
        out["small"].append(sum(1 for h, _, _ in geo if h < 20))
        out["n_inst"].append(len(vis))
        out["heights"] += [g[0] for g in geo]
        out["geo"] += [(g[0], g[1], g[2], len(i.text)) for g, i in zip(geo, vis)]
        out["lens"] += [len(i.text) for i in vis]
    return out


def distribution(n: int, workers: int, seed0: int, T: int, kind: str = "", clean: bool = False) -> dict:
    seeds = list(range(seed0, seed0 + n))
    chunks = [seeds[i::workers] for i in range(workers)]
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_work, [(c, T, kind, clean) for c in chunks])
    flags = [f for p in parts for f in p["flags"]]
    res: dict = {"frames": len(flags), "wall_s": round(time.perf_counter() - t0, 1)}
    for k in flags[0]:
        res[k] = round(float(np.mean([f[k] for f in flags])), 4)
    if kind:
        cap = [f for p in parts for f in p["cap"]]
        res[f"only_{kind}"] = {k: round(float(np.mean([f[k] for f in cap])), 4) for k in cap[0]}
    small = [x for p in parts for x in p["small"]]
    res["small_per_frame"] = round(float(np.mean(small)), 3)
    res["inst_per_frame"] = round(float(np.mean([x for p in parts for x in p["n_inst"]])), 3)
    H = np.array([x for p in parts for x in p["heights"]])
    L = np.array([x for p in parts for x in p["lens"]])
    res["h_pct_50_90_99"] = [round(float(v), 1) for v in np.percentile(H, [50, 90, 99])]
    res["len_max"] = int(L.max())
    G = np.array([g for p in parts for g in p["geo"]])  # per instance: h, w, angle, n chars
    dev = np.minimum(G[:, 2], 360 - G[:, 2])
    near90 = ((G[:, 2] >= 60) & (G[:, 2] <= 120)) | ((G[:, 2] >= 240) & (G[:, 2] <= 300))
    res["instance_share"] = {
        "h64": round(float((G[:, 0] >= 64).mean()), 4),
        "h90": round(float((G[:, 0] >= 90).mean()), 4),
        "w640": round(float((G[:, 1] > 640).mean()), 4),
        "len32": round(float((G[:, 3] > 32).mean()), 4),
        "rot_gt15": round(float((dev > 15).mean()), 4),
        "rot90": round(float(near90.mean()), 4),
    }
    return res


def timing(n: int, seed0: int, T: int) -> dict:
    gen = SynthGenerator(SynthConfig(), split="train")
    gen.generate(np.random.default_rng(10**6), T)  # warm-up (fonts, caches)
    ts = []
    for s in range(seed0, seed0 + n):
        t0 = time.perf_counter()
        gen.generate(np.random.default_rng(s), T)
        ts.append(time.perf_counter() - t0)
    return {"n": n, "mean_ms": round(1e3 * float(np.mean(ts)), 1), "median_ms": round(1e3 * float(np.median(ts)), 1)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=400, help="frames for the distribution")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=5000)
    ap.add_argument("--T", type=int, default=1)
    ap.add_argument("--kind", default="", help="also report the frame flags of this instance kind only (e.g. caption)")
    ap.add_argument("--clean", action="store_true", help="no codec / degradation (fast; geometry statistics only)")
    ap.add_argument("--timing", type=int, default=0, help="if >0: only time this many single-process generations")
    ap.add_argument("--json", type=str, default="")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    res = timing(a.timing, a.seed, a.T) if a.timing else distribution(a.n, a.workers, a.seed, a.T, a.kind, a.clean)
    log.info("result: %s", json.dumps(res))
    print(json.dumps(res, indent=1))
    if a.json:
        open(a.json, "w").write(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
