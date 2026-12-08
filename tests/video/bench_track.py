"""Before/after numbers for the tracker + post-processing on synthetic trajectories.

    python tests/video/bench_track.py [--seeds 5] [--vfr] [--only throw,cross]

Prints one table per variant (post-processing steps switched on one by one) averaged over scenarios x seeds.
"""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synth_tracks import Metrics, NoiseCfg, Scenario, all_scenarios, corrupt, evaluate  # noqa: E402

from qts.track import PostConfig, TrackerConfig, postprocess, run_tracker, traces_to_frames  # noqa: E402

log = logging.getLogger("bench")


def run_pipeline(sc: Scenario, dets, tcfg: TrackerConfig, pcfg: PostConfig | None):
    frames = [(i, float(sc.clock.t[i]), bool(sc.clock.cut[i]), {"q": dets[i]}) for i in range(sc.n)]
    tracks = run_tracker(frames, tcfg)
    off = PostConfig(suppress=False, fill=False, smooth=False, head_extend=0, tail_extend=0, margin_h=0, margin_w=0, margin_px=0, margin_motion=0)
    traces = postprocess(tracks, sc.clock, pcfg or off)
    per = traces_to_frames(traces, sc.n)
    return [[(tc.id, q, s) for tc, q, s, _k in fr] for fr in per]


def variants(margin: bool = True) -> dict[str, PostConfig | None]:
    off = dict(suppress=False, fill=False, smooth=False, head_extend=0, tail_extend=0, margin_h=0.0, margin_w=0.0, margin_px=0.0, margin_motion=0.0)
    v: dict[str, PostConfig | None] = {"A tracker only": PostConfig(**off)}
    cur = dict(off)
    for name, upd in [
        ("B +suppress", dict(suppress=True)),
        ("C +fill gaps", dict(fill=True)),
        ("D +smooth", dict(smooth=True, smooth_h_max=7.0)),
        ("E +extend", dict(head_extend=2, tail_extend=2)),
        ("F +margin", dict(margin_h=0.10, margin_w=0.10, margin_px=1.0, margin_motion=0.5, margin_motion_cap=0.3)),
    ]:
        cur.update(upd)
        v[name] = PostConfig(**cur)
    return v


def bench(variants_: dict[str, PostConfig | None], tcfg: TrackerConfig, scenarios: list[Scenario], nz: NoiseCfg, seeds: int) -> dict[str, dict[str, Metrics]]:
    res: dict[str, dict[str, list[Metrics]]] = {v: {} for v in variants_}
    for sc in scenarios:
        for s in range(seeds):
            dets = corrupt(sc, dataclasses.replace(nz, seed=nz.seed + s))
            for vn, pc in variants_.items():
                res[vn].setdefault(sc.name, []).append(evaluate(sc, run_pipeline(sc, dets, tcfg, pc)))
    out: dict[str, dict[str, Metrics]] = {}
    for vn, d in res.items():
        out[vn] = {}
        for sn, ms in d.items():
            out[vn][sn] = Metrics(**{f.name: float(np.nanmean([getattr(m, f.name) for m in ms])) for f in dataclasses.fields(Metrics)})  # type: ignore[arg-type]
    return out


def table(res: dict[str, dict[str, Metrics]], scen: str | None = None) -> str:
    cols = ["idf1", "idsw", "n_pred_tracks", "coverage", "full_cover", "corner_err", "corner_p90", "lag", "fp_frames", "over", "jitter"]
    head = f"{'variant':16s}" + "".join(f"{c:>13s}" for c in cols)
    rows = [head]
    for vn, d in res.items():
        if scen is None:
            vals = {c: float(np.nanmean([getattr(m, c) for m in d.values()])) for c in cols}
        else:
            vals = {c: getattr(d[scen], c) for c in cols}
        rows.append(f"{vn:16s}" + "".join(f"{vals[c]:13.3f}" for c in cols))
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--vfr", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--per-scenario", action="store_true")
    ap.add_argument("--sigma", type=float, default=0.06)
    ap.add_argument("--p-miss", type=float, default=0.04)
    ap.add_argument("--fp", type=float, default=0.08)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    scs = all_scenarios(a.vfr)
    if a.only:
        keep = set(a.only.split(","))
        scs = [s for s in scs if s.name in keep]
    nz = NoiseCfg(sigma_h=a.sigma, p_miss=a.p_miss, fp_rate=a.fp)
    res = bench(variants(), TrackerConfig(), scs, nz, a.seeds)
    print(f"== mean over scenarios {[s.name for s in scs]} x {a.seeds} seeds, noise {nz}")
    print(table(res))
    if a.per_scenario:
        for s in scs:
            print(f"\n-- {s.name}")
            print(table(res, s.name))


if __name__ == "__main__":
    main()
