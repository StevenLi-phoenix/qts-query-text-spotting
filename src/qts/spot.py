"""Find query strings in time windows of a video and return the final per-frame polygons: one command, one file.

    python -m qts.spot --video in.mp4 --ckpt final.pt --queries-file q.json --window 120:150 --window 300:330 \
        --out spot.jsonl [--backend auto|coreml|torch] [--device mps|cpu|cuda] [--stride 1] [--set tracker.high_score=0.4]

For each window: detection (``qts.video.run_video``) -> tracking + gap filling + smoothing + head/tail extension + masking
margins (``qts.apply.build_traces``, the same code ``qts.apply mask`` renders from). This is the contract other programs
(e.g. a masking step) consume; ``qts.video`` / ``qts.apply`` stay the tools for people.

Backends: ``coreml`` runs the whole query list as one Core ML graph on the Neural Engine (``qts.coreml_runtime``; macOS,
needs coremltools; the graph is built on first use of a query list and cached); ``torch`` runs ``qts.infer.Predictor`` on
``--device``. ``auto`` = coreml when available and the frames fit the graph, else torch (MPS when available, else CPU).
If the Core ML graph cannot be built or loaded, auto falls back to torch and records why in the header.

Output, JSONL, schema ``qts.spot/1`` (additive changes only; consumers must ignore unknown keys):

* line 1, header: ``{"schema": "qts.spot/1", "video", "size": [w, h], "start_time": s, "queries": [...], "backend",
  "device", "ckpt", "ckpt_sha256", "ckpt_step", "stride", "fallback": null | reason, "windows": [{"start", "end", "frames",
  "first_pts", "last_pts", "dt", "detect": {timing summary}, "tracks"}], "elapsed_s"}``
* then one line per frame that carries at least one polygon: ``{"w": window index, "frame": index in the window,
  "pts": seconds, "items": [{"track_id", "query", "quad": [[x, y] x 4], "score", "kind"}]}``

``pts`` is the presentation time in the source file; ``start_time`` is the container start time, so the time ffmpeg's
filters see (``t``) is ``pts - start_time``. Quads are source pixels, reading order TL, TR, BR, BL, margins included.
Track ids are unique within a window. Frames of a window without a line have no polygon.
"""

from __future__ import annotations

import argparse
import json
import logging
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import av
import numpy as np

log = logging.getLogger(__name__)

SCHEMA = "qts.spot/1"


def parse_window(text: str) -> tuple[float, float]:
    a, b = text.split(":", 1)
    start, end = float(a), float(b)
    if not (0 <= start < end):
        raise argparse.ArgumentTypeError(f"bad window {text!r}: need 0 <= start < end")
    return start, end


def container_start_time(video: str | Path) -> float:
    with av.open(str(video)) as c:
        return float(c.start_time / av.time_base) if c.start_time is not None else 0.0


def default_torch_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_predictor(a: argparse.Namespace, queries: list[str], width: int, height: int) -> tuple[Any, dict[str, Any]]:
    """(FramePredictor, header fields): Core ML when asked / available, else PyTorch."""
    from qts.model.decode import DecodeConfig
    from qts.video import StagedPredictor, parse_input_size, plan_resize

    dc = DecodeConfig()
    if a.min_score is not None:
        dc.min_score = a.min_score
    if a.bin_thr is not None:
        dc.bin_thr = a.bin_thr
    fallback = None
    if a.backend in ("auto", "coreml"):
        try:
            if platform.system() != "Darwin":
                raise RuntimeError("Core ML needs macOS")
            from qts.coreml_runtime import CoreMLPredictor, file_sha256

            pred = CoreMLPredictor.open(a.ckpt, queries, cache_dir=a.coreml_cache, decode=dc, compute_units=a.compute_units, ckpt_sha=a.ckpt_sha256)
            net_w, net_h = plan_resize(width, height, parse_input_size(a.input_size))
            if not pred.fits(net_w, net_h):
                raise RuntimeError(f"network input {net_w}x{net_h} does not fit the {pred.size[0]}x{pred.size[1]} graph")
            if a.check:
                chk = pred.check_reference()
                if chk["match_max_abs"] > 0.05 * max(chk["match_range"], 1.0):
                    raise RuntimeError(f"Core ML graph disagrees with PyTorch on its reference: {chk}")
            return pred, {"backend": "coreml", "device": a.compute_units, "coreml_graph": pred.dir.name, "coreml_load_s": round(pred.load_s, 2)}
        except Exception as e:  # noqa: BLE001 - any Core ML problem: fall back (auto) or fail (coreml)
            if a.backend == "coreml":
                raise
            fallback = f"{type(e).__name__}: {e}"[:500]
            log.warning("Core ML backend unavailable, falling back to PyTorch: %s", fallback)
    from qts.infer import Predictor

    device = a.device or default_torch_device()
    pred = Predictor.from_checkpoint(a.ckpt, device=device, amp=device == "cuda", decode=dc)
    return StagedPredictor(pred), {"backend": "torch", "device": device, "fallback": fallback}


def run(a: argparse.Namespace) -> dict[str, Any]:
    from qts.apply import build_traces, configs_from_args, traces_to_frames
    from qts.coreml_runtime import file_sha256
    from qts.video import load_queries, probe, run_video

    t0 = time.perf_counter()
    queries = list(dict.fromkeys(load_queries(a)))
    info = probe(a.video)
    windows = a.window or [(0.0, info.duration)]
    a.ckpt_sha256 = a.ckpt_sha256 or file_sha256(a.ckpt)
    predictor, backend = make_predictor(a, queries, info.width, info.height)
    tcfg, pcfg = configs_from_args(a.set)
    header: dict[str, Any] = {
        "schema": SCHEMA, "video": str(a.video), "size": [info.width, info.height], "start_time": container_start_time(a.video),
        "queries": queries, "ckpt": str(a.ckpt), "ckpt_sha256": a.ckpt_sha256, "stride": a.stride, "fallback": None, **backend, "windows": [],
    }
    body: list[str] = []
    with tempfile.TemporaryDirectory(prefix="qts-spot-") as td:
        for wi, (start, end) in enumerate(windows):
            dets = Path(td) / f"w{wi}.jsonl"
            summary = run_video(predictor, a.video, queries, dets, start, end, a.stride, input_size=a.input_size)
            traces, clock = build_traces(dets, Path(a.video), start, end, None, queries, tcfg, None if a.no_post else pcfg)
            per = traces_to_frames(traces, clock.n)
            n_lines = 0
            for j, items in enumerate(per):
                if not items:
                    continue
                body.append(json.dumps({"w": wi, "frame": j, "pts": round(float(clock.t[j]), 6), "items": [
                    {"track_id": tc.id, "query": tc.query, "quad": np.round(qd, 2).tolist(), "score": round(float(s), 4), "kind": k}
                    for tc, qd, s, k in items]}, ensure_ascii=False))
                n_lines += 1
            dt = float(np.median(np.diff(clock.t))) if clock.n > 1 else 0.0
            header["windows"].append({
                "start": start, "end": end, "frames": int(clock.n), "frames_with_polygons": n_lines,
                "first_pts": float(clock.t[0]) if clock.n else None, "last_pts": float(clock.t[-1]) if clock.n else None,
                "dt": round(dt, 6), "tracks": len(traces), "detect": summary,
            })
            log.info("window %d [%.2f, %.2f): %d frames, %d tracks, %d frames with polygons, %.1f fps", wi, start, end, clock.n, len(traces), n_lines, summary.get("e2e_fps") or 0.0)
    header["elapsed_s"] = round(time.perf_counter() - t0, 3)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".partial")
    tmp.write_text("\n".join([json.dumps(header, ensure_ascii=False), *body]) + "\n", encoding="utf-8")
    tmp.replace(out)
    log.info("wrote %s: backend %s (%s), %d windows, %.1f s", out, header["backend"], header["device"], len(windows), header["elapsed_s"])
    return header


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ckpt-sha256", default=None, help="skip hashing the checkpoint (cache key of the Core ML graph)")
    ap.add_argument("--query", action="append", help="query string (repeatable)")
    ap.add_argument("--queries-file", help="JSON list or one query per line")
    ap.add_argument("--window", action="append", type=parse_window, metavar="START:END", help="seconds, repeatable (default: whole video)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--backend", choices=["auto", "coreml", "torch"], default="auto")
    ap.add_argument("--device", default=None, help="torch backend: cuda | mps | cpu (default: the best available)")
    ap.add_argument("--compute-units", default="CPU_AND_NE", help="coreml backend: CPU_AND_NE | ALL | CPU_AND_GPU | CPU_ONLY")
    ap.add_argument("--coreml-cache", default=None, help="directory of the cached Core ML graphs (default $QTS_COREML_CACHE or ~/.cache/qts-coreml)")
    ap.add_argument("--check", action="store_true", help="coreml: compare the graph with PyTorch on its export reference before running")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--input-size", default="auto")
    ap.add_argument("--min-score", type=float, default=None)
    ap.add_argument("--bin-thr", type=float, default=None)
    ap.add_argument("--set", action="append", default=[], metavar="GROUP.FIELD=VALUE", help="tracker.* / post.* overrides")
    ap.add_argument("--no-post", action="store_true", help="track only: no interpolation / smoothing / extension / margin")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    run(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
