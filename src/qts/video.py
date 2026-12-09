"""Video inference: decode a video (streaming), run the QTS model per frame, write per-frame detections as JSONL.

    python -m qts.video --video clip.mp4 --ckpt runs/qts_s1/best.pt --query "some string" --query "other" \
        --out dets.jsonl --device cpu [--start 205 --end 215] [--stride 1] [--threads 4] [--scales 1.0,0.5] \
        [--input-size auto|native|1280x720]

Output: the prediction JSONL of ``qts.io`` / ``qts.eval.predictions`` (one line per (frame, query)) with extra keys
that ``qts.track`` / ``qts.apply`` use::

    {"image": "f000012", "frame": 12, "pts": 205.4054, "cut": 0.07, "query": "...", "dets": [...], "ms": 851.2}

* ``size``   [width, height] of the SOURCE video: every quad in ``dets`` is in source pixels (``qts.track`` uses it to scale
             its few absolute-pixel constants; ``qts.apply`` draws on the source frames),
* ``frame``  index among the decoded frames of the processed range (0-based, counted from ``--start``),
* ``pts``    presentation time in seconds in the source file (decoded timestamp, never frame / fps: VFR safe),
* ``cut``    shot-cut score of the frame against the previous decoded frame (>= 1.0 means a cut),
* ``ms``     model time of the frame on the first line of the frame, 0.0 on the others (decode excluded).

Network input size (``--input-size``): the deployed network has a fixed input (default box 1280x720) and its run time is
proportional to the pixels, so a larger source (1080p) is first shrunk to the box (aspect kept, INTER_AREA; portrait
sources use the transposed box), the model runs on the shrunk image, and the output quads are multiplied back to
SOURCE pixel coordinates. Sources that already fit are never enlarged. The shrink runs on the decode thread and is timed
as ``resize`` (decode side: not part of the detection budget, but visible in the timing). ``--scales`` is relative to the
network input (the shrunk image), e.g. 1080p with ``--scales 1.0,0.5`` runs 1280x720 and 640x360; with ``native`` it is
relative to the source.

Decoding runs in a background thread (bounded queue) so only the frames in flight are in memory. Per-stage times
(decode, resize, backbone, query head, decode post-processing, query encoding) and the end-to-end fps are logged and
written to ``<out>.timing.json``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import queue
import re
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import av
import cv2
import numpy as np

from qts.io import detection_to_dict
from qts.types import Detection

log = logging.getLogger(__name__)


# ------------------------------------------------------------------------------------------------ input size
NET_BOX = (1280, 720)  # default network input box (landscape); the deployed CoreML graph has this fixed size


@dataclass(frozen=True)
class InputSize:
    """``auto``: shrink-only into the default box; ``native``: no resize; ``box``: shrink-only into an explicit WxH box."""

    mode: str = "auto"
    box: tuple[int, int] = NET_BOX

    def __str__(self) -> str:
        return self.mode if self.mode != "box" else f"{self.box[0]}x{self.box[1]}"


def parse_input_size(spec: str | InputSize | None) -> InputSize:
    """``auto`` | ``native`` | ``WxH`` (e.g. ``960x544``) -> InputSize."""
    if isinstance(spec, InputSize):
        return spec
    t = (spec or "auto").strip().lower()
    if t in ("auto", "native"):
        return InputSize(t)
    m = re.fullmatch(r"(\d+)\s*[x*]\s*(\d+)", t)
    if not m or int(m.group(1)) < 8 or int(m.group(2)) < 8:
        raise ValueError(f"input size must be auto, native or WxH (e.g. 1280x720), got {spec!r}")
    return InputSize("box", (int(m.group(1)), int(m.group(2))))


def plan_resize(width: int, height: int, spec: str | InputSize | None = "auto") -> tuple[int, int]:
    """Size (w, h) of the image the network sees for a ``width`` x ``height`` source.

    Shrink only: a source that fits the box in both dimensions is returned unchanged (a 640x270 clip is not enlarged).
    Otherwise the aspect is kept and the size is ``round(src * s)`` with ``s = min(bw / w, bh / h)``; a portrait source
    (h > w) uses the transposed box. The exact factors ``new / src`` per axis are what ``scale_back`` divides by."""
    sz = parse_input_size(spec)
    if sz.mode == "native":
        return width, height
    bw, bh = sz.box
    if height > width and bw > bh:
        bw, bh = bh, bw
    if width <= bw and height <= bh:
        return width, height
    s = min(bw / width, bh / height)
    return max(int(round(width * s)), 8), max(int(round(height * s)), 8)


def scale_back(dets: list[list[Detection]], sx: float, sy: float) -> list[list[Detection]]:
    """Map detections from the network-input image to source pixels (``x_src = x_net / sx``). Identity for (1, 1)."""
    if sx == 1.0 and sy == 1.0:
        return dets
    k = np.array([sx, sy], np.float32)
    return [[dataclasses.replace(d, quad=(np.asarray(d.quad, np.float32) / k).astype(np.float32)) for d in ds] for ds in dets]


# ------------------------------------------------------------------------------------------------ decoding
@dataclass
class VideoInfo:
    width: int
    height: int
    avg_fps: float
    time_base: float
    duration: float
    has_audio: bool


def probe(path: str | Path) -> VideoInfo:
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate) if s.average_rate else 0.0
        dur = float(c.duration / av.time_base) if c.duration else (float(s.duration * s.time_base) if s.duration else 0.0)
        return VideoInfo(s.codec_context.width, s.codec_context.height, fps, float(s.time_base), dur, len(c.streams.audio) > 0)


def list_frame_times(path: str | Path, start: float = 0.0, end: float | None = None) -> np.ndarray:
    """Presentation times (s) of every video frame in ``[start, end)``: demux only (no decoding), sorted."""
    ts: list[float] = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        if start > 0:
            c.seek(int(max(start - 2.0, 0) / s.time_base), stream=s, backward=True, any_frame=False)
        for pkt in c.demux(s):
            if pkt.pts is None:
                continue
            t = float(pkt.pts * s.time_base)
            if t < start - 1e-6:
                continue
            if end is not None and t >= end - 1e-6:
                if t > end + 2.0:
                    break
                continue
            ts.append(t)
    return np.array(sorted(ts), dtype=np.float64)


def _hist_dist(a: np.ndarray, b: np.ndarray) -> float:
    ha = np.bincount((a.ravel() >> 3), minlength=32).astype(np.float64)
    hb = np.bincount((b.ravel() >> 3), minlength=32).astype(np.float64)
    return float(0.5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum())


class CutDetector:
    """Shot-cut score from 64x36 grey thumbnails: ``min(hist_L1 / 0.35, mean_abs_diff / 0.12)`` (cut when >= 1).

    A cut changes both the grey-level histogram and the pixels; camera pans / flashes change only one of them."""

    def __init__(self, hist_thr: float = 0.35, mad_thr: float = 0.12) -> None:
        self.hist_thr, self.mad_thr = hist_thr, mad_thr
        self.prev: np.ndarray | None = None

    def score(self, frame: av.VideoFrame) -> float:
        g = frame.reformat(width=64, height=36, format="gray").to_ndarray()
        s = 0.0
        if self.prev is not None:
            mad = float(np.abs(g.astype(np.int16) - self.prev.astype(np.int16)).mean()) / 255.0
            s = min(_hist_dist(g, self.prev) / self.hist_thr, mad / self.mad_thr)
        self.prev = g
        return s


@dataclass
class Decoded:
    index: int  # 0-based among the frames of the range
    pts: float  # seconds in the source
    rgb: np.ndarray  # (h, w, 3) uint8, the network-input image (the source frame, or shrunk when ``net_size`` is given)
    cut: float  # max cut score since the previously delivered frame
    decode_ms: float  # decode (+ colour conversion + cut score) time of this frame, including skipped frames before it
    resize_ms: float = 0.0  # time of the shrink to the network input (0.0 when the frame is not resized)
    src_size: tuple[int, int] = (0, 0)  # (width, height) of the source frame


def iter_frames(
    path: str | Path, start: float = 0.0, end: float | None = None, stride: int = 1, net_size: tuple[int, int] | None = None
) -> Iterator[Decoded]:
    """Stream frames of ``[start, end)`` in presentation order; every ``stride``-th is delivered.

    ``net_size`` (w, h): shrink every delivered frame to this size (cv2 INTER_AREA, timed in ``resize_ms``); None or the
    source size = deliver the source frame untouched."""
    c = av.open(str(path))
    try:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        s.codec_context.thread_count = 1
        if start > 0:
            c.seek(int(start / s.time_base), stream=s, backward=True, any_frame=False)
        cd = CutDetector()
        idx = 0
        t_acc = 0.0
        cut_acc = 0.0
        t0 = time.perf_counter()
        fps = float(s.average_rate or s.guessed_rate or 0) or 30.0
        last_pts: float | None = None
        n_no_pts = 0
        for fr in c.decode(s):
            if fr.pts is not None:
                pts = float(fr.pts * s.time_base)
            else:  # no timestamp in the stream: continue from the previous frame at the nominal frame rate
                pts = (last_pts + 1.0 / fps) if last_pts is not None else float(start)
                n_no_pts += 1
                if n_no_pts == 1:
                    log.warning("%s: frame without a timestamp, extrapolating at %.3f fps", path, fps)
            last_pts = pts
            if pts < start - 1e-6:
                continue
            if end is not None and pts >= end - 1e-6:
                break
            cut_acc = max(cut_acc, cd.score(fr))
            if idx % stride == 0:
                rgb = fr.to_ndarray(format="rgb24")
                t_acc += (time.perf_counter() - t0) * 1e3
                src = (rgb.shape[1], rgb.shape[0])
                r_ms = 0.0
                if net_size is not None and tuple(net_size) != src:
                    tr = time.perf_counter()
                    rgb = cv2.resize(rgb, tuple(net_size), interpolation=cv2.INTER_AREA)
                    r_ms = (time.perf_counter() - tr) * 1e3
                yield Decoded(idx, pts, rgb, cut_acc, t_acc, r_ms, src)
                t_acc, cut_acc = 0.0, 0.0
                t0 = time.perf_counter()
            else:
                t_acc += (time.perf_counter() - t0) * 1e3
                t0 = time.perf_counter()
            idx += 1
    finally:
        c.close()


class _Prefetch:
    """Run a frame iterator in a thread behind a bounded queue (decode overlaps inference)."""

    def __init__(self, it: Iterator[Decoded], depth: int = 6) -> None:
        self.q: queue.Queue[Any] = queue.Queue(maxsize=depth)
        self.err: BaseException | None = None
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, args=(it,), daemon=True)
        self.th.start()

    def _run(self, it: Iterator[Decoded]) -> None:
        try:
            for d in it:
                while not self.stop.is_set():
                    try:
                        self.q.put(d, timeout=0.5)
                        break
                    except queue.Full:
                        continue
                if self.stop.is_set():
                    return
        except BaseException as e:  # noqa: BLE001 - re-raised in the consumer
            self.err = e
        finally:
            while not self.stop.is_set():
                try:
                    self.q.put(None, timeout=0.5)
                    return
                except queue.Full:
                    continue

    def __iter__(self) -> Iterator[Decoded]:
        while True:
            d = self.q.get()
            if d is None:
                if self.err is not None:
                    raise self.err
                return
            yield d

    def close(self) -> None:
        self.stop.set()


# ------------------------------------------------------------------------------------------------ inference
class FramePredictor(Protocol):
    def predict(self, image: np.ndarray, queries: Sequence[str]) -> tuple[list[list[Detection]], dict[str, float]]: ...


class StagedPredictor:
    """Wraps ``qts.infer.Predictor`` and reports its stages separately.

    ``Predictor.predict`` lumps alignment + aggregator + decoding into ``per_query``; ``Predictor.infer_scales`` keeps
    the model heads (``query_head``) and the connected-component decoding (``post``) apart. With several scales the
    backbone / head / post times are the sums over the scales and ``merge`` is the cross-scale merge.
    Returned timing (ms): backbone (resize + upload + image encoder), query_enc (new query strings only), query_head,
    post, plus merge when more than one scale is used."""

    def __init__(self, predictor: Any) -> None:
        self.p = predictor

    def predict(self, image: np.ndarray, queries: Sequence[str]) -> tuple[list[list[Detection]], dict[str, float]]:
        p = self.p
        raw, tm = p.infer_scales(image, queries)
        out = {k: float(tm[k]) for k in ("backbone", "query_enc", "query_head", "post")}
        t0 = time.perf_counter()
        results = p.merge_raw(raw, p.scales)
        if len(p.scales) > 1:
            out["merge"] = (time.perf_counter() - t0) * 1e3
        return results, out


@dataclass
class StageStats:
    sums: dict[str, float] = field(default_factory=dict)
    frame_ms: list[float] = field(default_factory=list)
    n: int = 0

    def add(self, **ms: float) -> None:
        for k, v in ms.items():
            self.sums[k] = self.sums.get(k, 0.0) + v

    def means(self) -> dict[str, float]:
        return {k: v / max(self.n, 1) for k, v in self.sums.items()}


def run_video(
    predictor: FramePredictor,
    video: str | Path,
    queries: Sequence[str],
    out_path: str | Path,
    start: float = 0.0,
    end: float | None = None,
    stride: int = 1,
    prefetch: int = 6,
    log_every: int = 25,
    input_size: str | InputSize = "auto",
) -> dict[str, Any]:
    """Decode -> (shrink) -> predict -> map back -> write, one frame at a time. Returns the timing summary.

    ``input_size``: see ``plan_resize``. Quads in the output are always in source-video pixels."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queries = list(dict.fromkeys(queries))
    stats = StageStats()
    info = probe(video)
    log.info("video %s: %dx%d avg %.3f fps, %.1f s; range [%.2f, %s) stride %d; %d queries", video, info.width, info.height, info.avg_fps, info.duration, start, end, stride, len(queries))
    insz = parse_input_size(input_size)
    net_w, net_h = plan_resize(info.width, info.height, insz)
    sx, sy = net_w / info.width, net_h / info.height
    log.info(
        "input size %s: source %dx%d -> network input %dx%d (scale x %.5f, y %.5f)%s; quads are written in source pixels",
        insz, info.width, info.height, net_w, net_h, sx, sy, "" if (net_w, net_h) != (info.width, info.height) else " [no resize]",
    )
    pf = _Prefetch(iter_frames(video, start, end, stride, (net_w, net_h)), prefetch)
    t_wall0 = time.perf_counter()
    t_wait = 0.0
    n_lines = 0
    last_pts = None
    try:
        with out_path.open("w", encoding="utf-8") as f:
            it = iter(pf)
            while True:
                tw = time.perf_counter()
                try:
                    d = next(it)
                except StopIteration:
                    break
                t_wait += time.perf_counter() - tw
                dets, tm = predictor.predict(d.rgb, queries)
                dets = scale_back(dets, d.rgb.shape[1] / d.src_size[0], d.rgb.shape[0] / d.src_size[1])  # exact per-frame factors
                t_model = sum(v for k, v in tm.items() if k != "per_query" and isinstance(v, (int, float)))
                if "per_query" in tm:  # plain qts.infer.Predictor timing
                    t_model += float(sum(tm["per_query"]))
                tw2 = time.perf_counter()
                for i, (q, ds) in enumerate(zip(queries, dets)):
                    line = {
                        "image": f"f{d.index:06d}",
                        "frame": d.index,
                        "pts": round(d.pts, 6),
                        "cut": round(d.cut, 3),
                        "size": [d.src_size[0], d.src_size[1]],
                        "query": q,
                        "dets": [detection_to_dict(x) for x in ds],
                        "ms": round(t_model if i == 0 else 0.0, 3),
                    }
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                    n_lines += 1
                f.flush()
                t_write = (time.perf_counter() - tw2) * 1e3
                stats.n += 1
                stats.add(decode=d.decode_ms, resize=d.resize_ms, write=t_write, **{k: v for k, v in tm.items() if isinstance(v, (int, float))})
                stats.frame_ms.append(t_model)
                last_pts = d.pts
                if stats.n % log_every == 0:
                    el = time.perf_counter() - t_wall0
                    log.info("frame %d (pts %.2f s): %.2f fps so far, last frame %.0f ms (%s)", stats.n, d.pts, stats.n / el, t_model, ", ".join(f"{k} {v:.0f}" for k, v in tm.items() if isinstance(v, (int, float))))
    finally:
        pf.close()
    wall = time.perf_counter() - t_wall0
    means = stats.means()
    summary = {
        "frames": stats.n,
        "lines": n_lines,
        "queries": len(queries),
        "wall_s": round(wall, 3),
        "e2e_fps": round(stats.n / wall, 3) if wall > 0 else None,
        "decode_wait_s": round(t_wait, 3),
        "ms_mean": {k: round(v, 3) for k, v in means.items()},
        "ms_frame_model_p95": round(float(np.percentile(stats.frame_ms, 95)), 3) if stats.frame_ms else None,
        "last_pts": last_pts,
        "video": str(video),
        "range": [start, end],
        "stride": stride,
        "input_size": str(insz),
        "source_size": [info.width, info.height],
        "net_input_size": [net_w, net_h],
        "scale_xy": [round(sx, 6), round(sy, 6)],
    }
    log.info("done: %d frames in %.1f s = %.2f fps end-to-end | mean ms/frame: %s", stats.n, wall, summary["e2e_fps"] or 0.0, ", ".join(f"{k} {v:.1f}" for k, v in summary["ms_mean"].items()))
    Path(str(out_path) + ".timing.json").write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def load_queries(args: argparse.Namespace) -> list[str]:
    qs = list(args.query or [])
    if args.queries_file:
        text = Path(args.queries_file).read_text(encoding="utf-8")
        try:
            v = json.loads(text)
            qs += [str(x) for x in v] if isinstance(v, list) else []
        except json.JSONDecodeError:
            qs += [ln for ln in text.splitlines() if ln.strip()]
    if not qs:
        raise SystemExit("no query: use --query STR (repeatable) or --queries-file")
    return qs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--query", action="append", help="query string (repeatable)")
    ap.add_argument("--queries-file", help="JSON list or one query per line")
    ap.add_argument("--out", required=True, help="detections JSONL")
    ap.add_argument("--device", default="cpu", help="cpu (default: the GPU may be busy training) | cuda")
    ap.add_argument("--threads", type=int, default=4, help="torch intra-op threads on CPU")
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--end", type=float, default=None, help="seconds (exclusive)")
    ap.add_argument("--stride", type=int, default=1, help="run the model on every N-th frame (qts.track interpolates the rest)")
    ap.add_argument(
        "--input-size", default="auto", metavar="auto|native|WxH",
        help="size of the image the network sees. auto (default): shrink the frame into 1280x720 (aspect kept, portrait uses 720x1280; "
        "a source that already fits is never enlarged), so 1080p runs at 1280x720. native: run on the source frame as is. "
        "WxH: shrink into that box instead (e.g. 960x544). Output quads are always in source-video pixels. The shrink is timed as "
        "'resize' (decode side)",
    )
    ap.add_argument(
        "--scales", default="1.0",
        help="comma-separated input scales, e.g. 1.0,0.5 (detections of all scales are merged). Relative to the NETWORK INPUT chosen by "
        "--input-size, not to the source: on 1080p with auto, 0.5 means 640x360; with native it means 960x540",
    )
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--bin-thr", type=float, default=None)
    ap.add_argument("--min-score", type=float, default=None)
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr)
    import torch

    from qts.infer import Predictor
    from qts.model.decode import DecodeConfig

    torch.set_num_threads(max(a.threads, 1))
    dc = DecodeConfig()
    if a.bin_thr is not None:
        dc.bin_thr = a.bin_thr
    if a.min_score is not None:
        dc.min_score = a.min_score
    pred = Predictor.from_checkpoint(a.ckpt, device=a.device, use_ema=not a.no_ema, amp=not a.no_amp, decode=dc, scales=a.scales)
    log.info("scales %s", pred.scales)
    run_video(StagedPredictor(pred), a.video, load_queries(a), a.out, a.start, a.end, a.stride, input_size=a.input_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
