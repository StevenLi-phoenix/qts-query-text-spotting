"""Video inference: decode a video (streaming), run the QTS model per frame, write per-frame detections as JSONL.

    python -m qts.video --video clip.mp4 --ckpt runs/qts_s1/best.pt --query "some string" --query "other" \
        --out dets.jsonl --device cpu [--start 205 --end 215] [--stride 1] [--threads 4]

Output: the prediction JSONL of ``qts.io`` / ``qts.eval.predictions`` (one line per (frame, query)) with extra keys
that ``qts.track`` / ``qts.apply`` use::

    {"image": "f000012", "frame": 12, "pts": 205.4054, "cut": 0.07, "query": "...", "dets": [...], "ms": 851.2}

* ``frame``  index among the decoded frames of the processed range (0-based, counted from ``--start``),
* ``pts``    presentation time in seconds in the source file (decoded timestamp, never frame / fps: VFR safe),
* ``cut``    shot-cut score of the frame against the previous decoded frame (>= 1.0 means a cut),
* ``ms``     model time of the frame on the first line of the frame, 0.0 on the others (decode excluded).

Decoding runs in a background thread (bounded queue) so only the frames in flight are in memory. Per-stage times
(decode, backbone, query head, decode post-processing, query encoding) and the end-to-end fps are logged and written
to ``<out>.timing.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import queue
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import av
import numpy as np

from qts.io import detection_to_dict
from qts.types import Detection

log = logging.getLogger(__name__)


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
    rgb: np.ndarray  # (H, W, 3) uint8
    cut: float  # max cut score since the previously delivered frame
    decode_ms: float  # decode (+ colour conversion + cut score) time of this frame, including skipped frames before it


def iter_frames(path: str | Path, start: float = 0.0, end: float | None = None, stride: int = 1) -> Iterator[Decoded]:
    """Stream frames of ``[start, end)`` in presentation order; every ``stride``-th is delivered."""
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
        for fr in c.decode(s):
            pts = float(fr.pts * s.time_base) if fr.pts is not None else float("nan")
            if pts < start - 1e-6:
                continue
            if end is not None and pts >= end - 1e-6:
                break
            cut_acc = max(cut_acc, cd.score(fr))
            if idx % stride == 0:
                rgb = fr.to_ndarray(format="rgb24")
                t_acc += (time.perf_counter() - t0) * 1e3
                yield Decoded(idx, pts, rgb, cut_acc, t_acc)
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
    """Wraps ``qts.infer.Predictor`` and reports the four stages separately.

    ``Predictor.predict`` lumps alignment + aggregator + decoding into ``per_query``; here the same calls are made
    with a timer between the model heads (``query_head``) and the connected-component decoding (``post``).
    Returned timing (ms): backbone (upload + image encoder), query_enc (new query strings only), query_head, post."""

    def __init__(self, predictor: Any) -> None:
        self.p = predictor

    def predict(self, image: np.ndarray, queries: Sequence[str]) -> tuple[list[list[Detection]], dict[str, float]]:
        import torch

        from qts.data.dataset import pad_to_multiple
        from qts.data.glyphs import clip_query
        from qts.model.decode import decode_batch

        p = self.p
        sync = (lambda: torch.cuda.synchronize(p.device)) if p.device.type == "cuda" else (lambda: None)
        with torch.inference_mode():
            texts = [clip_query(q, p.max_len) for q in queries]
            t0 = time.perf_counter()
            x = torch.from_numpy(pad_to_multiple(image)).to(p.device, non_blocking=True).permute(2, 0, 1)[None]
            if p.device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast(p.device.type, dtype=torch.float16, enabled=p.amp):
                feats = p.model.encode_image(x)
            sync()
            t_backbone = (time.perf_counter() - t0) * 1e3
            results: list[list[Detection]] = [[] for _ in texts]
            t_qenc = t_head = t_post = 0.0
            valid = [i for i, t in enumerate(texts) if len(t) > 0]
            for c0 in range(0, len(valid), p.query_chunk):
                ids = valid[c0 : c0 + p.query_chunk]
                ta = time.perf_counter()
                qenc = p._query_batch([texts[i] for i in ids])
                sync()
                tb = time.perf_counter()
                with torch.autocast(p.device.type, dtype=torch.float16, enabled=p.amp):
                    out = p.model.match(feats, qenc)
                match = out["match"][0].float().cpu().numpy()
                geo = out["geo"][0].float().cpu().numpy()
                tc = time.perf_counter()
                dets = decode_batch(match, geo, p.decode_cfg)
                td = time.perf_counter()
                for i, d in zip(ids, dets):
                    results[i] = d
                t_qenc += (tb - ta) * 1e3
                t_head += (tc - tb) * 1e3
                t_post += (td - tc) * 1e3
        return results, {"backbone": t_backbone, "query_enc": t_qenc, "query_head": t_head, "post": t_post}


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
) -> dict[str, Any]:
    """Decode -> predict -> write, one frame at a time. Returns the timing summary."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    queries = list(dict.fromkeys(queries))
    stats = StageStats()
    info = probe(video)
    log.info("video %s: %dx%d avg %.3f fps, %.1f s; range [%.2f, %s) stride %d; %d queries", video, info.width, info.height, info.avg_fps, info.duration, start, end, stride, len(queries))
    pf = _Prefetch(iter_frames(video, start, end, stride), prefetch)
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
                        "query": q,
                        "dets": [detection_to_dict(x) for x in ds],
                        "ms": round(t_model if i == 0 else 0.0, 3),
                    }
                    f.write(json.dumps(line, ensure_ascii=False) + "\n")
                    n_lines += 1
                f.flush()
                t_write = (time.perf_counter() - tw2) * 1e3
                stats.n += 1
                stats.add(decode=d.decode_ms, write=t_write, **{k: v for k, v in tm.items() if isinstance(v, (int, float))})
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
    pred = Predictor.from_checkpoint(a.ckpt, device=a.device, use_ema=not a.no_ema, amp=not a.no_amp, decode=dc)
    run_video(StagedPredictor(pred), a.video, load_queries(a), a.out, a.start, a.end, a.stride)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
