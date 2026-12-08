"""Streaming decode / per-frame JSONL / timing, with a fake predictor (no model, no GPU)."""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest

from qts.types import Detection
from qts.video import CutDetector, iter_frames, list_frame_times, probe, run_video

pytestmark = pytest.mark.unit


def make_video(path: Path, n: int = 40, vfr: bool = False, cut_at: int | None = 20, audio: bool = True) -> list[float]:
    """Small test video: a bright square moving right on dark noise (a different scene after ``cut_at``)."""
    rng = np.random.default_rng(0)
    tb = Fraction(1, 1000)
    t = np.cumsum(np.r_[0, rng.uniform(0.7, 1.4, n - 1) / 25]) if vfr else np.arange(n) / 25
    ticks = [int(round(x * 1000)) for x in t]
    silent = path.with_suffix(".silent.mp4")
    c = av.open(str(silent), "w")
    s = c.add_stream("libx264", rate=25)
    s.width, s.height, s.pix_fmt = 160, 96, "yuv420p"
    s.codec_context.time_base = tb
    s.options = {"crf": "12", "preset": "ultrafast", "bf": "0"}
    for i in range(n):
        bg = 20 if cut_at is None or i < cut_at else 200
        img = np.full((96, 160, 3), bg, np.uint8)
        x = 5 + 3 * i
        img[30:50, x : x + 20] = (255, 255, 255) if bg == 20 else (0, 0, 0)
        f = av.VideoFrame.from_ndarray(img, format="rgb24")
        f.pts, f.time_base = ticks[i], tb
        for p in s.encode(f):
            c.mux(p)
    for p in s.encode(None):
        c.mux(p)
    c.close()
    if audio:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent), "-f", "lavfi", "-i", f"sine=frequency=440:duration={t[-1] + 0.1}", "-c:v", "copy", "-c:a", "aac", "-shortest", str(path)], check=True)
    else:
        silent.rename(path)
    return [x / 1000 for x in ticks]


class FakePredictor:
    """Finds the white square by thresholding; returns a quad plus fake stage timings."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, image: np.ndarray, queries):  # type: ignore[no-untyped-def]
        self.calls += 1
        ys, xs = np.nonzero(image.min(axis=2) > 240)
        dets = []
        if len(xs) > 50:
            x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
            dets = [Detection(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32), 0.9)]
        return [list(dets) for _ in queries], {"backbone": 2.0, "query_enc": 0.0, "query_head": 1.0, "post": 0.5}


def test_decoded_timestamps_are_pts_not_frame_over_fps(tmp_path: Path) -> None:
    v = tmp_path / "vfr.mp4"
    truth = make_video(v, vfr=True)
    got = [d.pts for d in iter_frames(v)]
    assert len(got) == len(truth)
    np.testing.assert_allclose(got, truth, atol=1e-6)
    assert not np.allclose(np.diff(got), 1 / 25, atol=1e-3)  # genuinely variable
    np.testing.assert_allclose(list_frame_times(v), truth, atol=1e-6)  # demux-only list agrees with the decoder


def test_range_and_stride(tmp_path: Path) -> None:
    v = tmp_path / "a.mp4"
    truth = make_video(v, n=50, cut_at=None)
    rng = [d for d in iter_frames(v, start=0.4, end=1.2)]
    assert all(0.4 - 1e-6 <= d.pts < 1.2 for d in rng) and len(rng) == sum(1 for t in truth if 0.4 <= t < 1.2)
    assert [d.index for d in rng][:3] == [0, 1, 2]
    st = [d.index for d in iter_frames(v, stride=3)]
    assert st == list(range(0, 50, 3))


def test_cut_detector_flags_the_scene_change_only(tmp_path: Path) -> None:
    v = tmp_path / "c.mp4"
    make_video(v, n=40, cut_at=20, audio=False)
    scores = [d.cut for d in iter_frames(v)]
    assert [i for i, s in enumerate(scores) if s >= 1.0] == [20]
    assert max(scores[1:20]) < 0.5  # motion of a small square is not a cut
    cd = CutDetector()
    assert cd.prev is None


def test_run_video_writes_jsonl_with_pts_cut_and_timing(tmp_path: Path) -> None:
    v = tmp_path / "v.mp4"
    truth = make_video(v, n=40, vfr=True)
    out = tmp_path / "dets.jsonl"
    pred = FakePredictor()
    summ = run_video(pred, v, ["abc", "xyz"], out, log_every=1000)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 40 * 2 and pred.calls == 40
    r0 = [r for r in rows if r["query"] == "abc"]
    np.testing.assert_allclose([r["pts"] for r in r0], truth, atol=1e-5)
    assert [r["frame"] for r in r0] == list(range(40))
    assert [r["frame"] for r in r0 if r["cut"] >= 1.0] == [20]
    assert r0[0]["ms"] == pytest.approx(3.5) and [r for r in rows if r["query"] == "xyz"][0]["ms"] == 0.0  # frame time on the first line only
    assert r0[0]["dets"][0]["quad"][0][0] == pytest.approx(5, abs=1)
    t = json.loads(Path(str(out) + ".timing.json").read_text())
    assert t["frames"] == 40 and t["e2e_fps"] > 0
    assert set(t["ms_mean"]) >= {"decode", "backbone", "query_head", "post", "query_enc"}
    assert summ["ms_mean"]["backbone"] == pytest.approx(2.0)


def test_streaming_keeps_a_bounded_number_of_frames(tmp_path: Path) -> None:
    """The decoder thread is limited by the queue: a slow consumer never lets it run ahead by more than the depth."""
    import time

    from qts.video import _Prefetch

    v = tmp_path / "s.mp4"
    make_video(v, n=60, cut_at=None, audio=False)
    produced = []

    def gen():  # type: ignore[no-untyped-def]
        for d in iter_frames(v):
            produced.append(d.index)
            yield d

    pf = _Prefetch(gen(), depth=3)
    it = iter(pf)
    next(it)
    time.sleep(0.5)
    assert len(produced) <= 3 + 3  # depth + the item in flight + consumed + slack
    pf.close()
    info = probe(v)
    assert (info.width, info.height) == (160, 96)
