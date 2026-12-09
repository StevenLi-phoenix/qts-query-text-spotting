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
from qts.video import CutDetector, InputSize, iter_frames, list_frame_times, parse_input_size, plan_resize, probe, run_video, scale_back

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


# ------------------------------------------------------------------------------------------------ input size / resize
def make_rect_video(path: Path, w: int, h: int, rect: tuple[int, int, int, int], n: int = 3) -> None:
    """Dark video with one static white rectangle ``rect = (x0, y0, x1, y1)`` (source pixels, edges on multiples of 6)."""
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=25)
    s.width, s.height, s.pix_fmt = w, h, "yuv420p"
    s.options = {"crf": "10", "preset": "ultrafast", "bf": "0"}
    img = np.full((h, w, 3), 16, np.uint8)
    x0, y0, x1, y1 = rect
    img[y0:y1, x0:x1] = 235
    for i in range(n):
        for p in s.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
            c.mux(p)
    for p in s.encode(None):
        c.mux(p)
    c.close()


class ShapeStub:
    """Records the image shape it sees; returns a quad at fixed NETWORK-input coordinates (a fraction of the image)."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def predict(self, image: np.ndarray, queries):  # type: ignore[no-untyped-def]
        self.shapes.append(image.shape)
        h, w = image.shape[:2]
        q = np.array([[0.1 * w, 0.2 * h], [0.5 * w, 0.2 * h], [0.5 * w, 0.3 * h], [0.1 * w, 0.3 * h]], np.float32)
        return [[Detection(q, 0.9)] for _ in queries], {"backbone": 1.0, "query_enc": 0.0, "query_head": 0.0, "post": 0.0}


class BrightBoxStub:
    """Content-based stub: the bounding box of the bright pixels of the image it is given, in that image's coordinates."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def predict(self, image: np.ndarray, queries):  # type: ignore[no-untyped-def]
        self.shapes.append(image.shape)
        ys, xs = np.nonzero(image[..., 0] > 125)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        return [[Detection(q, 0.9)] for _ in queries], {"backbone": 1.0, "query_enc": 0.0, "query_head": 0.0, "post": 0.0}


def _quads(out: Path) -> list[np.ndarray]:
    return [np.array(json.loads(x)["dets"][0]["quad"]) for x in out.read_text().splitlines()]


def test_plan_resize_rules() -> None:
    assert plan_resize(1920, 1080) == (1280, 720)  # default = auto
    assert plan_resize(1920, 1080, "auto") == (1280, 720)
    assert plan_resize(1920, 1080, "native") == (1920, 1080)
    assert plan_resize(1920, 1080, "960x544") == (960, 540)  # aspect kept inside the box, never stretched
    assert plan_resize(1280, 720) == (1280, 720)
    assert plan_resize(640, 270) == (640, 270)  # smaller than the box: never enlarged
    assert plan_resize(640, 270, "1280x720") == (640, 270)
    assert plan_resize(2560, 1080) == (1280, 540)  # ultrawide: width-limited
    assert plan_resize(1080, 1920) == (720, 1280)  # portrait uses the transposed box 720x1280
    assert plan_resize(3840, 2160) == (1280, 720)
    assert parse_input_size("1280X720") == InputSize("box", (1280, 720)) and str(parse_input_size("native")) == "native"
    with pytest.raises(ValueError):
        parse_input_size("720p")


def test_scale_back_is_exact() -> None:
    q = np.array([[100.0, 50.0], [500.0, 50.0], [500.0, 150.0], [100.0, 150.0]], np.float32)
    out = scale_back([[Detection(q, 0.5, 7)]], 2 / 3, 2 / 3)[0][0]
    np.testing.assert_allclose(out.quad, q * 1.5, atol=1e-4)
    assert out.score == 0.5 and out.track_id == 7
    same = [[Detection(q, 0.5)]]
    assert scale_back(same, 1.0, 1.0) is same


def test_1080p_default_runs_at_720p_and_quads_come_back_in_source_pixels(tmp_path: Path) -> None:
    v = tmp_path / "hd.mp4"
    make_rect_video(v, 1920, 1080, (300, 150, 900, 300))
    out = tmp_path / "d.jsonl"
    stub = ShapeStub()
    summ = run_video(stub, v, ["q"], out, log_every=1000)  # default input size
    assert set(stub.shapes) == {(720, 1280, 3)}
    # the stub's quad is at 0.1/0.2/0.5/0.3 of the NETWORK image -> the same fractions of the SOURCE after the exact back-mapping
    for q in _quads(out):
        np.testing.assert_allclose(q, [[192, 216], [960, 216], [960, 324], [192, 324]], atol=0.5)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert rows[0]["size"] == [1920, 1080]
    assert summ["net_input_size"] == [1280, 720] and summ["source_size"] == [1920, 1080] and summ["input_size"] == "auto"
    assert summ["ms_mean"]["resize"] > 0 and summ["ms_mean"]["decode"] > 0  # resize is timed separately from decode
    t = json.loads(Path(str(out) + ".timing.json").read_text())
    assert t["scale_xy"] == [pytest.approx(2 / 3, abs=1e-5)] * 2


def test_1080p_content_box_lands_on_the_source_rectangle(tmp_path: Path) -> None:
    """End to end on pixels: a detector that finds the bright rectangle in the 720p image gives the source rectangle (<1 px)."""
    v = tmp_path / "hd2.mp4"
    rect = (300, 150, 900, 300)
    make_rect_video(v, 1920, 1080, rect)
    out = tmp_path / "d.jsonl"
    stub = BrightBoxStub()
    run_video(stub, v, ["q"], out, log_every=1000)
    assert stub.shapes[0] == (720, 1280, 3)
    x0, y0, x1, y1 = rect
    for q in _quads(out):
        np.testing.assert_allclose(q, [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], atol=1.0)


def test_native_matches_the_unresized_behaviour(tmp_path: Path) -> None:
    v = tmp_path / "hd3.mp4"
    make_rect_video(v, 1920, 1080, (300, 150, 900, 300))
    out = tmp_path / "d.jsonl"
    stub = ShapeStub()
    summ = run_video(stub, v, ["q"], out, log_every=1000, input_size="native")
    assert set(stub.shapes) == {(1080, 1920, 3)}
    for q in _quads(out):  # coordinates are exactly what the predictor returned: no scaling at all
        np.testing.assert_allclose(q, [[192, 216], [960, 216], [960, 324], [192, 324]], atol=1e-3)
    assert summ["ms_mean"]["resize"] == 0.0 and summ["scale_xy"] == [1.0, 1.0] and summ["input_size"] == "native"
    # the frames the predictor gets are the plain decoded frames
    a = next(iter_frames(v)).rgb
    b = next(iter_frames(v, net_size=None)).rgb
    assert a.shape == (1080, 1920, 3) and np.array_equal(a, b)


def test_small_non_16_9_source_is_not_enlarged(tmp_path: Path) -> None:
    v = tmp_path / "wide.mp4"
    make_rect_video(v, 640, 270, (60, 30, 300, 90))
    out = tmp_path / "d.jsonl"
    stub = BrightBoxStub()
    summ = run_video(stub, v, ["q"], out, log_every=1000)
    assert set(stub.shapes) == {(270, 640, 3)} and summ["net_input_size"] == [640, 270]
    assert summ["scale_xy"] == [1.0, 1.0] and summ["ms_mean"]["resize"] == 0.0
    for q in _quads(out):
        np.testing.assert_allclose(q, [[60, 30], [300, 30], [300, 90], [60, 90]], atol=1.0)


def test_explicit_box_and_non_16_9_big_source(tmp_path: Path) -> None:
    v = tmp_path / "ultra.mp4"
    make_rect_video(v, 2560, 1080, (600, 300, 1200, 600))
    out = tmp_path / "d.jsonl"
    stub = ShapeStub()
    run_video(stub, v, ["q"], out, log_every=1000, input_size="auto")
    assert set(stub.shapes) == {(540, 1280, 3)}
    for q in _quads(out):
        np.testing.assert_allclose(q[0], [0.1 * 2560, 0.2 * 1080], atol=0.5)
    stub2 = ShapeStub()
    run_video(stub2, v, ["q"], out, log_every=1000, input_size="640x360")
    assert set(stub2.shapes) == {(270, 640, 3)}


def test_track_scales_margin_px_with_the_source_height(tmp_path: Path) -> None:
    from qts.track import PostConfig, read_sequences, track_sequence, TrackerConfig

    line = lambda i, h: json.dumps({"image": f"f{i}", "frame": i, "pts": i / 25, "size": [int(h * 16 / 9), h], "query": "q", "dets": [{"quad": [[100, 100], [300, 100], [300, 140], [100, 140]], "score": 0.9}]})  # noqa: E731
    sizes = {}
    for h in (720, 1080):
        p = tmp_path / f"p{h}.jsonl"
        p.write_text("\n".join(line(i, h) for i in range(6)) + "\n")
        (seq,) = read_sequences(p)
        traces, _, _ = track_sequence(seq, TrackerConfig(), PostConfig(margin_h=0, margin_w=0, margin_motion=0, margin_px=2.0))
        mq, q = traces[0].mquads[2], traces[0].quads[2]
        sizes[h] = float(q[0, 1] - mq[0, 1])  # margin above the quad
    assert sizes[720] == pytest.approx(2.0, abs=1e-3) and sizes[1080] == pytest.approx(3.0, abs=1e-3)
