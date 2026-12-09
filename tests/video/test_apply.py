"""Rendering: polygon masks, homography text replacement, ffmpeg encode with preserved timestamps + audio."""

from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import numpy as np
import pytest
from test_video import make_video

from qts.apply import (
    EncodeConfig,
    MaskStyle,
    RenderConfig,
    ReplaceRenderer,
    ReplaceStyle,
    build_traces,
    estimate_colors,
    main,
    mask_frame,
    parse_mapping,
    render_video,
)
from qts.track import PostConfig, TrackerConfig, read_sequences, track_file
from qts.video import list_frame_times

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]


def noise(h: int = 200, w: int = 320, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


def rot_quad(cx: float, cy: float, w: float, h: float, deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    q = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    return (q @ r.T + [cx, cy]).astype(np.float32)


@pytest.mark.parametrize("mode", ["mosaic", "blur", "fill"])
def test_mask_follows_the_rotated_polygon_not_its_bounding_box(mode: str) -> None:
    img = noise()
    q = rot_quad(160, 100, 200, 30, 35)
    out = img.copy()
    mask_frame(out, [q], MaskStyle(mode=mode))
    changed = (out != img).any(axis=2)
    poly = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(poly, q.astype(np.int32), 1)
    dist_in = cv2.distanceTransform(poly, cv2.DIST_L2, 3)
    dist_out = cv2.distanceTransform(1 - poly, cv2.DIST_L2, 3)
    inner = dist_in > 2  # deep inside the polygon: every pixel is obscured (blur/mosaic of noise differ from the source)
    assert changed[inner].mean() > 0.97, mode
    outside_bbox_corner = dist_out > 3
    # a mosaic/fill never touches the pixels beyond the polygon; blur is limited to its own polygon too
    assert not changed[outside_bbox_corner].any(), mode
    x0, y0, x1, y1 = cv2.boundingRect(q.astype(np.int32))
    bbox_only = np.zeros_like(poly)
    bbox_only[y0 : y0 + y1, x0 : x0 + x1] = 1
    assert (bbox_only.astype(bool) & ~poly.astype(bool) & ~changed).sum() > 500  # corners of the bbox stay untouched


def test_mosaic_cells_and_blur_destroy_detail() -> None:
    img = noise()
    q = rot_quad(160, 100, 160, 40, 0)
    m = img.copy()
    mask_frame(m, [q], MaskStyle(mode="mosaic", block=0.5))
    cell = max(int(0.5 * 40), 4)
    patch = m[90:110, 100:220]
    assert np.unique(patch.reshape(-1, 3), axis=0).shape[0] <= (20 // cell + 2) * (120 // cell + 2)  # few distinct cells
    b = img.copy()
    mask_frame(b, [q], MaskStyle(mode="blur"))
    assert b[85:115, 100:220].std() < 0.5 * img[85:115, 100:220].std()
    # quads partly or entirely outside the frame do not crash
    mask_frame(img.copy(), [rot_quad(-30, -10, 100, 30, 20), rot_quad(500, 500, 40, 10, 0)], MaskStyle())


def test_estimate_colors_red_text_on_dark_background() -> None:
    img = np.full((120, 300, 3), (20, 20, 30), np.uint8)
    cv2.putText(img, "HELLO WORLD", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (230, 30, 30), 3, cv2.LINE_AA)
    q = np.array([[10, 35], [290, 35], [290, 85], [10, 85]], np.float32)
    fg, bg = estimate_colors(img, q)
    assert fg[0] > 150 and fg[1] < 90 and fg[2] < 90
    assert bg.max() < 60


def test_replacement_text_is_warped_into_the_quad_with_its_angle() -> None:
    img = np.full((300, 400, 3), 90, np.uint8)
    q = rot_quad(200, 150, 240, 50, 30)  # reading direction 30 degrees below +x
    rr = ReplaceRenderer(ReplaceStyle(erase="none", color=(255, 255, 255), outline=None))
    out = img.copy()
    rr.draw(out, q, "比尔的登月火箭", 1)
    ink = (out.astype(int) - img.astype(int)).max(axis=2) > 60
    ys, xs = np.nonzero(ink)
    assert len(xs) > 300
    poly = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(poly, np.round(q).astype(np.int32), 1)
    dil = cv2.dilate(poly, np.ones((5, 5), np.uint8))
    assert dil[ys, xs].all()  # nothing drawn outside the quad
    pts = np.stack([xs, ys], 1).astype(float)
    pts -= pts.mean(0)
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    ang = np.degrees(np.arctan2(evec[1, 1], evec[0, 1])) % 180
    assert abs(ang - 30) < 8  # principal axis of the ink = quad reading direction


def test_replacement_follows_perspective_and_erases_original() -> None:
    img = np.full((200, 400, 3), 120, np.uint8)
    cv2.putText(img, "ORIGINAL", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 0), 5, cv2.LINE_AA)
    q = np.array([[50, 60], [340, 75], [340, 125], [50, 125]], np.float32)  # trapezoid: right edge shorter
    rr = ReplaceRenderer(ReplaceStyle(erase="inpaint", color=(255, 255, 0), outline=None))
    out = img.copy()
    rr.draw(out, q, "翻译", 7, q)
    dark = (out.max(axis=2) < 60)[60:125, 50:340]
    assert dark.sum() < 0.05 * (img.max(axis=2) < 60)[60:125, 50:340].sum()  # the black original is gone
    yellow = (out[..., 2] < 60) & (out[..., 0] > 200)
    ys, xs = np.nonzero(yellow)
    assert len(xs) > 100 and ys.min() >= 55 and ys.max() <= 128


def test_replace_style_variants_and_mapping_parse() -> None:
    img = noise(120, 300)
    q = np.array([[30, 40], [270, 40], [270, 80], [30, 80]], np.float32)
    for erase in ("blur", "bar", "inpaint", "none"):
        for fit in ("contain", "stretch"):
            ReplaceRenderer(ReplaceStyle(erase=erase, fit=fit)).draw(img.copy(), q, "一个很长很长很长很长很长很长很长很长很长很长的译文", 1)
    assert parse_mapping(["Bill's Mun Rocket=比尔的登月火箭", "a=b"]) == {"Bill's Mun Rocket": "比尔的登月火箭", "a": "b"}


def _jsonl(path: Path, times: list[float], quad_fn, query: str = "q") -> None:
    with path.open("w") as f:
        for i, t in enumerate(times):
            f.write(json.dumps({"image": f"f{i}", "pts": t, "query": query, "dets": [{"quad": quad_fn(i).tolist(), "score": 0.95}]}) + "\n")


def test_end_to_end_mask_keeps_timestamps_audio_and_range(tmp_path: Path) -> None:
    v = tmp_path / "src.mp4"
    make_video(v, n=50, vfr=True, cut_at=None)
    times = list_frame_times(v)
    # square is at x = 5 + 3 i, y 30..50: track every 2nd frame; the rest is interpolated by the tracker
    quad = lambda i: np.array([[5 + 3 * i, 30], [25 + 3 * i, 30], [25 + 3 * i, 50], [5 + 3 * i, 50]], np.float32)  # noqa: E731
    pred = tmp_path / "p.jsonl"
    _jsonl(pred, [t for i, t in enumerate(times) if i % 2 == 0], lambda k: quad(2 * k))
    out = tmp_path / "out.mp4"
    rc = main(["mask", "--video", str(v), "--pred", str(pred), "--out", str(out), "--style", "fill", "--fill-color", "255,0,0", "--crf", "10", "--preset", "ultrafast", "--set", "post.margin_h=0", "--set", "post.margin_w=0", "--set", "post.margin_px=0"])
    assert rc == 0
    o = list_frame_times(out)
    assert len(o) == len(times)
    np.testing.assert_allclose(o - o[0], times - times[0], atol=2e-3)  # source timestamps kept (VFR)
    with av.open(str(out)) as c:
        assert len(c.streams.audio) == 1 and abs(float(c.duration / av.time_base) - (times[-1] - times[0])) < 0.15
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]
    # a mid frame: the square (white originally) is covered in red at the right place, also on interpolated frames
    for i in (10, 11):
        reg = frames[i][33:47, 5 + 3 * i + 3 : 25 + 3 * i - 3]
        assert (reg[..., 0] > 200).mean() > 0.9 and (reg[..., 1] < 80).mean() > 0.9, i
    assert frames[10][5:20, 120:150].mean() < 40  # background elsewhere untouched
    # sub-range: frames of [0.4, 1.0) only, timestamps start at 0
    seg = tmp_path / "seg.mp4"
    main(["mask", "--video", str(v), "--pred", str(pred), "--out", str(seg), "--start", "0.4", "--end", "1.0", "--style", "fill", "--preset", "ultrafast"])
    sel = [t for t in times if 0.4 <= t < 1.0]
    so = list_frame_times(seg)
    assert len(so) == len(sel) and abs(so[0]) < 3e-3
    with av.open(str(seg)) as c:
        assert len(c.streams.audio) == 1


def test_render_without_audio_track_and_debug_overlay(tmp_path: Path) -> None:
    v = tmp_path / "na.mp4"
    make_video(v, n=20, cut_at=None, audio=False)
    times = list_frame_times(v)
    pred = tmp_path / "p.jsonl"
    _jsonl(pred, list(times), lambda i: np.array([[5 + 3 * i, 30], [25 + 3 * i, 30], [25 + 3 * i, 50], [5 + 3 * i, 50]], np.float32))
    out = tmp_path / "o.mp4"
    traces, clock = build_traces(pred, v, 0.0, None, None, None, TrackerConfig(), PostConfig())
    stats = render_video(v, out, traces, clock, RenderConfig(kind="mask", debug=True), EncodeConfig(preset="ultrafast"))
    assert stats["frames"] == 20 and stats["drawn_items"] >= 20
    with av.open(str(out)) as c:
        assert len(c.streams.audio) == 0


def test_any_detector_jsonl_without_pts_is_read_through_the_eval_index() -> None:
    """The legacy OCR detector's JSONL (image names only) -> times from the eval-set index -> tracked JSONL."""
    pred = ROOT / "runs/eval_case_p2/ocr_orig_fuzzy.jsonl"
    idx = ROOT / "data/eval/case_p2"
    if not pred.exists() or not idx.exists():
        pytest.skip("case_p2 assets not present")
    seqs = read_sequences(pred, idx)
    assert len(seqs) == 1 and not seqs[0].t_in_frames
    ts = [r.t for r in seqs[0].frames]
    assert ts == sorted(ts) and ts[0] == pytest.approx(1.235563)
    out = Path("/tmp/yolo-ocr-apply/ocr_fuzzy_tracked.jsonl")
    info = track_file(pred, out, idx, TrackerConfig(), PostConfig(suppress=False))
    assert info["lines"] == sum(1 for _ in pred.open())
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert any(d["track_id"] >= 0 for r in rows for d in r["dets"])


def test_apply_scales_margin_px_with_the_video_height_like_qts_track(tmp_path: Path) -> None:
    """qts.apply used the 720-row px margin on any source height (a 1080p video got 2/3 of what qts.track gives it)."""
    v = tmp_path / "v.mp4"
    make_video(v, n=8, cut_at=None, audio=False)  # 160 x 96
    times = list_frame_times(v)
    pred = tmp_path / "p.jsonl"
    _jsonl(pred, list(times), lambda i: np.array([[20, 30], [90, 30], [90, 50], [20, 50]], np.float32))
    traces, _ = build_traces(pred, v, 0.0, None, None, None, TrackerConfig(), PostConfig(margin_h=0, margin_w=0, margin_motion=0, margin_px=6.0))
    assert float(traces[0].quads[3][0, 1] - traces[0].mquads[3][0, 1]) == pytest.approx(6.0 * 96 / 720, abs=1e-3)


def test_export_writes_the_final_polygons_and_an_eval_set_prediction_without_rendering(tmp_path: Path) -> None:
    v = tmp_path / "e.mp4"
    make_video(v, n=20, cut_at=None, audio=False)
    times = list_frame_times(v)
    pred = tmp_path / "p.jsonl"
    quad = lambda i: np.array([[5 + 3 * i, 30], [25 + 3 * i, 30], [25 + 3 * i, 50], [5 + 3 * i, 50]], np.float32)  # noqa: E731
    _jsonl(pred, list(times), quad)
    root = tmp_path / "ev"
    root.mkdir()
    # two eval images that sit on video frames 4 and 9 (t given), one on no frame (t far outside the video)
    rows = [{"image": f"frames/{i}.png", "clip": "c", "frame": i, "t": float(t), "queries": [{"text": "q", "spans": [], "ignore_spans": [], "neg_kind": None}], "ignore": [], "meta": {}} for i, t in ((4, times[4]), (9, times[9]), (99, times[-1] + 50))]
    (root / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    out_t, out_p = tmp_path / "traces.jsonl", tmp_path / "evalpred.jsonl"
    rc = main(["export", "--video", str(v), "--pred", str(pred), "--save-traces", str(out_t), "--eval-root", str(root), "--eval-pred", str(out_p), "--eval-scale", "0.5"])
    assert rc == 0 and not list(tmp_path.glob("*.mp4.tmp"))
    tr = [json.loads(x) for x in out_t.read_text().splitlines()]
    assert len(tr) == 20 and all(r["items"] for r in tr)
    ep = {json.loads(x)["image"]: json.loads(x) for x in out_p.read_text().splitlines()}
    assert len(ep) == 3 and not ep["frames/99.png"]["dets"]
    # the exported polygon is the margin quad of the trace, in eval coordinates (x0.5)
    got = np.array(ep["frames/4.png"]["dets"][0]["quad"])
    np.testing.assert_allclose(got, np.array(tr[4]["items"][0]["quad"]) * 0.5, atol=0.02)
    assert got[1, 0] - got[0, 0] > 0.5 * 20  # margin included: wider than the 20 px box scaled by 0.5


def test_cross_query_arbitration_keeps_the_stronger_reading_of_the_same_text() -> None:
    from qts.track import TrackDet, arbitrate_queries

    q = np.array([[10, 10], [110, 10], [110, 30], [10, 30]], np.float32)
    far = q + [300, 0]
    per = {
        "Bill's Mun Rocket": [TrackDet(q, 0.96)],
        "Bob's Mun rocket": [TrackDet(q + [1, 0], 0.55), TrackDet(far, 0.55)],  # the neighbour string reads the same text weakly; the second is elsewhere
        "Bill": [TrackDet(q[:, :] * [0.3, 1], 0.9)],  # a prefix of the line (low IoU): both stay
    }
    out = arbitrate_queries(per, iou=0.5, margin=0.05)
    assert len(out["Bill's Mun Rocket"]) == 1 and len(out["Bill"]) == 1
    assert [round(float(d.quad[0, 0])) for d in out["Bob's Mun rocket"]] == [310]
    # two queries that both really match (scores within the margin) are both kept; 0 switches it off
    both = {"a": [TrackDet(q, 0.95)], "b": [TrackDet(q, 0.93)]}
    assert all(len(v) == 1 for v in arbitrate_queries(both, 0.5, 0.05).values())
    assert arbitrate_queries(per, 0.0, 0.05) is per


def test_replace_text_ink_fills_the_quad_height_and_nested_short_queries_are_dropped() -> None:
    from types import SimpleNamespace

    from qts.apply import drop_nested

    rr = ReplaceRenderer(ReplaceStyle(outline="auto"))
    can = rr.canvas("比尔的 Mun 火箭", 400, 60, np.array([255.0, 255, 255]), np.array([90.0, 90, 90]))
    rows = np.where(can[..., 3].max(axis=1) > 0.5)[0]
    assert 0.8 * 60 <= rows.max() - rows.min() + 1 <= 60  # glyphs + outline use (nearly) the whole quad height, never more
    big = np.array([[10, 10], [410, 10], [410, 70], [10, 70]], np.float32)
    part = np.array([[10, 10], [90, 10], [90, 70], [10, 70]], np.float32)  # "Bill" at the start of the line
    other = part + [600, 0]  # a "Bill" elsewhere stays
    mk = lambda q: SimpleNamespace(query=q)  # noqa: E731
    items = [(mk("Bill's Mun Rocket"), big, 0.9, 0), (mk("Bill"), part, 0.9, 0), (mk("Bill"), other, 0.9, 0)]
    kept = drop_nested(items, {"Bill's Mun Rocket": "x", "Bill": "y"})
    assert [(i[0].query, float(i[1][0, 0])) for i in kept] == [("Bill's Mun Rocket", 10.0), ("Bill", 610.0)]
    assert len(drop_nested(items, {"Bill": "y"})) == 3  # the longer query is not being replaced: nothing covers the short one


def test_erase_between_fills_a_text_line_from_the_rows_above_and_below_without_dragging_in_side_colours() -> None:
    img = np.zeros((120, 400, 3), np.uint8)
    img[:60] = (200, 0, 0)
    img[60:] = (0, 0, 200)  # background: red above y=60, blue below
    img[:, :40] = (0, 200, 0)  # a green neighbour on the left that must not bleed into the hole
    img[50:70, 100:300] = (255, 255, 255)  # the "text"
    q = np.array([[100, 50], [300, 50], [300, 70], [100, 70]], np.float32)
    ReplaceRenderer(ReplaceStyle()).erase(img, q, np.zeros(3))
    assert img[52:68, 102:298, 1].max() < 60  # the white text is gone (its green channel was 255; the surroundings have none)
    mid = img[60, 150:250].astype(int)
    assert (mid[:, 1] < 40).all()  # no green from the left neighbour
    assert abs(int(img[52, 200, 0]) - 200) < 40 and abs(int(img[68, 200, 2]) - 200) < 40  # top rows keep the upper colour, bottom rows the lower
