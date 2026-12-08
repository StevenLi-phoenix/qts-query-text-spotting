"""Tracker + post-processing behaviour on synthetic trajectories (ground truth known)."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from bench_track import run_pipeline, variants
from synth_tracks import NoiseCfg, Scenario, corrupt, evaluate, make_quad, sc_cross, sc_cross_fast, sc_cut, sc_linear, sc_occlusion, sc_throw, sc_vanish

from qts.track import (
    Clock,
    PostConfig,
    TrackDet,
    TrackerConfig,
    expand_quad,
    params_to_quad,
    postprocess,
    quad_iou,
    quad_to_params,
    run_tracker,
    smooth_quads,
    track_file,
)

pytestmark = pytest.mark.unit

CLEAN = NoiseCfg(p_miss=0.0, fp_rate=0.0, sigma_h=0.0, edge_miss=0)
RAW = PostConfig(suppress=False, fill=False, smooth=False, head_extend=0, tail_extend=0, margin_h=0, margin_w=0, margin_px=0, margin_motion=0)


def frames_of(sc: Scenario, dets):
    return [(i, float(sc.clock.t[i]), bool(sc.clock.cut[i]), {"q": dets[i]}) for i in range(sc.n)]


def track_spans(tracks):
    return sorted((t.obs[0].frame, t.obs[-1].frame) for t in tracks["q"])


def test_quad_params_roundtrip_and_iou() -> None:
    q = make_quad(300, 200, 30, 8, 0.7, 0.2)
    np.testing.assert_allclose(params_to_quad(quad_to_params(q)), q, atol=1e-3)
    assert quad_iou(q, q) == pytest.approx(1.0, abs=1e-4)
    assert quad_iou(q, q + 1000) == 0.0
    big = expand_quad(make_quad(100, 100, 20, 5), 4, 3)
    assert quad_iou(make_quad(100, 100, 20, 5), big) < 1.0


def test_single_track_through_fast_throw_without_noise() -> None:
    sc = sc_throw()
    tr = run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig())
    assert track_spans(tr) == [(0, sc.n - 1)]


def test_two_instances_same_frame_are_separate_tracks_and_survive_crossing() -> None:
    for sc in (sc_cross(), sc_cross_fast()):
        tr = run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig())
        assert len(tr["q"]) == 2, sc.name
        # ids never swap: each track follows one ground-truth trajectory over the whole clip
        for t in tr["q"]:
            gids = set()
            for o in t.obs:
                gids.add(min(sc.gt[o.frame], key=lambda g: np.linalg.norm(sc.gt[o.frame][g] - o.quad)))
            assert len(gids) == 1, f"{sc.name}: track {t.id} swapped between {gids}"


def test_short_miss_keeps_id_long_vanish_ends_track() -> None:
    sc = sc_occlusion()
    tr = run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig())
    assert len(tr["q"]) == 1  # occlusion windows of 3, 8 and 4 frames do not break the track
    sc = sc_vanish()
    tr = run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig())
    assert len(tr["q"]) == 2 and track_spans(tr)[0][1] == 59 and track_spans(tr)[1][0] == 90


def test_shot_cut_ends_tracks_even_when_the_target_reappears_nearby() -> None:
    sc = sc_cut()
    tr = run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig())
    assert track_spans(tr) == [(0, 69), (70, sc.n - 1)]
    # without the cut flag the tracker would have carried the id over (the quads are continuous)
    nocut = [(i, t, False, d) for i, t, _c, d in frames_of(sc, corrupt(sc, CLEAN))]
    assert len(run_tracker(nocut, TrackerConfig())["q"]) == 1


def test_offset_hook_links_a_jump_the_motion_model_cannot_predict() -> None:
    q0 = make_quad(200, 300, 30, 8)
    jump = np.array([700.0, 40.0], np.float32)  # teleport
    cfg = TrackerConfig()
    plain = run_tracker([(0, 0.0, False, {"q": [TrackDet(q0, 0.9)]}), (1, 1 / 30, False, {"q": [TrackDet(q0 + jump, 0.9)]})], cfg)
    assert len(plain["q"]) == 2
    with_offset = run_tracker([(0, 0.0, False, {"q": [TrackDet(q0, 0.9)]}), (1, 1 / 30, False, {"q": [TrackDet(q0 + jump, 0.9, offset=jump)]})], cfg)
    assert len(with_offset["q"]) == 1


def test_low_score_detections_extend_but_never_start_tracks() -> None:
    q = make_quad(300, 300, 30, 8)
    fr = [(i, i / 30, False, {"q": [TrackDet(q + [2 * i, 0], 0.9 if i < 5 else 0.3)]}) for i in range(10)]
    tr = run_tracker(fr, TrackerConfig())
    assert track_spans(tr) == [(0, 9)]
    only_low = run_tracker([(i, i / 30, False, {"q": [TrackDet(q, 0.3)]}) for i in range(5)], TrackerConfig())
    assert only_low["q"] == []


def test_fill_bridges_short_gap_but_not_between_tracks_or_fades() -> None:
    sc = sc_linear(60)
    dets = corrupt(sc, CLEAN)
    for i in range(20, 25):
        dets[i] = []  # 5 missed frames
    tr = run_tracker(frames_of(sc, dets), TrackerConfig())
    out = postprocess(tr, sc.clock, dataclasses.replace(RAW, fill=True))
    assert len(out) == 1 and set(out[0].kind[20:25]) == {1}
    # gap bridged along the true path
    for i in range(20, 25):
        assert np.linalg.norm(out[0].quads[i] - sc.gt[i][0], axis=1).mean() < 1.0
    # a gap longer than max_fill_gap stays a hole
    off = postprocess(tr, sc.clock, dataclasses.replace(RAW, fill=True, max_fill_gap=3))
    cov = np.zeros(sc.n, bool)
    for o in off:
        cov[o.start : o.end] = True
    assert len(off) == 2 and not cov[20:25].any()
    # a fade-out (low score before the gap) is not bridged
    dets2 = corrupt(sc, CLEAN)
    dets2[19] = [TrackDet(dets2[19][0].quad, 0.2)]
    for i in range(20, 25):
        dets2[i] = []
    out2 = postprocess(run_tracker(frames_of(sc, dets2), TrackerConfig()), sc.clock, dataclasses.replace(RAW, fill=True))
    assert all((o.kind[20 - o.start : 25 - o.start] != 1).all() for o in out2 if o.start <= 20 < o.end)


def test_vanished_target_is_not_filled_across_two_tracks() -> None:
    sc = sc_vanish()
    out = postprocess(run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig()), sc.clock, dataclasses.replace(RAW, fill=True, head_extend=0, tail_extend=0))
    covered = np.zeros(sc.n, bool)
    for o in out:
        covered[o.start : o.end] |= o.kind != -1
    assert not covered[60:90].any()


def test_isolated_low_confidence_detections_are_suppressed() -> None:
    sc = sc_linear(60)
    dets = corrupt(sc, CLEAN)
    fp = make_quad(900, 100, 25, 6)
    for i in (10, 30):
        dets[i].append(TrackDet(fp, 0.55))  # isolated, low-ish confidence (above the tracker's high_score)
    tr = run_tracker(frames_of(sc, dets), TrackerConfig())
    assert len(tr["q"]) == 3
    kept = postprocess(tr, sc.clock, dataclasses.replace(RAW, suppress=True))
    assert len(kept) == 1
    # a confident single-frame detection survives
    dets[10][-1] = TrackDet(fp, 0.95)
    kept = postprocess(run_tracker(frames_of(sc, dets), TrackerConfig()), sc.clock, dataclasses.replace(RAW, suppress=True))
    assert len(kept) == 2


def test_smoothing_reduces_jitter_without_lag_on_a_throw() -> None:
    sc = sc_throw()
    nz = dataclasses.replace(CLEAN, sigma_h=0.06, seed=3)
    dets = corrupt(sc, nz)
    tcfg = TrackerConfig()
    raw = evaluate(sc, run_pipeline(sc, dets, tcfg, RAW))
    sm = evaluate(sc, run_pipeline(sc, dets, tcfg, dataclasses.replace(RAW, smooth=True)))
    assert sm.corner_err < 0.85 * raw.corner_err
    assert sm.jitter < 0.5 * raw.jitter
    assert abs(sm.lag) < 0.25  # frames; a causal EMA would trail by several frames at 80 px/frame


def test_causal_ema_baseline_lags_but_ours_does_not() -> None:
    sc = sc_throw()
    gt = np.stack([sc.gt[i][0] for i in range(sc.n)])
    ema = gt.copy()
    for i in range(1, sc.n):
        ema[i] = 0.5 * ema[i - 1] + 0.5 * gt[i]
    ours = smooth_quads(sc.clock.t, gt, np.ones(sc.n), PostConfig(), sc.clock.dt())
    assert np.linalg.norm(ema - gt, axis=2).mean() > 5 * np.linalg.norm(ours - gt, axis=2).mean() > 0


def test_extension_and_margin_cover_a_late_detector() -> None:
    sc = sc_linear(60)
    dets = corrupt(sc, CLEAN)
    for i in list(range(0, 2)) + list(range(58, 60)):
        dets[i] = []  # detector misses the first / last two frames
    tr = run_tracker(frames_of(sc, dets), TrackerConfig())
    base = evaluate(sc, [[(t, q, s) for t, q, s in fr] for fr in run_pipeline(sc, dets, TrackerConfig(), RAW)])
    ext = evaluate(sc, run_pipeline(sc, dets, TrackerConfig(), dataclasses.replace(RAW, head_extend=2, tail_extend=2)))
    assert ext.coverage > base.coverage + 0.04
    marg = postprocess(tr, sc.clock, dataclasses.replace(RAW, margin_h=0.1, margin_w=0.1))
    q0 = tr["q"][0].obs[5].quad
    qm = marg[0].quads[5 - marg[0].start]
    assert quad_iou(q0, qm) < 1.0 and quad_iou(q0, qm) > 0.6


def test_extension_stops_at_shot_cuts() -> None:
    sc = sc_cut()
    out = postprocess(run_tracker(frames_of(sc, corrupt(sc, CLEAN)), TrackerConfig()), sc.clock, dataclasses.replace(RAW, head_extend=3, tail_extend=3))
    ends = sorted((o.start, o.end) for o in out)
    assert ends[0][1] <= 70 and ends[1][0] >= 70


def test_variable_frame_rate_interpolation_uses_timestamps() -> None:
    sc = sc_linear(80, vfr=True)
    dets = corrupt(sc, CLEAN)
    for i in range(30, 36):
        dets[i] = []
    out = postprocess(run_tracker(frames_of(sc, dets), TrackerConfig()), sc.clock, dataclasses.replace(RAW, fill=True))
    err = max(np.linalg.norm(out[0].quads[i] - sc.gt[i][0], axis=1).mean() for i in range(30, 36))
    assert err < 1.0
    lin = postprocess(run_tracker(frames_of(sc, dets), TrackerConfig()), sc.clock, dataclasses.replace(RAW, fill=True, interp="linear"))
    assert max(np.linalg.norm(lin[0].quads[i] - sc.gt[i][0], axis=1).mean() for i in range(30, 36)) < 2.0


def test_unobserved_frames_are_interpolated_not_counted_as_misses() -> None:
    """Detector ran on every 3rd frame (--stride 3): the frames in between are filled, the track survives."""
    sc = sc_linear(90)
    obs = np.arange(sc.n) % 3 == 0
    clock = Clock(sc.clock.t, obs, np.zeros(sc.n, bool))
    dets = corrupt(sc, CLEAN)
    fr = [(i, float(sc.clock.t[i]), False, {"q": dets[i]}) for i in range(sc.n) if obs[i]]
    tr = run_tracker(fr, TrackerConfig(max_gap=2))
    assert len(tr["q"]) == 1
    out = postprocess(tr, clock, dataclasses.replace(RAW, fill=True, max_fill_gap=0))
    assert (out[0].kind != -1).all()  # even with max_fill_gap=0: unobserved frames are not misses


def test_postprocessing_improves_every_headline_number_under_noise() -> None:
    """The acceptance numbers: tracker-only vs full post-processing on noisy trajectories."""
    from bench_track import bench

    scs = [sc_linear(), sc_throw(), sc_cross(), sc_occlusion()]
    res = bench(variants(), TrackerConfig(), scs, NoiseCfg(), seeds=2)

    def mean(v: str, f: str) -> float:
        return float(np.mean([getattr(m, f) for m in res[v].values()]))

    a, e, f = "A tracker only", "E +extend", "F +margin"
    assert mean(e, "idf1") > mean(a, "idf1") + 0.03
    assert mean(e, "idsw") < mean(a, "idsw") + 1e-9
    assert mean(f, "full_cover") > mean(a, "full_cover") + 0.1
    assert mean(f, "full_cover") > 0.97
    assert mean(e, "jitter") < 0.5 * mean(a, "jitter")
    assert mean(e, "corner_err") < mean(a, "corner_err")
    assert abs(mean(e, "lag")) < 0.3


def test_track_file_roundtrip_scored_by_the_official_scorer(tmp_path: Path) -> None:
    """Heldout-style clips: noisy detections in, tracked JSONL with track_id out, `python -m qts.eval score` reads it."""
    from qts.eval.metrics import ScoreConfig, score
    from qts.io import EvalItem, write_index
    from qts.types import QueryTarget, Span

    rng = np.random.default_rng(0)
    items, lines = [], []
    for c in range(20):
        base = make_quad(300 + rng.uniform(-50, 50), 300, 30, 8)
        for f in range(8):
            q = base + [12 * f, 3 * f]
            img = f"frames/c{c}_{f}.png"
            items.append(EvalItem(img, [QueryTarget("abc", [Span(q, [], track_id=1)])], clip=f"c{c}", frame=f))
            dets = [] if rng.random() < 0.15 else [{"quad": (q + rng.normal(0, 1.0, q.shape)).tolist(), "score": 0.9, "track_id": -1}]
            lines.append({"image": img, "query": "abc", "dets": dets})
    root = tmp_path / "set"
    write_index(root, items)
    pred = tmp_path / "pred.jsonl"
    pred.write_text("\n".join(json.dumps(x) for x in lines) + "\n")
    out = tmp_path / "tracked.jsonl"
    info = track_file(pred, out, root, TrackerConfig(), PostConfig())
    assert info["lines"] == len(lines)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert all(all(d["track_id"] >= 0 for d in r["dets"]) for r in rows)
    before = score(root, pred, ScoreConfig(iou_thrs=(0.5,), name="raw"))
    after = score(root, out, ScoreConfig(iou_thrs=(0.5,), name="tracked"))
    t0, t1 = before["ops"]["fixed"]["tracking"], after["ops"]["fixed"]["tracking"]
    assert t1["idf1"] > t0["idf1"] and t1["idf1"] > 0.9
