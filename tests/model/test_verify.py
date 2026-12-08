"""Chunk verification (qts.verify): windowing, position mapping, score combination, fragments, the predictor wrapper."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import pytest

from qts.infer import Predictor
from qts.model.decode import DecodeConfig, decode_batch
from qts.types import Detection
from qts.verify import (
    ChunkVerifier,
    MapSet,
    VerifyConfig,
    Window,
    aggregate,
    char_edges,
    char_scores,
    completeness,
    flat_transform,
    fragment_ranges,
    fuse_scores,
    is_fragment,
    plan_windows,
    verify_detection,
    verify_query,
    window_cover,
    window_scores,
    window_texts,
)

pytestmark = pytest.mark.unit

CJK14 = "大汉奸陈睿开拍现招募大汉三名"  # 14 characters, wide


def box(x0: float, y0: float, x1: float, y1: float) -> np.ndarray:
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)


def place(parent: np.ndarray, u0: float, u1: float, v0: float = 0.0, v1: float = 1.0) -> np.ndarray:
    """Quad at flat interval [u0, u1] x [v0, v1] of ``parent`` (homography, so perspective is respected)."""
    unit = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
    h = cv2.getPerspectiveTransform(unit, np.asarray(parent, np.float32))
    pts = np.array([[u0, v0], [u1, v0], [u1, v1], [u0, v1]], np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, h).reshape(4, 2)


SHAPE = (24, 400)  # (h, w) in stride-4 cells -> a 1600 x 96 px image


def blob(quad: np.ndarray, p: float) -> np.ndarray:
    """A match map with probability ``p`` inside ``quad`` (image px, stride-4 cells), 0 elsewhere."""
    m = np.zeros(SHAPE, np.uint8)
    cv2.fillConvexPoly(m, np.round(np.asarray(quad, np.float32) / 4.0 - 0.5).astype(np.int32), 255)
    return (m.astype(np.float32) / 255.0 * p).astype(np.float16)


def expected_maps(parent: np.ndarray, text: str, wins: list[Window], p: float = 0.6, skip: set[tuple[int, int]] | None = None) -> MapSet:
    """Window maps with a blob exactly where the width model puts each window (``skip`` = windows that do not light up)."""
    edges = char_edges(text)
    probs: dict[str, np.ndarray] = {}
    for w in wins:
        t = text[w.start : w.end]
        m = np.zeros(SHAPE, np.float16)
        if not (skip and (w.start, w.end) in skip):
            m = np.maximum(m, blob(place(parent, edges[w.start] / edges[-1], edges[w.end] / edges[-1]), p))
        probs[t] = np.maximum(probs.get(t, m), m)
    return MapSet(probs)


# ------------------------------------------------------------------------------------------------ windows
CFG = VerifyConfig(gain=0.0, min_evidence=0.0)  # raw window scores (no stretching), so the numbers in the tests are the blob heights


def test_short_queries_are_not_cut() -> None:
    cfg = VerifyConfig()
    for q in ["", "a", "大汉", "abcdef", "大汉奸陈睿开", "      "]:
        assert plan_windows(q, cfg) == []
    assert plan_windows("abcdefg", cfg) != []  # 7 characters: cut


@pytest.mark.parametrize("text", [CJK14, "Сталь_48 (UKY 55)", "[All] 實踐家政專科學※：你好浪费[怒]", "a" * 20, "hello world foo bar baz"])
def test_every_character_is_covered_at_least_twice(text: str) -> None:
    cfg = VerifyConfig()
    wins = plan_windows(text, cfg)
    cover = window_cover(text, wins)
    for i, c in enumerate(text):
        if not c.isspace():
            assert cover[i] >= cfg.min_cover, (text, i, cover)
    for w in wins:
        t = text[w.start : w.end]
        assert t == t.strip(), "a window never starts or ends with a space"
        assert sum(not c.isspace() for c in t) >= cfg.min_ink
        assert 0 <= w.start < w.end <= len(text)
    assert wins == plan_windows(text, cfg)  # deterministic
    assert len(set(wins)) == len(wins)


def test_window_count_is_bounded_for_long_queries() -> None:
    cfg = VerifyConfig()
    text = "".join(chr(0x4E00 + i) for i in range(64))
    wins = plan_windows(text, cfg)
    assert len(wins) <= cfg.max_windows + 8
    assert window_cover(text, wins).min() >= cfg.min_cover
    assert len(plan_windows(CJK14, cfg)) <= 10  # a 14-char query: a handful of windows


def test_window_lengths_and_strides() -> None:
    wins = plan_windows(CJK14, VerifyConfig(lens=(4, 6), stride=2))
    assert {w.end - w.start for w in wins} == {4, 6}
    assert Window(0, 4) in wins and Window(10, 14) in wins and Window(8, 14) in wins  # last window flush with the end


def test_repeated_characters_and_texts() -> None:
    texts = window_texts("abababababab", VerifyConfig())
    assert set(texts) <= {"abab", "baba", "aba", "bab"}  # duplicates are allowed here, ChunkVerifier de-duplicates the strings


def test_spaces_and_punctuation_windows() -> None:
    cfg = VerifyConfig(lens=(4,), stride=2, min_cover=1)
    text = "ab  cd  ef  gh"
    for w in plan_windows(text, cfg):
        t = text[w.start : w.end]
        assert not t[0].isspace() and not t[-1].isspace()
    assert plan_windows("   ", cfg) == []
    assert plan_windows("a      b", cfg) == []  # too little ink to verify


# ------------------------------------------------------------------------------------------------ geometry / positions
def test_char_edges_width_model() -> None:
    e = char_edges("大a i")
    assert e[1] - e[0] == pytest.approx(1.0)  # CJK = one height
    assert 0.3 < e[2] - e[1] < 0.8  # latin narrower
    assert np.all(np.diff(e) > 0)


PARENTS = [
    box(40, 30, 40 + 14 * 20, 50),  # axis aligned
    np.array([[330, 70], [50, 60], [48, 40], [328, 50]], np.float32)[[1, 0, 3, 2]][[2, 3, 0, 1]],  # rotated ~180 degrees, reading order kept
    np.array([[30, 20], [330, 10], [330, 40], [30, 60]], np.float32),  # strong perspective (unequal end heights)
]


@pytest.mark.parametrize("parent", PARENTS)
def test_windows_are_found_at_their_place_under_rotation_and_perspective(parent: np.ndarray) -> None:
    wins = plan_windows(CJK14, CFG)
    ws = window_scores(parent, CJK14, wins, expected_maps(parent, CJK14, wins), CFG)
    assert np.all(ws > 0.45), ws  # blob height 0.6, a little lost at the cell borders
    # the same maps asked for a different place (windows swapped by half a line): nothing there
    other = expected_maps(parent, CJK14[::-1], plan_windows(CJK14[::-1], CFG))
    flipped = np.array([[*parent[2]], [*parent[3]], [*parent[0]], [*parent[1]]], np.float32)  # parent turned upside down
    assert flat_transform(flipped) is not None
    maps = MapSet({CJK14[w.start : w.end]: blob(place(parent, 0.5, 0.57), 0.9) for w in wins})
    assert window_scores(parent, CJK14, [Window(0, 4)], maps, CFG)[0] < 0.1
    assert other.probs  # (built without error for the reversed text)


def test_window_off_by_the_slack_is_still_found_but_a_whole_window_off_is_not() -> None:
    parent = box(40, 30, 40 + 14 * 20, 50)
    edges = char_edges(CJK14)
    unit = edges[4] / edges[-1]
    near = MapSet({"大汉奸陈": blob(place(parent, 0.5 / edges[-1], unit + 0.5 / edges[-1]), 0.7)})  # half a character late
    far = MapSet({"大汉奸陈": blob(place(parent, 0.4, 0.4 + unit), 0.7)})
    assert window_scores(parent, CJK14, [Window(0, 4)], near, CFG)[0] > 0.4
    assert window_scores(parent, CJK14, [Window(0, 4)], far, CFG)[0] < 0.1


def test_activation_outside_the_parent_does_not_count() -> None:
    parent = box(40, 50, 40 + 14 * 20, 70)
    unit = char_edges(CJK14)[4] / char_edges(CJK14)[-1]
    inside = MapSet({"大汉奸陈": blob(place(parent, 0, unit), 0.7)})
    above = MapSet({"大汉奸陈": blob(place(parent, 0, unit, -1.6, -0.6), 0.7)})  # same u, a line above the parent
    assert window_scores(parent, CJK14, [Window(0, 4)], inside, CFG)[0] > 0.45
    assert window_scores(parent, CJK14, [Window(0, 4)], above, CFG)[0] < 0.05


def test_missing_map_and_degenerate_parent_score_zero() -> None:
    ws = window_scores(box(40, 30, 320, 50), CJK14, [Window(0, 4)], MapSet({}), CFG)
    assert ws[0] == 0.0
    q = np.zeros((4, 2), np.float32)
    ws = window_scores(q, CJK14, [Window(0, 4)], MapSet({"大汉奸陈": blob(box(0, 0, 40, 20), 0.9)}), CFG)
    assert ws.shape == (1,) and ws[0] <= 1.0 and np.isfinite(ws[0])


# ------------------------------------------------------------------------------------------------ score combination
def test_aggregate_rules() -> None:
    cs = np.array([0.6, 0.5, np.nan, 0.05, 0.7])
    assert aggregate(cs, "min") == pytest.approx(0.05)
    assert aggregate(cs, "mean") == pytest.approx(np.nanmean(cs))
    assert aggregate(cs, "q10") == pytest.approx(0.05)
    assert aggregate(np.array([np.nan]), "min") == 0.0
    with pytest.raises(ValueError):
        aggregate(cs, "nope")


def test_fuse_rules() -> None:
    assert fuse_scores(0.4, 0.6, "child") == 0.6
    assert fuse_scores(0.4, 0.6, "min") == 0.4
    assert fuse_scores(0.4, 0.9, "geo") == pytest.approx(0.6)
    assert fuse_scores(0.5, 0.5, "prod") == pytest.approx(0.25)


def test_char_scores_mean_over_covering_windows_and_spaces_are_nan() -> None:
    text = "abcd efgh"
    wins = [Window(0, 4), Window(2, 4), Window(5, 9)]
    cs = char_scores(text, wins, np.array([0.8, 0.2, 0.6]), "mean")
    assert cs[0] == pytest.approx(0.8) and cs[2] == pytest.approx(0.5) and cs[5] == pytest.approx(0.6)
    assert np.isnan(cs[4])
    assert char_scores(text, wins, np.array([0.8, 0.2, 0.6]), "max")[2] == pytest.approx(0.8)


def test_one_wrong_character_vetoes_whatever_the_length() -> None:
    for n in (8, 14, 30, 64):
        text = "".join(chr(0x4E00 + 3 * i) for i in range(n))
        parent = box(0, 0, 20 * n, 20)
        wins = plan_windows(text, CFG)
        good = verify_detection(Detection(parent, 0.5), text, wins, expected_maps(parent, text, wins), CFG)
        assert good.score > 0.45 and good.verified
        pos = n // 2
        skip = {(w.start, w.end) for w in wins if w.start <= pos < w.end}
        bad = verify_detection(Detection(parent, 0.5), text, wins, expected_maps(parent, text, wins, skip=skip), CFG)
        assert bad.score < 0.05, (n, bad.char_scores)
        assert bad.char_scores is not None and np.nanargmin(bad.char_scores) in range(pos - 3, pos + 4)


def test_one_weak_window_does_not_kill_the_string() -> None:
    parent = box(0, 0, 280, 20)
    wins = plan_windows(CJK14, CFG)
    assert window_cover(CJK14, wins).min() >= 2
    for w in wins:  # every single missed window leaves every character with another covering window
        r = verify_detection(Detection(parent, 0.5), CJK14, wins, expected_maps(parent, CJK14, wins, skip={(w.start, w.end)}), CFG)
        assert r.score >= 0.2, (w, r.char_scores)


def test_gain_stretches_and_saturates() -> None:
    parent = box(0, 0, 280, 20)
    wins = plan_windows(CJK14, CFG)
    maps = expected_maps(parent, CJK14, wins, 0.2)
    low = verify_detection(Detection(parent, 0.5), CJK14, wins, maps, CFG).score
    assert 0.1 < low < 0.2
    x = low  # gain 0 = raw aggregated window score
    five = verify_detection(Detection(parent, 0.5), CJK14, wins, maps, VerifyConfig(gain=5.0, min_evidence=0.0)).score
    assert five == pytest.approx(1.0 - np.exp(-5.0 * x), rel=1e-6) and low < five < 1.0
    assert verify_detection(Detection(parent, 0.5), CJK14, wins, expected_maps(parent, CJK14, wins, 0.9), VerifyConfig(gain=5.0, min_evidence=0.0)).score > 0.98


def test_uninformative_windows_keep_the_parent_score() -> None:
    parent = box(0, 0, 280, 20)
    wins = plan_windows(CJK14, CFG)
    weak = verify_detection(Detection(parent, 0.4), CJK14, wins, expected_maps(parent, CJK14, wins, 0.1), VerifyConfig(min_evidence=0.2))
    assert weak.note == "uninformative" and weak.score == pytest.approx(0.4)
    # a single dead region (one wrong character) is not "uninformative": the rest of the line still speaks
    skip = {(w.start, w.end) for w in wins if w.start <= 6 < w.end}
    bad = verify_detection(Detection(parent, 0.4), CJK14, wins, expected_maps(parent, CJK14, wins, 0.6, skip), VerifyConfig(min_evidence=0.2))
    assert bad.note == "" and bad.score < 0.05


def test_short_query_keeps_its_score() -> None:
    r = verify_detection(Detection(box(0, 0, 60, 20), 0.42), "大汉奸", [], MapSet({}), VerifyConfig())
    assert r.score == 0.42 and not r.verified


def test_fuse_min_never_raises_the_score() -> None:
    cfg = VerifyConfig(fuse="min", gain=0.0, min_evidence=0.0)
    parent = box(0, 0, 280, 20)
    wins = plan_windows(CJK14, cfg)
    r = verify_detection(Detection(parent, 0.3), CJK14, wins, expected_maps(parent, CJK14, wins, 0.8), cfg)
    assert r.score == pytest.approx(0.3)


# ------------------------------------------------------------------------------------------------ fragments (wrapped / hidden)
def test_fragment_detection_and_ranges() -> None:
    cfg = VerifyConfig()
    full, half = box(0, 0, 280, 20), box(0, 0, 140, 20)
    assert not is_fragment(full, CJK14, cfg)
    assert is_fragment(half, CJK14, cfg)
    rngs = fragment_ranges(half, CJK14, cfg)
    assert (0, 7) in rngs and (7, 14) in rngs
    assert all(CJK14[a].strip() and CJK14[b - 1].strip() for a, b in rngs)
    assert completeness(CJK14, [(0, 7), (7, 14)]) == pytest.approx(1.0)
    assert completeness(CJK14, [(0, 7)]) == pytest.approx(0.5)
    assert completeness("ab cd", [(0, 2)]) == pytest.approx(0.5)  # the space is not counted


def _wrapped(text: str, wins: list[Window], line1: np.ndarray, line2: np.ndarray, mid: int, hole: int | None = None) -> MapSet:
    """Window maps of ``text`` wrapped after character ``mid``; windows over character ``hole`` do not light up."""
    edges = char_edges(text)
    probs: dict[str, np.ndarray] = {}
    for w in wins:
        if w.end <= mid:
            line, a, b = line1, 0, mid
        elif w.start >= mid:
            line, a, b = line2, mid, len(text)
        else:
            continue  # a window crossing the wrap is not on one line: no map lights up
        if hole is not None and w.start <= hole < w.end:
            continue
        q = place(line, (edges[w.start] - edges[a]) / (edges[b] - edges[a]), (edges[w.end] - edges[a]) / (edges[b] - edges[a]))
        t = text[w.start : w.end]
        probs[t] = np.maximum(probs.get(t, np.zeros(SHAPE, np.float16)), blob(q, 0.6))
    return MapSet(probs)


def test_wrapped_occurrence_two_fragments_verify_fully_and_a_lone_fragment_is_penalised() -> None:
    text = CJK14
    wins = plan_windows(text, CFG)
    line1, line2 = box(20, 10, 160, 30), box(20, 60, 160, 80)  # chars 0..6 on the first line, 7..13 on the second
    maps = _wrapped(text, wins, line1, line2, 7)
    both = verify_query(text, wins, [Detection(line1, 0.5), Detection(line2, 0.5)], maps, CFG)
    assert all(r.note.startswith("fragment") for r in both)
    assert all(r.score > 0.4 for r in both), [r.score for r in both]
    lone = verify_query(text, wins, [Detection(line1, 0.5)], maps, CFG)
    assert lone[0].score < 0.7 * both[0].score  # half of the query explained: penalised
    assert lone[0].score == pytest.approx(both[0].score * (0.5 / CFG.completeness_floor) ** 2, rel=0.2)


def test_fragment_with_a_wrong_character_is_vetoed() -> None:
    text = CJK14
    wins = plan_windows(text, CFG)
    line1, line2 = box(20, 10, 160, 30), box(20, 60, 160, 80)
    maps = _wrapped(text, wins, line1, line2, 7, hole=3)
    r = verify_query(text, wins, [Detection(line1, 0.5), Detection(line2, 0.5)], maps, CFG)
    assert r[0].score < 0.05 and r[1].score < 0.3  # the good half alone does not stand for the whole string either


# ------------------------------------------------------------------------------------------------ config
def test_config_from_opts() -> None:
    cfg = VerifyConfig.from_opts("lens=4,6;stride=3;fuse=min;chunk_scale=1.5;gain=2")
    assert cfg.lens == (4, 6) and cfg.stride == 3 and cfg.fuse == "min" and cfg.chunk_scale == 1.5 and cfg.gain == 2.0
    assert VerifyConfig.from_opts("") == VerifyConfig()
    with pytest.raises(KeyError):
        VerifyConfig.from_opts("bogus=1")


# ------------------------------------------------------------------------------------------------ wrapper
class FakePredictor:
    """Duck-typed Predictor: a table string -> detections and string -> probability map; records the calls."""

    def __init__(self, dets: dict[str, list[Detection]], maps: MapSet) -> None:
        self.dets, self.maps = dets, maps
        self.scales = (1.0,)
        self.decode_cfg = DecodeConfig()
        self.decode_override: dict[str, DecodeConfig] = {}
        self.match_sink: Any = None
        self.calls: list[list[str]] = []
        self.overrides_seen: list[set[str]] = []

    def _emit(self, queries: Any, sx: float = 1.0, sy: float = 1.0) -> None:
        if self.match_sink is not None:
            logit = np.stack([np.log(np.clip(self.maps.probs.get(q, np.zeros(SHAPE, np.float16)).astype(np.float32), 1e-4, 1 - 1e-4) / (1 - np.clip(self.maps.probs.get(q, np.zeros(SHAPE, np.float16)).astype(np.float32), 1e-4, 1 - 1e-4))) for q in queries])
            self.match_sink(list(queries), logit, sx, sy)

    def predict(self, image: np.ndarray, queries: Any, scales: Any = None) -> tuple[list[list[Detection]], dict[str, Any]]:
        self.calls.append(list(queries))
        self.overrides_seen.append(set(self.decode_override))
        self._emit(queries)
        res = [list(self.dets.get(q, [])) if q not in self.decode_override else [] for q in queries]
        return res, {"image": 5.0, "query_enc": 0.0, "per_query": [1.0] * len(queries), "per_scale": [5.0], "merge": 0.0}

    def infer_scales(self, image: np.ndarray, queries: Any, scales: Any = None) -> tuple[list[list[list[Detection]]], dict[str, Any]]:
        self.calls.append(["scales:" + str(list(scales))] + list(queries))
        self._emit(queries, float(scales[0]), float(scales[0]))
        return [[[] for _ in queries]], {"backbone": 9.0, "per_query": [1.0] * len(queries)}


def _maps_for(parent: np.ndarray, text: str, cfg: VerifyConfig, hole: int | None = None) -> MapSet:
    wins = plan_windows(text, cfg)
    skip = {(w.start, w.end) for w in wins if hole is not None and w.start <= hole < w.end}
    return expected_maps(parent, text, wins, 0.6, skip)


def test_chunk_verifier_rescoring_and_shared_pass() -> None:
    cfg = VerifyConfig(gain=0.0, min_evidence=0.0)
    parent = box(10, 10, 290, 30)
    other = "大汉奸陈睿开拍现招募大汉四名"  # a near miss (one character differs)
    maps = _maps_for(parent, CJK14, cfg)
    maps.probs.update({k: v for k, v in _maps_for(parent, other, cfg, hole=12).probs.items() if k not in maps.probs})
    fake = FakePredictor({CJK14: [Detection(parent, 0.5)], other: [Detection(parent, 0.45)]}, maps)
    ver = ChunkVerifier(fake, cfg)
    out, tm = ver.predict(np.zeros((96, 384, 3), np.uint8), [CJK14, other, "大汉"])
    assert len(fake.calls) == 1 and fake.calls[0][:3] == [CJK14, other, "大汉"]  # one shared pass, windows appended
    assert len(fake.calls[0]) == 3 + tm["n_windows"] and tm["n_windows"] > 0
    assert len(set(fake.calls[0])) == len(fake.calls[0])  # windows de-duplicated
    assert out[0][0].score > 0.45  # genuine
    assert out[1][0].score < 0.3 < out[0][0].score  # near miss: the windows over the wrong character are missing
    assert out[2] == []  # short query, nothing detected
    assert np.allclose(out[0][0].quad, parent)  # geometry untouched
    assert len(tm["per_query"]) == 3 and tm["per_query"][2] >= 1.0 and tm["verify"] >= 0
    assert fake.decode_override == {} and fake.match_sink is None  # restored
    assert fake.overrides_seen[0], "windows are not decoded"
    assert len(ver.last_info) == 3 and ver.last_info[0][0].verified


def test_chunk_verifier_short_only_queries_cost_nothing() -> None:
    parent = box(0, 0, 60, 20)
    fake = FakePredictor({"大汉奸": [Detection(parent, 0.5)]}, MapSet({}))
    out, tm = ChunkVerifier(fake).predict(np.zeros((32, 64, 3), np.uint8), ["大汉奸"])
    assert fake.calls == [["大汉奸"]] and tm["n_windows"] == 0
    assert out[0][0].score == 0.5


def test_chunk_verifier_other_scale_uses_a_second_pass() -> None:
    cfg = VerifyConfig(chunk_scale=1.5, gain=0.0, min_evidence=0.0)
    parent = box(10, 10, 290, 30)
    # maps of a 1.5x image: stride-4 cells cover 4 / 1.5 px of the original
    sc = 1.5
    maps = MapSet({}, sc, sc)
    edges = char_edges(CJK14)
    for w in plan_windows(CJK14, cfg):
        m = np.zeros((int(96 * sc / 4) + 1, int(384 * sc / 4) + 1), np.uint8)
        cv2.fillConvexPoly(m, np.round(place(parent, edges[w.start] / edges[-1], edges[w.end] / edges[-1]) * sc / 4 - 0.5).astype(np.int32), 255)
        maps.probs[CJK14[w.start : w.end]] = (m / 255.0 * 0.6).astype(np.float16)
    fake = FakePredictor({CJK14: [Detection(parent, 0.5)]}, maps)
    fake._emit = lambda queries, sx=1.0, sy=1.0: fake.match_sink and fake.match_sink(  # type: ignore[method-assign]
        list(queries), np.stack([np.log(np.clip(maps.probs.get(q, np.zeros((2, 2), np.float16)).astype(np.float32), 1e-4, 1 - 1e-4) / (1 - np.clip(maps.probs.get(q, np.zeros((2, 2), np.float16)).astype(np.float32), 1e-4, 1 - 1e-4))) for q in queries]) if queries else np.zeros((0, 1, 1)), sx, sy
    )
    out, tm = ChunkVerifier(fake, cfg).predict(np.zeros((96, 384, 3), np.uint8), [CJK14])
    assert fake.calls[0] == [CJK14] and fake.calls[1][0] == "scales:[1.5]"
    assert tm["image"] == pytest.approx(5.0 + 9.0)  # the extra backbone pass is reported
    assert out[0][0].score > 0.4


def test_chunk_verifier_resorts_by_verified_score() -> None:
    cfg = VerifyConfig(gain=0.0, min_evidence=0.0)
    good, bad = box(10, 10, 290, 30), box(10, 60, 290, 80)
    maps = _maps_for(good, CJK14, cfg)
    for k, v in _maps_for(bad, CJK14, cfg, hole=5).probs.items():
        maps.probs[k] = np.maximum(maps.probs.get(k, np.zeros(SHAPE, np.float16)), v)
    fake = FakePredictor({CJK14: [Detection(bad, 0.9), Detection(good, 0.4)]}, maps)  # the unverified favourite is the wrong one
    out, _ = ChunkVerifier(fake, cfg).predict(np.zeros((96, 384, 3), np.uint8), [CJK14])
    assert np.allclose(out[0][0].quad, good) and out[0][0].score > out[0][1].score


# ------------------------------------------------------------------------------------------------ Predictor hooks
def test_predictor_decode_override_is_a_noop_by_default() -> None:
    p = Predictor.__new__(Predictor)
    p.decode_cfg = DecodeConfig()
    p.decode_override = {}
    rng = np.random.default_rng(0)
    match = rng.normal(size=(3, 10, 12)).astype(np.float32) + 1.0
    geo = rng.normal(size=(3, 12, 10, 12)).astype(np.float32) * 0.1
    ref = decode_batch(match, geo, p.decode_cfg)
    got = p._decode(["a", "b", "c"], match, geo)
    assert [[(d.score, d.quad.tolist()) for d in x] for x in got] == [[(d.score, d.quad.tolist()) for d in x] for x in ref]
    p.decode_override = {"b": DecodeConfig(bin_thr=2.0, min_score=2.0)}
    got2 = p._decode(["a", "b", "c"], match, geo)
    assert got2[1] == [] and len(got2[0]) == len(ref[0]) and len(got2[2]) == len(ref[2])
