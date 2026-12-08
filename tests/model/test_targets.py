from __future__ import annotations

import logging

import numpy as np
import pytest
import stub_synth

from qts.data.augment import AugConfig, apply_view, random_view
from qts.data.targets import (
    EncodeConfig,
    _codes,
    align_targets,
    encode_sample,
    kernel_quad,
    truncate_query,
    union_quad,
)
from qts.types import CharBox, FrameLabel, QueryTarget, Span, TextInstance


def _allowed(line: str, query: str) -> list[set[int]]:
    m = align_targets(_codes(line), [(_codes(line), 0)], _codes(query), 2)
    return [set(np.nonzero(r)[0].tolist()) for r in m]


@pytest.mark.unit
def test_alignment_follows_context() -> None:
    # off-by-one line: the shared characters still align, the wrong one maps to null
    assert _allowed("ABCDEF", "ABCDEX") == [{0}, {1}, {2}, {3}, {4}, set()]
    # a repeated query character is resolved by its neighbours
    assert _allowed("ABCAD", "ABCAD") == [{0}, {1}, {2}, {3}, {4}]
    assert _allowed("XAB", "ABAB")[1] == {0, 2}  # tie -> multi-positive
    # runs of one character: interior positions tie, the ends do not
    got = _allowed("哈哈哈哈哈", "哈哈哈")
    assert got[2] == {0, 1, 2} and got[0] == {0} and got[4] == {2}
    # isolated coincidence still gets a target (the local head is context free)
    assert _allowed("zzAzz", "A") == [set(), set(), {0}, set(), set()]


@pytest.mark.unit
def test_alignment_context_crosses_a_line_break() -> None:
    line2 = _codes("CDE")
    variants = [(_codes("ABCDE"), 2), (_codes("AB CDE"), 3)]
    # query "ABCD": the C at the start of line 2 is index 2 because the previous line ends with "AB"
    m = align_targets(line2, variants, _codes("CABCD"), 2)
    assert set(np.nonzero(m[0])[0].tolist()) == {3}


def _square_line(text: str, x0: float, y0: float, size: float = 16.0, **kw: object) -> TextInstance:
    chars: list[CharBox | None] = []
    for i, ch in enumerate(text):
        x = x0 + i * size
        q = np.array([[x, y0], [x + size, y0], [x + size, y0 + size], [x, y0 + size]], np.float32)
        chars.append(None if ch == " " else CharBox(ch, q))
    quad = np.array([[x0, y0], [x0 + len(text) * size, y0], [x0 + len(text) * size, y0 + size], [x0, y0 + size]], np.float32)
    return TextInstance(text=text, chars=chars, quad=quad, track_id=0, **kw)  # type: ignore[arg-type]


@pytest.mark.unit
def test_encode_basic_maps() -> None:
    inst = _square_line("AB CD", 32, 32)
    label = FrameLabel([inst], ignore=[np.array([[0, 96], [64, 96], [64, 128], [0, 128]], np.float32)])
    q_pos = stub_synth.query_target(label, "B C")
    q_neg = stub_synth.query_target(label, "B X", neg_kind="substitute")
    enc = encode_sample(np.zeros((128, 160, 3), np.uint8), label, [q_pos, q_neg], EncodeConfig(num_queries=3))
    cm = enc["char_map"]
    assert cm.shape == (32, 40) and enc["char_cp"].tolist() == [ord(c) for c in "ABCD"]
    assert cm[9, 9] == 0 and cm[9, 13] == 1 and cm[9, 21] == 2  # A, B, C (the space has no cells)
    assert (cm[8:12, 16:20] == -1).all()  # the space is background
    assert (cm[24:32, 0:16] == -2).all()  # ignore region of the label
    assert enc["qvalid"].tolist() == [True, True, False]
    # positive query: kernel is a thin band inside the span, surrounded by ignore, span_map covers the span
    m, sm = enc["match"][0], enc["span_map"][0]
    ys, xs = np.nonzero(m == 1)
    assert len(ys) > 0 and ys.min() >= 9 and ys.max() <= 10 and xs.min() >= 13 and xs.max() <= 22
    assert (m[8:12, 12:24][m[8:12, 12:24] != 1] == 255).all()
    assert (sm[8:12, 12:24] == 0).all() and (sm >= 0).sum() == 4 * 12
    np.testing.assert_allclose(enc["span_quad"][0, 0], q_pos.spans[0].quad)
    assert (m[24:32, 0:16] == 255).all()  # label ignore region is ignored for every query
    # negative query: no positives, but its shared characters still have alignment targets
    assert (enc["match"][1] == 1).sum() == 0 and (enc["span_map"][1] >= 0).sum() == 0
    rows = enc["align"]
    assert {tuple(r) for r in rows[rows[:, 0] == 0].tolist()} == {(0, 1, 0), (0, 2, 2)}
    assert {tuple(r) for r in rows[rows[:, 0] == 1].tolist()} == {(1, 1, 0)}
    assert enc["qneg"].tolist()[:2] == [-1, 1]


@pytest.mark.unit
def test_tiny_span_keeps_one_positive_cell() -> None:
    inst = _square_line("i", 41, 41, size=3.0)
    label = FrameLabel([inst])
    enc = encode_sample(np.zeros((64, 64, 3), np.uint8), label, [stub_synth.query_target(label, "i")], EncodeConfig(num_queries=1))
    assert (enc["match"][0] == 1).sum() == 1 and (enc["char_map"] == 0).sum() >= 1


@pytest.mark.unit
def test_wrapped_span_with_none_in_the_middle() -> None:
    l1 = _square_line("ABCD", 32, 32, block_id=0, line_index=0)
    l2 = _square_line("EFGH", 32, 64, block_id=0, line_index=1)
    label = FrameLabel([l1, l2])
    qt = stub_synth.query_target(label, "CDEF")
    assert len(qt.spans) == 2
    a, b = qt.spans
    assert [q is not None for q in a.char_quads] == [True, True, False, False]
    assert [q is not None for q in b.char_quads] == [False, False, True, True]
    enc = encode_sample(np.zeros((128, 160, 3), np.uint8), label, [qt], EncodeConfig(num_queries=1))
    m, sm = enc["match"][0], enc["span_map"][0]
    assert set(np.unique(sm).tolist()) == {-1, 0, 1}
    assert (m[sm == 0] == 1).any() and (m[sm == 1] == 1).any()  # one positive region per line
    assert (m[12:16] == 0).all()  # the gap between the lines stays negative
    # alignment targets across the break: E on line 2 is query index 2
    rows = {tuple(r) for r in enc["align"].tolist()}
    assert rows == {(0, 2, 0), (0, 3, 1), (0, 4, 2), (0, 5, 3)}
    # union of character quads tolerates None anywhere
    mixed = [None, a.char_quads[0], None, a.char_quads[1], None]
    np.testing.assert_allclose(union_quad(mixed), a.quad)
    assert union_quad([None, None]) is None


@pytest.mark.unit
def test_long_query_truncated_and_span_rebuilt(caplog: pytest.LogCaptureFixture) -> None:
    text = "".join(chr(0x4E00 + i) for i in range(70))
    inst = _square_line(text, 0, 32, size=8.0)
    label = FrameLabel([inst])
    qt = stub_synth.query_target(label, text)
    with caplog.at_level(logging.WARNING):
        cut = truncate_query(qt, 64)
    assert len(cut.text) == 64 and len(cut.spans[0].char_quads) == 64
    assert cut.spans[0].quad[1, 0] == pytest.approx(64 * 8.0)  # right edge moved to the 64th character
    assert any("truncated" in r.message for r in caplog.records)
    enc = encode_sample(np.zeros((64, 576, 3), np.uint8), label, [qt], EncodeConfig(num_queries=1))
    assert (enc["qcp"][0] >= 0).sum() == 64
    assert (enc["span_map"][0, :, 129:] == -1).all()


@pytest.mark.unit
def test_ignore_span_produces_no_positive() -> None:
    inst = _square_line("ABCD", 32, 32)
    label = FrameLabel([inst])
    sp = stub_synth.query_target(label, "ABCD").spans[0]
    qt = QueryTarget(text="ABCD", spans=[], ignore_spans=[sp])
    enc = encode_sample(np.zeros((96, 160, 3), np.uint8), label, [qt], EncodeConfig(num_queries=1))
    m = enc["match"][0]
    assert (m == 1).sum() == 0 and (m[8:12, 8:24] == 255).all() and (enc["span_map"][0] >= 0).sum() == 0


@pytest.mark.unit
def test_kernel_of_perspective_quad_stays_inside() -> None:
    import cv2

    quad = np.array([[10, 10], [210, 30], [200, 50], [12, 70]], np.float32)  # left end 60 px tall, right 20 px
    kq = kernel_quad(quad, EncodeConfig())
    for p in kq:
        assert cv2.pointPolygonTest(quad, (float(p[0]), float(p[1])), False) > 0
    assert np.linalg.norm(kq[3] - kq[0]) > np.linalg.norm(kq[2] - kq[1])  # keeps the perspective


@pytest.mark.unit
def test_view_transform_keeps_labels_in_sync() -> None:
    rng = np.random.default_rng(0)
    frame, label, _ = stub_synth.overfit_scene(rng)
    # plain crop: pixels are copied exactly, quads shift by the offset
    m = np.array([[1, 0, -64], [0, 1, -32], [0, 0, 1]], np.float64)
    view, lab = apply_view(frame, label, m, (320, 320))
    assert np.array_equal(view, frame[32:352, 64:384])
    kept = {i.text: i for i in lab.instances}
    src = next(i for i in label.instances if i.text in kept)
    np.testing.assert_allclose(kept[src.text].quad, src.quad - np.array([64, 32]), atol=1e-4)
    for inst in lab.instances:  # characters outside the view are marked invisible, not dropped
        assert len(inst.chars) == len(inst.text)
        for c in inst.chars:
            if c is not None and (c.quad[:, 0].max() <= 0 or c.quad[:, 0].min() >= 320):
                assert c.vis == 0.0
    # 180 degree rotation about the centre: reading order is preserved (tl ends up bottom-right)
    c = 320.0
    r180 = np.array([[-1, 0, 2 * c], [0, -1, 2 * c], [0, 0, 1]], np.float64)
    view2, lab2 = apply_view(frame, label, r180, (640, 640))
    q0, q1 = label.instances[0].quad, lab2.instances[0].quad
    np.testing.assert_allclose(q1, 2 * c - q0, atol=1e-3)
    assert q1[0, 0] > q1[1, 0] and q1[0, 1] > q1[3, 1]
    assert np.abs(view2[100:540, 100:540].astype(int) - frame[::-1, ::-1][100:540, 100:540].astype(int)).mean() < 12


@pytest.mark.unit
def test_random_view_covers_any_angle_and_perspective() -> None:
    rng = np.random.default_rng(1)
    frame, label, _ = stub_synth.overfit_scene(rng)
    cfg = AugConfig(crop=(320, 320), p_warp=1.0, p_any_angle=1.0, p_perspective=0.5)
    angles, persp = [], 0
    for _ in range(40):
        view, lab, info = random_view(frame, label, rng, cfg)
        assert view.shape == (320, 320, 3)
        angles.append(info["angle"])
        persp += int(info["perspective"])
        for inst in lab.instances:
            assert np.isfinite(inst.quad).all()
            queries = stub_synth.sample_queries(lab, rng, 2)
            encode_sample(view, lab, queries, EncodeConfig(num_queries=2))
    assert min(angles) < -90 and max(angles) > 90 and 5 < persp < 35


@pytest.mark.unit
def test_shrink_view_is_an_upright_downscale_and_off_by_default() -> None:
    frame, label, _ = stub_synth.overfit_scene(np.random.default_rng(1))
    base = AugConfig(crop=(320, 320))
    # off by default: the sample stream is exactly the one without the option
    a = random_view(frame, label, np.random.default_rng(7), base)
    b = random_view(frame, label, np.random.default_rng(7), AugConfig(crop=(320, 320), p_shrink=0.0, shrink=(0.5, 0.6)))
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]
    cfg = AugConfig(crop=(320, 320), p_shrink=1.0, shrink=(0.6, 0.85))
    rng = np.random.default_rng(3)
    seen = 0
    for _ in range(10):
        view, lab, info = random_view(frame, label, rng, cfg)
        assert view.shape == (320, 320, 3) and info["angle"] == 0.0 and info["perspective"] == 0.0 and info["shrink"] == 1.0
        assert 0.6 <= info["scale"] <= 0.85
        queries = stub_synth.sample_queries(lab, rng, 2)
        enc = encode_sample(view, lab, queries, EncodeConfig(num_queries=2))
        if lab.instances:  # the label sits on the resampled pixels: text cells are not background-coloured
            ys, xs = np.nonzero(np.asarray(enc["char_map"]) >= 0)
            if len(ys):
                assert view[ys * 4 + 2, xs * 4 + 2].astype(np.int32).std() > 1.0

        def edges(insts: list) -> np.ndarray:
            """Left edge (tl -> bl) of every line: its length and direction."""
            return np.array([np.asarray(i.quad, np.float64)[3] - np.asarray(i.quad, np.float64)[0] for i in insts]).reshape(-1, 2)

        mine, ref = edges(lab.instances), edges(label.instances) * info["scale"]
        for e in mine:  # every surviving line is an original one scaled, not rotated
            assert np.abs(ref - e).max(1).min() < 0.3
        seen += len(lab.instances)
    assert seen > 0


@pytest.mark.unit
def test_span_dataclass_roundtrip_through_io() -> None:
    from qts.io import query_from_dict, query_to_dict

    q = np.zeros((4, 2), np.float32)
    qt = QueryTarget("ab c", [Span(quad=q, char_quads=[q, None, None, q])])
    back = query_from_dict(query_to_dict(qt))
    assert [c is None for c in back.spans[0].char_quads] == [False, True, True, False]
