"""Matching logic of the OCR baseline on hand-made OCR lines (no OCR engine needed)."""

from __future__ import annotations

import numpy as np
import pytest
from qts_eval_helpers import item, pos, rect

from qts.eval.baseline_ocr import build_predictions, detect, fit_align, line_chars, match_line, wrap_chains
from qts.eval.geometry import iou_matrix, quad_poly
from qts.eval.ocr_worker import _starts, merge_lines

pytestmark = pytest.mark.unit
Q = "大汉奸陈睿开拍 现招募大汉三名"


def make_line(
    text: str,
    x: float = 100.0,
    y: float = 50.0,
    cw: float = 20.0,
    h: float = 20.0,
    angle: float = 0.0,
    conf: float = 0.99,
    boxes: bool = True,
) -> dict:
    """OCR line of equal-width characters; quad and char boxes rotated by ``angle`` degrees about (x, y)."""
    a = np.deg2rad(angle)
    r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def tr(p):  # rotate a point given relative to the line origin
        return (r @ np.asarray(p, dtype=float)) + [x, y]

    n = len(text)
    quad = [tr([0, 0]), tr([n * cw, 0]), tr([n * cw, h]), tr([0, h])]
    chars = (
        [
            {
                "c": c,
                "s": conf,
                "quad": [
                    tr([i * cw, 0]).tolist(),
                    tr([(i + 1) * cw, 0]).tolist(),
                    tr([(i + 1) * cw, h]).tolist(),
                    tr([i * cw, h]).tolist(),
                ],
            }
            for i, c in enumerate(text)
        ]
        if boxes
        else None
    )
    return {"text": text, "score": conf, "quad": [q.tolist() for q in quad], "chars": chars}


def box_of(d) -> tuple[float, float, float, float]:
    q = np.asarray(d.quad)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def test_fit_align_exact_substitution_and_missing_char() -> None:
    assert fit_align("abc", "xxabcxx", [1.0] * 7) == (2, 5, 0, 0.0)
    s, e, edits, cost = fit_align("abcd", "xxabxdxx", [1.0] * 8)  # c -> x
    assert (s, e, edits) == (2, 6, 1) and cost == pytest.approx(1.0)
    s, e, edits, cost = fit_align("abcd", "xxabdxx", [1.0] * 7)  # c missing
    assert edits == 1 and (s, e) == (2, 5)
    # an unsure OCR character costs less than a confident different one
    conf = [1.0, 1.0, 0.4, 1.0, 1.0]
    assert fit_align("abcd", "abxd", conf[:4])[3] == pytest.approx(0.4)


def test_match_line_ratio_and_limits() -> None:
    chars = list("xx" + Q.replace(" ", "") + "yy")
    conf = [0.99] * len(chars)
    ((s, e, ratio, mc),) = match_line(Q.replace(" ", ""), chars, conf)
    assert (s, e) == (2, 2 + 14) and ratio == pytest.approx(1.0)
    # one wrong character the OCR is sure about (conf .99): cost .99 of 14
    wrong = list(chars)
    wrong[5] = "X"
    ((s, e, ratio, _),) = match_line(Q.replace(" ", ""), wrong, conf)
    assert ratio == pytest.approx(1 - 0.99 / 14)
    # 3 wrong characters out of 14 is still above 0.5 ... but exact mode refuses it
    for i in (4, 6, 8):
        wrong[i] = "X"
    assert len(match_line(Q.replace(" ", ""), wrong, conf)) == 1
    assert match_line(Q.replace(" ", ""), wrong, conf, exact=True) == []
    # unrelated text, and short queries must match exactly
    assert match_line("陈睿开拍", list("今天天气不错"), [1.0] * 6) == []
    assert match_line("陈睿", list("陈主"), [1.0, 1.0]) == []
    # two occurrences in one line
    two = list("abcd--abcd")
    assert len(match_line("abcd", two, [1.0] * 10)) == 2


def test_detect_crops_to_the_matched_characters() -> None:
    line = make_line("玩家：大汉奸陈睿开拍现招募大汉三名（九七战）", x=100, y=50, cw=20, h=20)
    (d,) = detect([line], Q)
    x0, y0, x1, y1 = box_of(d)
    # prefix of 3 chars before the name, 14 characters of the name, then the vehicle in brackets
    assert (x0, x1) == pytest.approx((100 + 3 * 20, 100 + 17 * 20)) and (y0, y1) == pytest.approx((50, 70))
    assert d.score == pytest.approx(0.99)  # ratio 1.0 x character confidence
    # the quad is in reading order: tl, tr, br, bl
    q = np.asarray(d.quad)
    assert q[0, 0] < q[1, 0] and q[0, 1] < q[3, 1]


def test_detect_rotated_line_and_missing_char_boxes() -> None:
    line = make_line("ab" + Q.replace(" ", "") + "cd", x=300, y=200, angle=30)
    (d,) = detect([line], Q)
    gt = np.asarray(
        make_line(
            Q.replace(" ", ""),
            x=300 + 2 * 20 * np.cos(np.deg2rad(30)),
            y=200 + 2 * 20 * np.sin(np.deg2rad(30)),
            angle=30,
        )["quad"]
    )
    assert iou_matrix([quad_poly(d.quad)], [quad_poly(gt)])[0, 0] > 0.99
    # without per-character boxes the width is spread by character weight (all CJK: still exact)
    noboxes = make_line("ab" + Q.replace(" ", "") + "cd", boxes=False)
    (d2,) = detect([noboxes], Q)
    cs, ss, ext = line_chars(noboxes)
    assert len(cs) == len(ext) == 18 and ext[0][0] == 0.0 and ext[-1][1] == pytest.approx(1.0)
    assert box_of(d2)[0] > 100  # cropped away from the line start ("ab" has weight .55 each)


def test_detect_wrapped_paragraph_gives_one_quad_per_line() -> None:
    qn = Q.replace(" ", "")
    l1 = make_line(qn[:7], x=100, y=50)
    l2 = make_line(qn[7:], x=100, y=74)  # directly below, same size
    dets = detect([l1, l2], Q)
    assert len(dets) == 2 and all(
        d.score == pytest.approx(0.99) for d in dets
    )  # one quad per line, full-match score
    assert sorted(round(box_of(d)[1]) for d in dets) == [50, 74]
    assert (
        detect([l1, l2], Q, cross_line=False)
        and max(d.score for d in detect([l1, l2], Q, cross_line=False)) < 0.6
    )
    # lines that are not stacked are not joined
    far = make_line(qn[7:], x=100, y=300)
    assert max(d.score for d in detect([l1, far], Q)) < 0.6
    assert wrap_chains([l1, far]) == []
    assert [1] in [c[1:] for c in wrap_chains([l1, l2])]


def test_build_predictions_ms_convention() -> None:
    its = [
        item("a.png", [pos(Q, [rect(0, 0, 10, 10)]), pos("zzz", [rect(0, 0, 10, 10)])]),
        item("b.png", [pos(Q, [rect(0, 0, 1, 1)])]),
    ]
    raw = {"a.png": {"image": "a.png", "ms": 100.0, "lines": [make_line(Q.replace(" ", ""))]}}
    lines = build_predictions(its, raw)
    by = {(ln.image, ln.query): ln for ln in lines}
    assert len(by[("a.png", Q)].dets) == 1 and by[("a.png", "zzz")].dets == []
    assert (
        by[("a.png", Q)].ms >= 100.0 and by[("a.png", "zzz")].ms == 0.0
    )  # frame time sits on the first line only
    assert by[("b.png", Q)].dets == []  # image the worker never saw


def test_tile_helpers() -> None:
    assert _starts(1280, 640, 96) == [0, 544, 640] or _starts(1280, 640, 96)[-1] == 640
    assert _starts(300, 640, 96) == [0]
    a = make_line("大汉奸", x=100, y=50)
    b = make_line("大汉奸", x=102, y=51)  # same line seen by two tiles
    c = make_line("其他文字", x=400, y=50)
    assert len(merge_lines([a, b, c])) == 2
