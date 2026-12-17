"""Query ground truth semantics (docs/DESIGN.md section 1) on hand-built labels."""

from __future__ import annotations

import numpy as np
import pytest

from qts.synth import make_near_negatives, query_target, sample_queries, verified_negatives
from qts.synth.negatives import NEG_KINDS, get_confusables
from qts.types import CharBox, FrameLabel, TextInstance


def _line(
    text: str,
    x: float = 10,
    y: float = 10,
    w: float = 10,
    h: float = 12,
    vis: list[float] | None = None,
    track: int = 1,
    **kw: object,
) -> TextInstance:
    chars: list[CharBox | None] = []
    for i, ch in enumerate(text):
        if ch == " ":
            chars.append(None)
            continue
        x0 = x + i * w
        q = np.float32([[x0, y], [x0 + w - 1, y], [x0 + w - 1, y + h], [x0, y + h]])
        chars.append(CharBox(ch, q, 1.0 if vis is None else vis[i]))
    quad = np.float32([[x, y], [x + len(text) * w - 1, y], [x + len(text) * w - 1, y + h], [x, y + h]])
    style = dict(kw.pop("style", {}))  # type: ignore[arg-type]
    return TextInstance(text=text, chars=chars, quad=quad, track_id=track, style=style, **kw)  # type: ignore[arg-type]


@pytest.mark.unit
def test_substring_positive_all_occurrences() -> None:
    lab = FrameLabel([_line("Alpha_Wolf (T-34)", track=1), _line("Alpha_Wolf", y=40, track=2), _line("Beta", y=70, track=3)])
    t = query_target("Alpha_Wolf", lab)
    assert t.present and len(t.spans) == 2
    assert {s.track_id for s in t.spans} == {1, 2}
    sp = [s for s in t.spans if s.track_id == 1][0]
    # the span covers exactly the matched characters (x from 10 to 10 + 10*10 - 1)
    assert sp.quad[:, 0].min() == pytest.approx(10, abs=0.01)
    assert sp.quad[:, 0].max() == pytest.approx(109, abs=0.01)
    assert sum(c is not None for c in sp.char_quads) == 10


@pytest.mark.unit
def test_overlapping_and_short_queries() -> None:
    lab = FrameLabel([_line("测试测试玩家", track=1), _line("测试", y=40, track=2)])
    t = query_target("测试", lab)
    assert len(t.spans) == 3
    t1 = query_target("aa", FrameLabel([_line("aaa")]))
    assert len(t1.spans) == 2


@pytest.mark.unit
def test_near_miss_is_negative_and_case_sensitive() -> None:
    lab = FrameLabel([_line("ABCDEF")])
    assert not query_target("ABCDEX", lab).present
    assert not query_target("ABCDEX", lab).ignore_spans
    assert not query_target("abcdef", lab).present
    assert not query_target("ABCDEFG", lab).present  # screen shows a prefix only, no ellipsis


@pytest.mark.unit
def test_truncation_thresholds() -> None:
    full = "ABCDEFGHIJ"
    for n_vis, expect in ((7, "pos"), (5, "ign"), (3, "none")):
        inst = _line(full[:n_vis] + "…", truncated=True, full_text=full)
        t = query_target(full, FrameLabel([inst]))
        got = "pos" if t.present else ("ign" if t.ignore_spans else "none")
        assert got == expect, (n_vis, got)
        if t.present:
            assert sum(c is not None for c in t.spans[0].char_quads) == n_vis


@pytest.mark.unit
def test_occlusion_thresholds() -> None:
    q = "ABCDEFGHIJ"
    for n_hidden, expect in ((3, "pos"), (5, "ign"), (8, "none")):
        vis = [0.0] * n_hidden + [1.0] * (10 - n_hidden)
        t = query_target(q, FrameLabel([_line(q, vis=vis)]))
        got = "pos" if t.present else ("ign" if t.ignore_spans else "none")
        assert got == expect, (n_hidden, got)
    t = query_target(q, FrameLabel([_line(q, vis=[0.0] * 3 + [1.0] * 7)]))
    assert t.spans[0].char_quads[0] is None and t.spans[0].char_quads[5] is not None
    assert t.spans[0].coverage == pytest.approx(0.7)


@pytest.mark.unit
def test_legibility_floor_goes_to_ignore() -> None:
    q = "测试玩家01"
    tiny = _line(q, style={"char_px": [4.0] * len(q), "fade": 1.0, "opacity": 1.0})
    t = query_target(q, FrameLabel([tiny]))
    assert not t.present and t.ignore_spans
    faint = _line(q, vis=[0.2] * len(q), style={"fade": 0.2, "opacity": 0.2})
    t = query_target(q, FrameLabel([faint]))
    assert not t.present and t.ignore_spans
    ok = _line(q, style={"char_px": [12.0] * len(q), "fade": 1.0, "opacity": 1.0})
    assert query_target(q, FrameLabel([ok])).present


@pytest.mark.unit
def test_cross_line_block_cjk_and_latin() -> None:
    l0 = _line("大汉奸陈睿开拍", track=1, block_id=5, line_index=0)
    l1 = _line("现招募大汉三名", y=30, track=2, block_id=5, line_index=1, style={"wrap_sep": ""})
    lab = FrameLabel([l0, l1])
    t = query_target("开拍现招募", lab)
    assert t.present and len(t.spans) == 2
    a, b = sorted(t.spans, key=lambda s: s.instance_index)
    assert [c is not None for c in a.char_quads] == [True, True, False, False, False]
    assert [c is not None for c in b.char_quads] == [False, False, True, True, True]
    # the other separator at the break is ambiguous -> ignore
    t2 = query_target("开拍 现招募", lab)
    assert not t2.present and t2.ignore_spans
    e0 = _line("a lot of", block_id=1, line_index=0)
    e1 = _line("power here", y=30, block_id=1, line_index=1, style={"wrap_sep": " "})
    lab2 = FrameLabel([e0, e1])
    assert query_target("of power", lab2).present
    assert not query_target("ofpower", lab2).present
    # lines of different blocks never join
    f1 = _line("power here", y=30, block_id=2, line_index=1, style={"wrap_sep": " "})
    assert not query_target("of power", FrameLabel([e0, f1])).present


@pytest.mark.unit
def test_sample_queries_semantics() -> None:
    lab = FrameLabel(
        [
            _line("Alpha_Wolf (T-34)", track=1, style={"fields": [[0, 10, "name"], [11, 17, "vehicle"]]}),
            _line("Alpha_Wolf", y=40, track=2),
            _line("速度 505 km/h", y=70, track=3),
            _line("任务完成", y=100, track=4),
            _line("敌军摧毁了我方的战区", y=130, track=5, block_id=1, line_index=0),
            _line("我方将失去大量分数", y=150, track=6, block_id=1, line_index=1, style={"wrap_sep": ""}),
        ]
    )
    rng = np.random.default_rng(0)
    qs = sample_queries(lab, rng, 12)
    assert len(qs) == 12
    assert len({q.text for q in qs}) == 12
    n_pos = sum(q.present for q in qs)
    assert 4 <= n_pos <= 8
    for q in qs:
        assert q.text == q.text.strip() and q.text and len(q.text) <= 64
        ref = query_target(q.text, lab)
        if q.neg_kind is None:
            assert q.present or q.ignore_spans
            assert len(ref.spans) == len(q.spans)
        else:
            assert q.neg_kind in NEG_KINDS + ("truncated",)
            assert not ref.spans and not ref.ignore_spans
            assert all(q.text not in i.text for i in lab.instances)
    # reproducible
    qs2 = sample_queries(lab, np.random.default_rng(0), 12)
    assert [q.text for q in qs] == [q.text for q in qs2]


@pytest.mark.unit
def test_failed_multi_edit_keeps_one_edit_variant_positive(monkeypatch: pytest.MonkeyPatch) -> None:
    """When _multi_edit cannot push a variant far enough, the one-edit variant must not become a negative."""
    import qts.synth.queries as Q

    import qts.synth.text as T

    monkeypatch.setattr(Q, "_multi_edit", lambda *a, **k: None)

    # the corpus-backed character pool may be empty without data files; any small pool will do here
    ts = T.get_text_source()
    zh = list("大太犬天夫未末己已日目白千干土士人入八今令")
    monkeypatch.setattr(ts, "hanzi", zh)
    monkeypatch.setattr(ts, "hanzi_p", np.full(len(zh), 1 / len(zh)))
    lab = FrameLabel([_line("Alpha_Wolf_Leader", track=1), _line("Bravo_Squadron_Nine", y=40, track=2)])
    on_screen = [i.text for i in lab.instances]
    n_checked = 0
    for seed in range(20):
        qs = Q.sample_queries(lab, np.random.default_rng(seed), 8, fuzzy_min_len=6, multi_edit_frac=1.0)
        for q in qs:
            if q.neg_kind is None or len(q.text) < 7:  # sources shorter than fuzzy_min_len stay negatives
                continue
            for t in on_screen:
                L = len(q.text)
                one_edit = any(
                    Q.edit_distance(q.text, t[a : a + n]) == 1
                    for n in (L - 1, L, L + 1)
                    for a in range(max(len(t) - n + 1, 0))
                )
                assert not one_edit, (q.text, q.neg_kind, t)
            n_checked += 1
    assert n_checked > 0


@pytest.mark.unit
def test_sample_queries_empty_frame() -> None:
    qs = sample_queries(FrameLabel([]), np.random.default_rng(1), 5)
    assert len(qs) == 5 and all(not q.present and q.neg_kind for q in qs)


@pytest.mark.unit
def test_make_near_negatives_api() -> None:
    rng = np.random.default_rng(3)
    src = "测试玩家01"
    negs = make_near_negatives(src, rng, 10, forbid=[src, "别的行文字"])
    assert negs and len({n for n, _ in negs}) == len(negs)
    for n, kind in negs:
        assert n != src and kind in NEG_KINDS and n not in src
    only = make_near_negatives("Alpha_Wolf", rng, 5, kinds=["swap"])
    assert all(k == "swap" for _, k in only)
    lab = FrameLabel([_line("Alpha_Wolf"), _line("Alpha_Wolf1", y=40)])
    for q in verified_negatives("Alpha_Wolf", lab, rng, 8):
        assert not query_target(q.text, lab).ignore_spans and q.text not in ("Alpha_Wolf", "Alpha_Wolf1")


@pytest.mark.unit
def test_confusables_exclude_homoglyphs() -> None:
    conf = get_confusables()
    assert "А" not in conf.neighbors("A")  # Cyrillic А looks identical
    assert "Ａ" not in conf.neighbors("A")  # fullwidth form
    assert conf.neighbors("己") or conf.neighbors("末")  # real shape neighbours exist
