from __future__ import annotations

import logging

import numpy as np
import pytest

from qts.data.glyphs import GlyphRenderer, clip_query, has_ink
from qts.model.config import GLYPH_SIZE, MAX_QUERY_LEN


@pytest.fixture(scope="module")
def renderer() -> GlyphRenderer:
    return GlyphRenderer()


@pytest.mark.unit
def test_shape_dtype_and_determinism(renderer: GlyphRenderer) -> None:
    a = renderer.render("睿")
    assert a.shape == (GLYPH_SIZE, GLYPH_SIZE) and a.dtype == np.uint8 and a.max() > 128
    assert np.array_equal(a, GlyphRenderer().render("睿"))  # a fresh renderer gives the same bitmap
    batch = renderer.render_many("大汉奸 A")
    assert batch.shape == (5, GLYPH_SIZE, GLYPH_SIZE)


@pytest.mark.unit
@pytest.mark.parametrize("a,b", [("大", "太"), ("未", "末"), ("己", "已"), ("日", "目"), ("O", "0"), ("l", "I"), (".", "。"), ("o", "O")])
def test_confusable_glyphs_differ(renderer: GlyphRenderer, a: str, b: str) -> None:
    ga, gb = renderer.render(a).astype(np.int32), renderer.render(b).astype(np.int32)
    assert np.abs(ga - gb).sum() > 255 * 4, f"{a!r} and {b!r} render (almost) identically"


@pytest.mark.unit
def test_space_is_blank_and_counts_as_character(renderer: GlyphRenderer) -> None:
    assert not has_ink(" ") and not has_ink("　") and has_ink("a")
    assert renderer.render(" ").max() == 0


@pytest.mark.unit
def test_uncovered_character_gets_logged_deterministic_fallback(renderer: GlyphRenderer, caplog: pytest.LogCaptureFixture) -> None:
    ch = "\U000F1234"  # private use plane: no font has it
    with caplog.at_level(logging.WARNING, logger="qts.data.glyphs"):
        g = renderer.render(ch)
    assert g.max() == 255 and renderer.stats["fallback_pattern"] >= 1
    assert any("fallback" in r.message for r in caplog.records)
    other = renderer.render("\U000F1235")
    assert not np.array_equal(g, other)  # different missing characters stay distinguishable
    assert np.array_equal(g, GlyphRenderer().render(ch))


@pytest.mark.unit
def test_covers_matches_render_and_fallback_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    r = GlyphRenderer()
    bad = "\U0001d206"  # in no font of the stack
    assert r.covers("a") and r.covers("国") and r.covers(" ") and not r.covers(bad)
    assert r.uncovered("a" + bad + "b" + bad) == [bad, bad]
    with caplog.at_level(logging.WARNING, logger="qts.data.glyphs"):
        for _ in range(3):
            r._cache.clear()  # force the uncached path again
            r.render(bad)
    assert len([m for m in caplog.records if "no font covers" in m.message]) == 1  # once per character
    summ = r.summary()
    assert summ["fallback_chars"] == 1 and summ["fallback_pattern"] == 3


@pytest.mark.unit
def test_non_cjk_scripts_have_glyphs(renderer: GlyphRenderer) -> None:
    for ch in "Жñก😀→♥한の":
        assert renderer.render(ch).max() > 0, ch


@pytest.mark.unit
def test_long_query_is_truncated_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    text = "字" * (MAX_QUERY_LEN + 9)
    with caplog.at_level(logging.WARNING, logger="qts.data.glyphs"):
        out = clip_query(text)
    assert len(out) == MAX_QUERY_LEN == 64
    assert any("truncated" in r.message for r in caplog.records)
    assert clip_query("short") == "short"


@pytest.mark.unit
def test_font_root_env_moves_system_paths_and_keeps_the_fingerprint(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    import os
    import shutil

    from qts.data.glyphs import DEFAULT_FONT_STACK, font_root_path

    monkeypatch.delenv("QTS_FONT_ROOT", raising=False)
    assert font_root_path("/usr/share/fonts/a/b.ttf") == "/usr/share/fonts/a/b.ttf"
    monkeypatch.setenv("QTS_FONT_ROOT", str(tmp_path))
    assert font_root_path("/usr/share/fonts/a/b.ttf") == str(tmp_path / "a" / "b.ttf")
    assert font_root_path("/opt/fonts/x.ttf") == "/opt/fonts/x.ttf"  # only the system tree moves
    # a byte-identical copy of the stack under another root keeps the fingerprint (hash of names, sizes, content)
    src_root = os.environ.get("QTS_FONT_ROOT_UNDER_TEST", "/usr/share/fonts")
    first = DEFAULT_FONT_STACK[0][0].replace("/usr/share/fonts", src_root, 1)
    if not os.path.exists(first):
        pytest.skip("glyph fonts not installed here")
    monkeypatch.setenv("QTS_FONT_ROOT", src_root)
    want = GlyphRenderer().fingerprint()
    for path, _ in DEFAULT_FONT_STACK:
        src = path.replace("/usr/share/fonts", src_root, 1)
        if os.path.exists(src):
            dst = tmp_path / os.path.relpath(path, "/usr/share/fonts")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    monkeypatch.setenv("QTS_FONT_ROOT", str(tmp_path))
    assert GlyphRenderer().fingerprint() == want
