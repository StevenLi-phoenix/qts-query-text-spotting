"""The synthetic generator only produces characters the query-side GlyphRenderer can draw."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from qts.data.glyphs import GlyphRenderer, can_render, default_renderer
from qts.synth import SynthConfig, SynthGenerator, make_near_negatives, sample_queries
from qts.synth.fonts import FontBank
from qts.synth.negatives import Confusables
from qts.synth.render import UNRENDERABLE_DROPPED, resolve_fonts
from qts.synth.text import TextSource, clean_text

# Seen in the training log: lookalike symbols from the confusables file, CJK extension B/C, newer CJK, Tibetan.
BAD = "\U0001d206\U0001d22a\U0002b359\U0002b6de\U00009ff3\U00000f3a"


def _cfg(tmp_path: Path, corpus: dict[str, str]) -> SynthConfig:
    root = tmp_path / "data"
    (root / "corpus").mkdir(parents=True)
    for name, body in corpus.items():
        (root / "corpus" / name).write_text(body, encoding="utf-8")
    return SynthConfig(data_root=root, cache_dir=tmp_path / "cache")


@pytest.mark.unit
def test_bad_set_really_is_unrenderable() -> None:
    r = default_renderer()
    assert all(not r.covers(c) for c in BAD)
    assert all(r.covers(c) for c in "aZ9 国あЖ，…")
    assert can_render("hello 世界") and not can_render("ok" + BAD[0])
    # covers() and render() agree: uncovered characters are exactly those drawn as the bit pattern
    fresh = GlyphRenderer()
    for c in BAD + "a国":
        assert fresh.covers(c) == (not np.array_equal(fresh.render(c), fresh._pattern(c)))


@pytest.mark.unit
def test_corpus_lines_with_unrenderable_chars_are_resampled(tmp_path: Path) -> None:
    good = [f"正常标题{i:03d}" for i in range(40)]
    lines = [f"坏{BAD[i % len(BAD)]}标题{i:03d}" for i in range(60)] + good  # 60 % of the lines are bad
    cfg = _cfg(tmp_path, {"zh_wiki_titles.txt": "\n".join(lines) + "\n", "zh_danmaku.txt": "\n".join(lines) + "\n"})
    src = TextSource(cfg)
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(600):
        for s in (src.zh_phrase(rng, 14), src.title(rng, 14), src.player_name(rng), *(x.text for x in src.any_text(rng, 14))):
            assert can_render(s), s
            seen.add(s)
    assert any(s.startswith("正常标题") for s in seen)  # the good lines still come through
    assert src.filter_stats["rejected"] > 0 and src.filter_stats["checked"] > src.filter_stats["rejected"]


@pytest.mark.unit
def test_hanzi_list_is_filtered(tmp_path: Path) -> None:
    rows = [f"{c}\t{100 - i}" for i, c in enumerate("的一是" + BAD + "不了")]
    cfg = _cfg(tmp_path, {"hanzi_freq.tsv": "\n".join(rows) + "\n"})
    src = TextSource(cfg)
    assert set(src.hanzi) == set("的一是不了") and abs(src.hanzi_p.sum() - 1.0) < 1e-9
    rng = np.random.default_rng(1)
    assert all(can_render(src.hanzi_str(rng, 8) + src.hanzi_char(rng)) for _ in range(200))


@pytest.mark.unit
def test_builtin_fallback_material_is_renderable() -> None:
    from qts.synth import text as T

    pool = [T._FALLBACK_HANZI, *T._FALLBACK_UI, *T._FALLBACK_SENT, *T._EN_WORDS, *T._RU_WORDS, *T._JA_WORDS, *T._NAME_DECOR, *T._UNITS]
    pool += [f.format("AB") for f in T._CLAN_FMT]
    assert [s for s in pool if not can_render(s)] == []


@pytest.mark.unit
def test_confusables_and_negatives_never_introduce_unrenderable_chars(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, {"confusables_latin_misc.txt": f"a {BAD[0]} {BAD[1]} b\nO 0 {BAD[2]}\n国 {BAD[3]} 囯\n"})
    conf = Confusables(cfg)
    assert BAD[0] in conf.map["a"]  # the raw map still has them ...
    assert all(can_render(c) for c in conf.neighbors("a") + conf.neighbors("O") + conf.neighbors("国"))  # ... neighbors() does not
    assert conf.neighbors("a") == ["b"]
    rng = np.random.default_rng(2)
    n = 0
    for text in ("abcOa0", "国国a", "Hello World", "测试玩家01"):
        for kind in ("confusable", "substitute", "insert", "random", "other_image"):
            for s, _ in make_near_negatives(text, rng, 4, kinds=[kind], cfg=cfg, max_tries=40):
                assert can_render(s), (kind, s)
                n += 1
    assert n > 50


@pytest.mark.unit
def test_negatives_keep_unrenderable_chars_of_the_source_text() -> None:
    # evaluators build negatives of real on-screen text; only characters the edit introduces are checked
    text = "AB" + BAD[0] + "CD"
    out = make_near_negatives(text, np.random.default_rng(3), 3, kinds=["swap", "delete"])
    assert out and all(BAD[0] in s for s, _ in out if len(s) >= 4)


@pytest.mark.unit
def test_resolve_fonts_drops_what_the_query_side_cannot_draw() -> None:
    bank = FontBank(SynthConfig(), "train")
    r = default_renderer()
    # a character that some synth font can draw but the query glyph stack cannot (the reviewed mismatch)
    ch, fe = next((c, e) for c in "\U0002b359\U0002b6de\U0002b244" for e in bank.entries if bank.has(e, c))
    assert not r.covers(ch)
    UNRENDERABLE_DROPPED.clear()
    t, fonts = resolve_fonts(bank, np.random.default_rng(0), "ab" + ch + "cd", fe, [fe])
    assert ch not in t and len(t) == len(fonts) and UNRENDERABLE_DROPPED[ch] == 1


@pytest.mark.unit
def test_generated_frames_and_queries_are_renderable() -> None:
    gen = SynthGenerator(SynthConfig(), split="train")
    UNRENDERABLE_DROPPED.clear()
    n_inst = n_q = 0
    for seed in range(5000, 5030):
        lab = gen.generate(np.random.default_rng(seed), 1).labels[0]
        for inst in lab.instances:
            assert can_render(inst.text) and can_render(inst.full_text or ""), inst.text
            n_inst += 1
        for q in sample_queries(lab, np.random.default_rng(seed + 1), k=6):
            assert can_render(q.text), q.text
            n_q += 1
    assert n_inst > 300 and n_q > 150
    assert sum(UNRENDERABLE_DROPPED.values()) == 0, "the text sources should already resample such strings"
    assert can_render(clean_text("正常 text"))
