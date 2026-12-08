"""Caption category (big / long / rotated lines): size and angle targets, label fidelity, queries."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from qts.synth import SynthConfig, SynthGenerator, sample_queries
from qts.synth.captions import CATEGORIES, caption
from qts.synth.layouts import Ctx, make_theme
from qts.synth.scene import render_frame
from qts.types import CharBox, FrameLabel, TextInstance

W, H = 1280, 720


def _geo(inst: TextInstance) -> tuple[float, float, float]:
    q = np.asarray(inst.quad, np.float64)
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    t = q[1] - q[0]
    return float(h), float(w), float(math.degrees(math.atan2(t[1], t[0])) % 360)


@pytest.fixture(scope="module")
def gen() -> SynthGenerator:
    g = SynthGenerator(SynthConfig(clean=True, p_text_blur=0.0), split="train")
    g._init()
    return g


def _ctx(gen: SynthGenerator, seed: int) -> Ctx:
    assert gen._bank is not None and gen._src is not None
    ctx = Ctx(cfg=gen.cfg, rng=np.random.default_rng(seed), bank=gen._bank, src=gen._src, W=W, H=H, bg_small=np.zeros((36, 64, 3), np.float32))
    ctx.theme = make_theme(ctx)
    return ctx


def _captions(gen: SynthGenerator, cat: str, n: int, seed0: int = 0):
    out = []
    for s in range(seed0, seed0 + n):
        ctx = _ctx(gen, s)
        for el in caption(ctx, cat):
            out.append(el)
    return out


BG = 128  # mid grey: black and white strokes and fills all differ from it


def _render_black(el) -> tuple[np.ndarray, TextInstance]:
    frame, lab = render_frame([el], np.full((H, W, 3), BG, np.uint8), 0.0)
    insts = [i for i in lab.instances if i.kind == "caption"]
    assert len(insts) == 1
    return frame, insts[0]


@pytest.mark.unit
@pytest.mark.parametrize("cat", CATEGORIES)
def test_category_size_length_angle(gen: SynthGenerator, cat: str) -> None:
    els = _captions(gen, cat, 40)
    assert len(els) >= 36
    ok = 0
    for el in els:
        _, inst = _render_black(el)
        h, w, ang = _geo(inst)
        dev = min(ang, 360 - ang)
        near90 = 60 <= ang <= 120 or 240 <= ang <= 300
        n = len(inst.text)
        assert 1 <= n <= 64
        if cat == "xl":
            good = 85 <= h <= 170
        elif cat == "l":
            good = 60 <= h <= 95
        elif cat == "long":
            good = 33 <= n <= 64 and w <= 1280 * 1.01
        elif cat == "wide":
            good = n <= 32 and w >= 500
        elif cat == "rot90":
            good = near90 and 17 <= h <= 130 and w <= 720
        else:
            good = dev > 15 and not near90 and 17 <= h <= 130
        ok += good
    assert ok >= 0.85 * len(els), (cat, ok, len(els))


@pytest.mark.unit
@pytest.mark.parametrize("cat", ["xl", "long", "rot90", "rot"])
def test_caption_quads_fit_ink(gen: SynthGenerator, cat: str) -> None:
    """Clean render over mid grey: char quads cover the ink + stroke and sit tight on it (big, long, rotated)."""
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    checked = 0
    for el in _captions(gen, cat, 40, 100):
        m = el.motion
        if m.vel != (0.0, 0.0) or m.fade is not None or m.flip_axis:
            continue
        frame, inst = _render_black(el)
        st = inst.style
        if st.get("shadow") or st.get("glow") or st.get("mode") == "gray_black" or st.get("shear"):
            continue  # shadow / glow / bar ink lies outside the box by contract
        vis = [c.vis for c in inst.chars if c is not None]
        if min(vis) < 0.99:
            continue  # partly outside the frame
        ink = np.abs(frame.astype(np.int16) - BG).max(axis=2) > 6
        polys = np.zeros(ink.shape, np.uint8)
        for c in inst.chars:
            if c is not None:
                cv2.fillPoly(polys, [np.round(c.quad).astype(np.int32)], 1)
        polys = cv2.dilate(polys, np.ones((3, 3), np.uint8))
        recall = (ink & (polys > 0)).sum() / max(1, ink.sum())
        assert recall >= 0.97, (cat, recall, inst.text)
        ys, xs = np.nonzero(ink)
        pts = np.stack([xs, ys], 1).astype(np.float32) + 0.5
        slacks = []
        for c in inst.chars:
            if c is None:
                continue
            Hm = cv2.getPerspectiveTransform(c.quad.astype(np.float32), unit)
            uv = cv2.perspectiveTransform(pts[None], Hm)[0]
            sel = (uv[:, 0] > -0.08) & (uv[:, 0] < 1.08) & (uv[:, 1] > -0.08) & (uv[:, 1] < 1.08)
            if sel.sum() < 3:
                continue
            u0, v0 = uv[sel].min(axis=0)
            u1, v1 = uv[sel].max(axis=0)
            wq = np.linalg.norm(c.quad[1] - c.quad[0])
            hq = np.linalg.norm(c.quad[3] - c.quad[0])
            slacks.append(max(u0 * wq, (1 - u1) * wq, v0 * hq, (1 - v1) * hq))
        assert slacks and float(np.median(slacks)) <= 2.0, (cat, np.median(slacks), inst.text)
        checked += 1
    assert checked >= 6, f"only {checked} usable {cat} captions"


@pytest.mark.unit
@pytest.mark.parametrize("cat", ["xl", "long", "rot90", "rot"])
def test_partial_visibility_out_of_frame(gen: SynthGenerator, cat: str) -> None:
    """vis of a char = the in-frame share of its quad: 0 outside, 1 inside, in between across the edge."""
    done = 0
    for el in _captions(gen, cat, 30, 200):
        m = el.motion
        if m.fade is not None or m.flip_axis:
            continue
        m.vel, m.scale_rate, m.kind, m.integer_pos = (0.0, 0.0), 0.0, "static", True
        for edge in ("right", "bottom"):
            m.pos0 = (float(W - 30), float(H / 2)) if edge == "right" else (float(W / 2), float(H - 20))
            _, lab = render_frame([el], np.full((H, W, 3), BG, np.uint8), 0.0)
            insts = [i for i in lab.instances if i.kind == "caption"]
            if not insts:
                continue
            for c in (c for c in insts[0].chars if c is not None):
                mask = np.zeros((H + 400, W + 400), np.uint8)  # room for quads beyond the frame
                q = np.round(c.quad + 200).astype(np.int32)
                cv2.fillPoly(mask, [q], 1)
                total = int(mask.sum())
                cq = np.asarray(c.quad)
                if min(np.linalg.norm(cq[1] - cq[0]), np.linalg.norm(cq[3] - cq[0])) < 8:
                    continue  # the label samples a 4x4 grid per glyph box: too coarse to check on slivers
                if total < 16:
                    continue
                inside = int(mask[200 : 200 + H, 200 : 200 + W].sum())
                frac = inside / total
                assert abs(c.vis - frac) <= 0.2, (cat, edge, c.char, c.vis, frac)
                if frac == 0.0:
                    assert c.vis < 0.05
                if frac == 1.0:
                    assert c.vis > 0.95
            vs = [c.vis for c in insts[0].chars if c is not None]
            if min(vs) < 0.05 and max(vs) > 0.95:
                done += 1
    assert done >= 1, "no sample straddled the frame edge"


def _long_label(n: int, rotated: bool = False) -> FrameLabel:
    text = ("word " * 40)[:n].strip()
    text = text[:-1] + "x" if len(text) == n and text.endswith(" ") else text
    chars: list[CharBox | None] = []
    w, h = 12.0, 30.0
    for i, ch in enumerate(text):
        if ch == " ":
            chars.append(None)
            continue
        q = np.float32([[10 + i * w, 100], [10 + (i + 1) * w - 1, 100], [10 + (i + 1) * w - 1, 100 + h], [10 + i * w, 100 + h]])
        chars.append(CharBox(ch, q, 1.0))
    quad = np.float32([[10, 100], [10 + len(text) * w - 1, 100], [10 + len(text) * w - 1, 130], [10, 130]])
    return FrameLabel([TextInstance(text=text, chars=chars, quad=quad, track_id=1, kind="caption", style={"char_px": [30.0] * len(text), "opacity": 1.0})])


@pytest.mark.unit
def test_sample_queries_long_lines() -> None:
    """A 64-char line gives whole-line and substring queries; a longer line never gives a query over 64 chars."""
    lab = _long_label(64)
    line = lab.instances[0].text
    whole = sub = 0
    for s in range(30):
        for q in sample_queries(lab, np.random.default_rng(s), 8):
            assert len(q.text) <= 64
            if q.present:
                whole += q.text == line
                sub += (q.text != line) and q.text in line and len(q.text) >= 20
    assert whole >= 3 and sub >= 3, (whole, sub)
    lab2 = _long_label(90)
    n_pos = 0
    for s in range(30):
        for q in sample_queries(lab2, np.random.default_rng(s), 8):
            assert len(q.text) <= 64, "no query longer than the model's limit"
            n_pos += q.present
    assert n_pos >= 5


@pytest.mark.unit
def test_sample_queries_on_generated_long_captions(gen: SynthGenerator) -> None:
    got_whole = got_sub = 0
    for el in _captions(gen, "long", 15, 300):
        m = el.motion
        m.fade = None
        _, inst = _render_black(el)
        lab = FrameLabel([inst])
        for s in range(6):
            for q in sample_queries(lab, np.random.default_rng(s), 6):
                assert len(q.text) <= 64
                if q.present:
                    for sp in q.spans:
                        assert sp.quad.shape == (4, 2) and np.all(np.isfinite(sp.quad))
                    got_whole += q.text == inst.text
                    got_sub += q.text != inst.text and len(q.text) >= 8
    assert got_whole >= 3 and got_sub >= 3, (got_whole, got_sub)


@pytest.mark.unit
def test_full_scene_has_captions_and_small_text() -> None:
    """The caption layer is additive: game-UI small text is still there in every clip."""
    cfg = SynthConfig(clean=True)
    cfg.caption_probs = {k: 1.0 for k in cfg.caption_probs}
    g = SynthGenerator(cfg, split="train")
    clip = g.generate(np.random.default_rng(4), 1)
    kinds = [i.kind for i in clip.labels[0].instances]
    assert "caption" in kinds and any(k != "caption" for k in kinds)
    assert clip.meta["stats"].get("caption:xl", 0) >= 1
    small = [i for i in clip.labels[0].instances if _geo(i)[0] < 20]
    assert len(small) >= 3
