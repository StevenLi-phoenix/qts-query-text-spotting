"""SynthGenerator contract, reproducibility, splits, label consistency and ink fidelity."""

from __future__ import annotations

import pickle

import cv2
import numpy as np
import pytest

from qts.synth import SynthConfig, SynthGenerator, sample_queries
from qts.synth.fonts import FontBank
from qts.synth.layouts import text_layer
from qts.synth.motion import Motion, Tween
from qts.synth.render import TextStyle, render_line, resolve_fonts
from qts.synth.scene import Element, LineInfo, render_frame
from qts.types import ClipSample


@pytest.fixture(scope="module")
def gen() -> SynthGenerator:
    return SynthGenerator(SynthConfig(), split="train")


@pytest.mark.unit
@pytest.mark.parametrize("T", [1, 3])
def test_generate_contract(gen: SynthGenerator, T: int) -> None:
    clip = gen.generate(np.random.default_rng(11), T=T)
    assert isinstance(clip, ClipSample)
    assert clip.frames.shape == (T, 720, 1280, 3) and clip.frames.dtype == np.uint8
    assert len(clip.labels) == T
    for lab in clip.labels:
        ids = [i.track_id for i in lab.instances]
        assert len(ids) == len(set(ids)), "track ids unique within a frame"
        for inst in lab.instances:
            assert len(inst.chars) == len(inst.text)
            assert inst.text == inst.text.strip() and inst.text
            for ch, cb in zip(inst.text, inst.chars):
                if ch.isspace():
                    assert cb is None
                else:
                    assert cb is not None and cb.char == ch
                    assert cb.quad.shape == (4, 2) and np.all(np.isfinite(cb.quad))
                    assert 0.0 <= cb.vis <= 1.0
            assert inst.quad.shape == (4, 2)
            if inst.truncated:
                assert inst.full_text and inst.text.rstrip("….") and inst.full_text.startswith(inst.text.rstrip("….").rstrip())


@pytest.mark.unit
def test_reproducible(gen: SynthGenerator) -> None:
    a = gen.generate(np.random.default_rng(5), T=2)
    b = SynthGenerator(SynthConfig(), split="train").generate(np.random.default_rng(5), T=2)
    assert np.array_equal(a.frames, b.frames)
    assert [[i.text for i in lab.instances] for lab in a.labels] == [[i.text for i in lab.instances] for lab in b.labels]
    qa = sample_queries(a.labels[0], np.random.default_rng(1), 6)
    qb = sample_queries(b.labels[0], np.random.default_rng(1), 6)
    assert [q.text for q in qa] == [q.text for q in qb]


@pytest.mark.unit
def test_picklable_for_workers(gen: SynthGenerator) -> None:
    g2 = pickle.loads(pickle.dumps(gen))
    clip = g2.generate(np.random.default_rng(2), T=1)
    assert clip.frames.shape[0] == 1


@pytest.mark.unit
def test_tracks_stable_across_frames(gen: SynthGenerator) -> None:
    for seed in range(3):
        clip = gen.generate(np.random.default_rng(100 + seed), T=4)
        by_track: dict[int, list[str]] = {}
        for lab in clip.labels:
            for inst in lab.instances:
                by_track.setdefault(inst.track_id, []).append(inst.text)
        multi = [v for v in by_track.values() if len(v) > 1]
        assert multi, "some lines persist over the clip"
        # text of a track only changes for HUD counters (numbers)
        for v in multi:
            if len(set(v)) > 1:
                assert all(any(c.isdigit() for c in t) for t in v)


@pytest.mark.unit
def test_heldout_uses_heldout_fonts_only() -> None:
    cfg = SynthConfig()
    held = {e.family for e in FontBank(cfg, "heldout").entries}
    train = {e.family for e in FontBank(cfg, "train").entries}
    g = SynthGenerator(cfg, split="heldout")
    for seed in range(3):
        clip = g.generate(np.random.default_rng(seed), T=1)
        for inst in clip.labels[0].instances:
            fams = set(inst.style.get("font", []))
            assert fams <= held, fams - held
            assert not (fams & (train - held))


def _render_single(text: str, motion: Motion, style: TextStyle, bank: FontBank) -> tuple[np.ndarray, object]:
    rng = np.random.default_rng(0)
    font = next(e for e in bank.zh_good if e.category == "sans")
    t, fonts = resolve_fonts(bank, rng, text, font, [font])
    patch = render_line(t, fonts, style)
    info = LineInfo(text=t, boxes=patch.boxes, kind="generic", track_id=1, px=style.px)
    el = Element("generic", [text_layer(patch, info, 0, 0, "center")], motion)
    bg = np.zeros((720, 1280, 3), np.uint8)
    frame, lab = render_frame([el], bg, 0.0)
    return frame, lab


@pytest.mark.unit
@pytest.mark.parametrize(
    "motion",
    [
        Motion(pos0=(640, 360), kind="static", integer_pos=True),
        Motion(pos0=(640.3, 360.7), theta0=0.6, scale0=1.3, kind="anim"),
        Motion(pos0=(640, 360), theta0=3.1, kind="anim"),  # upside down
        Motion(pos0=(640, 400), flip_axis="y", phi0=0.9, focal=600.0, kind="anim"),
        Motion(pos0=(640, 400), flip_axis="x", phi0=1.0, focal=500.0, kind="anim"),
    ],
)
@pytest.mark.parametrize("stroke,shear,ss", [(0.0, 0.0, 1.0), (1.5, 0.2, 2.0)])
def test_char_quads_fit_ink(motion: Motion, stroke: float, shear: float, ss: float) -> None:
    """Clean render: char quads cover the ink and are tight to it (≤ ~1.5 px slack per side)."""
    bank = FontBank(SynthConfig(), "train")
    style = TextStyle(px=28.0, fill=[(255, 255, 255)], stroke=stroke, stroke_rgb=(255, 255, 255), shear=shear, supersample=ss)
    frame, lab = _render_single("测试玩家 Alpha_Wolf 01", motion, style, bank)
    ink = frame.max(axis=2) > 6  # same faint-ink threshold as the glyph boxes (6/255)
    inst = lab.instances[0]
    polys = np.zeros(ink.shape, np.uint8)
    for c in inst.chars:
        if c is not None:
            cv2.fillPoly(polys, [np.round(c.quad).astype(np.int32)], 1)
    polys = cv2.dilate(polys, np.ones((3, 3), np.uint8))
    recall = (ink & (polys > 0)).sum() / max(1, ink.sum())
    assert recall >= 0.985, recall
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    ys, xs = np.nonzero(ink)
    pts = np.stack([xs, ys], 1).astype(np.float32) + 0.5  # pixel centres (quads use pixel-edge coords)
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
    resampled = not motion.integer_pos  # bilinear warping spreads ink by up to ~1 px
    assert slacks and float(np.median(slacks)) <= (1.4 if resampled else 0.75), np.median(slacks)
    assert float(np.percentile(slacks, 90)) <= (2.5 if resampled else 1.0), np.percentile(slacks, 90)


@pytest.mark.unit
def test_vis_occlusion_and_fade() -> None:
    bank = FontBank(SynthConfig(), "train")
    rng = np.random.default_rng(0)
    font = next(e for e in bank.zh_good if e.category == "sans")
    style = TextStyle(px=24.0, fill=[(255, 255, 255)])
    t, fonts = resolve_fonts(bank, rng, "测试玩家01", font, [font])
    patch = render_line(t, fonts, style)
    info = LineInfo(text=t, boxes=patch.boxes, kind="generic", track_id=1, px=24.0)
    m = Motion(pos0=(600, 300), kind="static", integer_pos=True)
    el = Element("generic", [text_layer(patch, info, 0, 0)], m, z=0)
    # an opaque panel over the left half of the line
    from qts.synth.render import panel_patch
    from qts.synth.scene import Layer

    w = patch.rgba.shape[1]
    occ = Element("occluder", [Layer(rgba=panel_patch(w // 2, 60, (10, 10, 10), 1.0), x=0, y=-40)], Motion(pos0=(600, 300), kind="static", integer_pos=True), z=5)
    bg = np.zeros((720, 1280, 3), np.uint8)
    _, lab = render_frame([el, occ], bg, 0.0)
    vis = [c.vis for c in lab.instances[0].chars if c is not None]
    assert min(vis) < 0.05 and max(vis) > 0.95
    # fade: vis carries the opacity, style records it
    m2 = Motion(pos0=(600, 300), fade=(0.0, 10.0, 1e9, 1e9), kind="anim")
    _, lab2 = render_frame([Element("generic", [text_layer(patch, info, 0, 0)], m2)], bg, 5.0)
    inst = lab2.instances[0]
    assert inst.style["fade"] == pytest.approx(0.5, abs=1e-3)
    assert all(abs(c.vis - 0.5) < 0.02 for c in inst.chars if c is not None)
    # out of frame: chars beyond the right edge are invisible
    m3 = Motion(pos0=(1280 - w / 2, 300), kind="static", integer_pos=True)
    _, lab3 = render_frame([Element("generic", [text_layer(patch, info, 0, 0)], m3)], bg, 0.0)
    v3 = [c.vis for c in lab3.instances[0].chars if c is not None]
    assert v3[0] > 0.95 and v3[-1] < 0.05


@pytest.mark.unit
def test_motion_continuity() -> None:
    m = Motion(pos0=(100, 100), vel=(3, 1), omega=0.05, fling_x=Tween(0, 300, 2, 8, "in_out_cubic"), kind="anim")
    p = np.array([[10.0, 5.0]])
    from qts.synth.motion import apply_h

    pts = [apply_h(m.H(t), p)[0] for t in np.linspace(0, 10, 101)]
    step = np.linalg.norm(np.diff(np.array(pts), axis=0), axis=1)
    assert step.max() < 15.0  # no jumps at 0.1-frame resolution
