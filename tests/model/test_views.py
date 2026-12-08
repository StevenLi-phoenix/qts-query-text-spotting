"""Mixed view sizes (``data.views``): sample stream, batch shapes, full-frame labels, CPU training."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
import stub_synth
import torch

from qts.data.augment import AugConfig, full_view, random_view
from qts.data.dataset import DataConfig, QTSDataset, ViewConfig, make_loader, make_view_loader, resolve_views, view_schedule
from qts.model.config import ModelConfig
from qts.train import Config, load_config, train

HERE = Path(__file__).resolve().parent
FRAME = (360, 640)  # stub generator frame size: pads to 384 x 640
# sha256 of samples 0..15 of ``_legacy_cfg`` written with the code before ``data.views`` existed
LEGACY_DIGEST = "a5d5f9ff197ffa0d0f4fe842daa89f213a42d9560e915afbefd69ffdb2e7f2cd"


def _cfg(**kw) -> DataConfig:
    cfg = DataConfig(generator=f"{HERE / 'stub_synth.py'}:StubGenerator", query_sampler=f"{HERE / 'stub_synth.py'}:sample_queries",
                     generator_cfg={"size": list(FRAME)}, num_workers=0, glyph_bucket=64, seed=11, **kw)
    return cfg


def _legacy_cfg() -> DataConfig:
    cfg = _cfg()
    cfg.aug.crop, cfg.aug.p_warp, cfg.aug.p_shrink, cfg.aug.shrink = (320, 320), 0.5, 0.25, (0.75, 1.0)
    return cfg


def _digest(ds: QTSDataset, keys: list) -> str:
    h = hashlib.sha256()
    for k in keys:
        s = ds[k]
        for name in sorted(s):
            if name not in ("timing", "view"):
                h.update(name.encode())
                h.update(np.ascontiguousarray(s[name]).tobytes())
    return h.hexdigest()


def _views_cfg() -> DataConfig:
    cfg = _legacy_cfg()
    cfg.views = [
        {"name": "crop", "mode": "crop", "crop": [256, 256], "batch_size": 3, "prob": 0.5},
        {"name": "full", "mode": "full", "batch_size": 2, "prob": 0.5},
    ]
    return cfg


@pytest.mark.unit
def test_old_config_stream_is_unchanged() -> None:
    assert _digest(QTSDataset(_legacy_cfg(), 64), list(range(16))) == LEGACY_DIGEST


@pytest.mark.unit
def test_crop_view_without_overrides_equals_the_old_stream() -> None:
    """A crop view that inherits data.aug draws exactly the random numbers the old stream draws."""
    cfg = _legacy_cfg()
    cfg.views = [ViewConfig(name="same", crop=None, batch_size=2)]
    ds = QTSDataset(cfg, 64)
    assert _digest(ds, [(i, 0) for i in range(16)]) == LEGACY_DIGEST


@pytest.mark.unit
def test_views_config_from_yaml_and_overrides() -> None:
    cfg = load_config("configs/qts_work.yaml")
    views = resolve_views(cfg.data)
    assert [v.name for v in views] == ["crop640", "full"] and [v.batch_size for v in views] == [16, 6]
    a_full = views[1].aug_config(cfg.data.aug)
    assert a_full.full and a_full.p_warp == 0.0 and a_full.p_shrink == 0.0
    assert views[0].aug_config(cfg.data.aug) == cfg.data.aug
    cfg2 = load_config(None, ['data.views=[{name: a, crop: [320, 320], batch_size: 2, aug: {p_warp: 0.0}}]'])
    v = resolve_views(cfg2.data)[0]
    assert v.aug_config(cfg2.data.aug).crop == (320, 320) and v.aug_config(cfg2.data.aug).p_warp == 0.0
    with pytest.raises(KeyError):
        resolve_views(load_config(None, ["data.views=[{batch_size: 2, aug: {nope: 1}}]"]).data)
    assert load_config(None).data.views == []


@pytest.mark.unit
def test_view_schedule_is_deterministic_and_follows_probabilities() -> None:
    cfg = _views_cfg()
    cfg.views[0]["prob"], cfg.views[1]["prob"] = 3.0, 1.0
    views = resolve_views(cfg)
    kinds = [view_schedule(cfg, s, views) for s in range(4000)]
    assert kinds == [view_schedule(cfg, s) for s in range(4000)]
    assert 0.70 < np.mean(np.array(kinds) == 0) < 0.80


@pytest.mark.unit
def test_loader_batches_have_the_configured_shapes_and_resume() -> None:
    cfg = _views_cfg()
    cfg.num_workers = 2  # real worker processes: the view kind travels with the batch
    batches = list(make_view_loader(cfg, 8))
    assert len(batches) == 8
    kinds = [view_schedule(cfg, s) for s in range(8)]
    assert set(kinds) == {0, 1}
    for b, kind in zip(batches, kinds, strict=True):
        assert int(b["view"]) == kind
        n, hw = ((3, (256, 256)) if kind == 0 else (2, (384, 640)))
        assert b["image"].shape == (n, *hw, 3)
        assert b["match"].shape == (n, 6, hw[0] // 4, hw[1] // 4) and b["char_map"].shape == (n, hw[0] // 4, hw[1] // 4)
        assert b["qvalid"].shape[0] == n and b["span_quad"].shape[0] == n
    resumed = list(make_view_loader(cfg, 8, start_step=5))
    assert len(resumed) == 3
    for a, b in zip(batches[5:], resumed, strict=True):
        assert int(a["view"]) == int(b["view"]) and torch.equal(a["image"], b["image"]) and torch.equal(a["match"], b["match"])


@pytest.mark.unit
def test_full_view_labels_are_the_generators_own() -> None:
    cfg = _views_cfg()
    ds = QTSDataset(cfg, 64)
    idx = 3
    image, label, _ = ds._frame(idx, np.random.default_rng(0))
    view, lab, _ = full_view(image, label, np.random.default_rng(0), AugConfig(full=True, p_warp=0.0))
    assert view.shape == image.shape and np.array_equal(view, image)
    assert len(lab.instances) == len(label.instances)
    for a, b in zip(lab.instances, label.instances, strict=True):
        assert np.array_equal(a.quad, b.quad)
        for ca, cb in zip(a.chars, b.chars, strict=True):
            assert (ca is None) == (cb is None)
            if ca is not None:
                assert np.array_equal(ca.quad, cb.quad)
    # encoded targets: image padded at the bottom with zeros, every span quad is made of generator char quads
    s = ds[(idx, 1)]
    assert s["image"].shape == (384, 640, 3) and not s["image"][360:].any() and np.array_equal(s["image"][:360], image)
    corners_tl = {tuple(c.quad[0]) for i in label.instances for c in i.chars if c is not None}
    corners_tr = {tuple(c.quad[1]) for i in label.instances for c in i.chars if c is not None}
    n_spans = 0
    for k in range(s["qvalid"].shape[0]):
        for si in range(s["span_quad"].shape[1]):
            q = s["span_quad"][k, si]
            if not q.any():
                continue
            n_spans += 1
            assert tuple(q[0]) in corners_tl and tuple(q[1]) in corners_tr
            assert q[:, 1].max() <= 360 + 1e-3  # nothing is labelled in the padding band
    assert n_spans > 0
    cm = s["char_map"]
    assert (cm[360 // 4 + 1 :] <= -1).all()  # padding band: background or ignore, no character
    assert (s["match"][:, 360 // 4 + 1 :] != 1).all()


@pytest.mark.unit
def test_full_view_warp_keeps_the_frame_size_and_moves_boxes_with_pixels() -> None:
    cfg = _views_cfg()
    ds = QTSDataset(cfg, 8)
    image, label, _ = ds._frame(2, np.random.default_rng(0))
    a = AugConfig(full=True, p_warp=1.0, p_any_angle=0.0, small_angle=5.0, scale=(0.9, 1.1), p_perspective=1.0, perspective=0.05)
    view, lab, info = random_view(image, label, np.random.default_rng(1), a)
    assert view.shape == image.shape and info["warp"] == 1.0 and info["perspective"] == 1.0
    assert not all(np.array_equal(x.quad, y.quad) for x, y in zip(lab.instances, label.instances, strict=False))


@pytest.mark.integration
def test_cpu_training_with_mixed_views_and_resume(tmp_path: Path, tiny_cfg: ModelConfig) -> None:
    cfg = Config()
    cfg.model = tiny_cfg
    cfg.data = _views_cfg()
    cfg.data.generator_cfg = {"size": [180, 320]}  # full view pads to 192 x 320
    cfg.data.views = [
        {"name": "crop", "mode": "crop", "crop": [128, 128], "batch_size": 2, "prob": 0.5},
        {"name": "full", "mode": "full", "batch_size": 1, "prob": 0.5},
    ]
    cfg.data.enc.num_queries = 4
    cfg.train.device = "cpu"
    cfg.train.out_dir = str(tmp_path / "run")
    cfg.train.steps, cfg.train.warmup_steps, cfg.train.log_every, cfg.train.ckpt_every = 6, 1, 3, 3
    res = train(cfg)
    assert res["step"] == 6 and all(np.isfinite(h["loss"]) for h in res["history"])
    text = (tmp_path / "run" / "train.log").read_text()
    assert "views @ step 6" in text and "crop:" in text and "full:" in text and "corner" in text
    kinds = [view_schedule(cfg.data, s) for s in range(6)]
    line = text.split("views @ step 6")[1].splitlines()[0]
    assert f"crop: {kinds[3:].count(0)} steps ({kinds.count(0)} total)" in line  # steps 4..6 are the last window
    assert f"full: {kinds[3:].count(1)} steps ({kinds.count(1)} total)" in line
    cfg.train.steps = 8
    res2 = train(cfg, resume="auto")
    assert res2["step"] == 8 and "resumed from" in (tmp_path / "run" / "train.log").read_text()
