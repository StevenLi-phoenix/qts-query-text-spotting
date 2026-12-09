"""Core ML runtime pieces that run without Core ML: cache keys, the decode gate, input padding."""

from __future__ import annotations

import json

import numpy as np
import pytest

from qts.coreml_runtime import N_OUT, CoreMLPredictor, cache_key
from qts.model.decode import DecodeConfig, decode_batch


class _FakeML:
    def __init__(self, maps: np.ndarray) -> None:
        self.maps = maps
        self.inputs: list[np.ndarray] = []

    def predict(self, feed):
        self.inputs.append(feed["image"].copy())
        return {"out": self.maps.reshape(1, -1, *self.maps.shape[-2:]).astype(np.float16)}


def _predictor(maps: np.ndarray, queries: list[str], size=(64, 32)) -> CoreMLPredictor:
    p = CoreMLPredictor.__new__(CoreMLPredictor)
    p.queries, p.size, p.ml = queries, size, _FakeML(maps)
    p.tok = p.q = np.zeros(1, np.float16)
    p.decode_cfg = DecodeConfig()
    p._index = {t: k for k, t in enumerate(queries)}
    b = p.decode_cfg.bin_thr
    p._bin_logit = float(np.log(b / (1 - b))) - 1e-3
    p._input, p._last_hw = None, None
    return p


@pytest.mark.unit
def test_cache_key_depends_on_every_input() -> None:
    k = cache_key("abc", ["x", "y"], (1280, 736))
    assert k == cache_key("abc", ["x", "y"], (1280, 736))
    assert len({k, cache_key("abd", ["x", "y"], (1280, 736)), cache_key("abc", ["y", "x"], (1280, 736)), cache_key("abc", ["x", "y"], (960, 544))}) == 4


@pytest.mark.unit
def test_decode_gate_gives_the_same_detections_as_decoding_everything() -> None:
    rng = np.random.default_rng(0)
    k, h, w = 5, 8, 16
    maps = np.full((k, N_OUT, h, w), -8.0, np.float32)
    maps[:, 1:] = rng.normal(0, 0.3, (k, N_OUT - 1, h, w))
    maps[1, 0, 2:5, 3:9] = 3.0  # query 1 has a strong blob
    maps[3, 0, 4:6, 10:14] = -0.5  # query 3: prob 0.38 > bin_thr 0.3, weak but decodable
    p = _predictor(maps, [f"q{i}" for i in range(k)])
    got, _ = p.predict(np.zeros((32, 64, 3), np.uint8), p.queries)
    m16 = maps.astype(np.float16).astype(np.float32)  # what the fake graph returns
    want = decode_batch(m16[:, 0], m16[:, 1:], DecodeConfig())
    assert [len(d) for d in got] == [len(d) for d in want]
    assert len(got[1]) >= 1 and len(got[3]) >= 1 and not got[0]
    for a, b in zip(got, want):
        for x, y in zip(a, b):
            assert np.allclose(x.quad, y.quad) and abs(x.score - y.score) < 1e-6


@pytest.mark.unit
def test_frames_are_padded_and_old_pixels_cleared() -> None:
    maps = np.full((1, N_OUT, 8, 16), -8.0, np.float32)
    p = _predictor(maps, ["q"])
    p.predict(np.full((32, 64, 3), 200, np.uint8), ["q"])
    p.predict(np.full((20, 40, 3), 100, np.uint8), ["q"])  # smaller frame: the rest must be zero again
    x = p.ml.inputs[-1][0]
    assert float(x[:, :20, :40].min()) == 100.0 and float(x[:, 20:, :].max()) == 0.0 and float(x[:, :, 40:].max()) == 0.0
    with pytest.raises(ValueError, match="does not fit"):
        p.predict(np.zeros((40, 64, 3), np.uint8), ["q"])
    with pytest.raises(KeyError):
        p.predict(np.zeros((32, 64, 3), np.uint8), ["other"])
