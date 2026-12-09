"""Core ML runtime (Mac Neural Engine) for a fixed set of query strings.

    pred = CoreMLPredictor.open(ckpt, queries, cache_dir="~/.cache/qts-coreml")
    dets, timing = pred.predict(image, queries)   # same contract as qts.video.FramePredictor

The whole query set is ONE static graph (``qts.model.export.MultiQueryGraph``): the frame encoder runs once per frame
and every query head stays on the device. On a Mac mini M4 the frame encoder is most of the cost of a single-query
graph, so a word list of dozens of queries costs a small multiple of one query; PyTorch on MPS pays ~10 ms per extra
query on top of ~70 ms. The graph's input size is fixed (default 1280x736: a frame shrunk into the 1280x720 box, then
zero-padded bottom/right); ``qts.video`` shrinks every frame into that box before calling ``predict``.

Graphs are cached on disk by (checkpoint hash, query list, input size, export version): the first run of a new word list
traces and converts (seconds to a few minutes, logged), later runs only load. The query encodings (``tok`` / ``q``) are
computed by the PyTorch model on the CPU, exactly as ``qts.infer.Predictor`` does, and stored next to the graph.

Needs ``coremltools`` (macOS only for prediction). Export runs in this process with export-time patches identical to
``tools/bench_mac`` (nearest-neighbour upsampling instead of the rank-6 reshape Core ML cannot take; same values).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from qts.model.decode import DecodeConfig, decode_batch
from qts.types import Detection

log = logging.getLogger(__name__)

EXPORT_VERSION = 1  # bump when the graph, the patches or the cache layout change
DEFAULT_SIZE = (1280, 736)  # (W, H) of the graph input; multiples of 32
DEFAULT_CACHE = Path(os.environ.get("QTS_COREML_CACHE", str(Path.home() / ".cache" / "qts-coreml")))
COMPUTE_UNITS = ("CPU_AND_NE", "ALL", "CPU_AND_GPU", "CPU_ONLY")
N_OUT = 13  # match logit + 12 geometry channels per query


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def cache_key(ckpt_sha: str, queries: Sequence[str], size: tuple[int, int]) -> str:
    payload = json.dumps({"v": EXPORT_VERSION, "ckpt": ckpt_sha, "queries": list(queries), "size": list(size)}, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


@contextlib.contextmanager
def export_patches():
    """Trace-time rewrites Core ML needs (values unchanged): the rank-6 upsample of the backbone and the head becomes
    nearest-neighbour ``F.interpolate`` (same as ``tools/bench_mac/common.export_patches``)."""
    import torch.nn.functional as F

    import qts.model.backbone as bb
    import qts.model.head as hd

    def nearest2x(x):
        return F.interpolate(x, scale_factor=2.0, mode="nearest")

    saved = (bb.upsample2x, hd.upsample2x)
    bb.upsample2x = hd.upsample2x = nearest2x
    try:
        yield
    finally:
        bb.upsample2x, hd.upsample2x = saved


def _load_model(ckpt_path: Path, use_ema: bool = True):
    import torch

    from qts.model.config import ModelConfig
    from qts.model.qts import build_model, load_weights

    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    cfg.use_sdpa = False  # export-friendly attention, identical maths
    model = build_model(cfg)
    key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
    load_weights(model, ckpt[key], f"{ckpt_path} ({key})")
    return model.eval(), ckpt


def export_query_set(ckpt_path: str | Path, queries: Sequence[str], size: tuple[int, int], out_dir: Path) -> dict[str, Any]:
    """Trace + convert the graph of ``queries`` at ``size`` into ``out_dir`` (model.mlpackage, query.npz, meta.json)."""
    import coremltools as ct
    import torch

    from qts.data.glyphs import clip_query
    from qts.infer import Predictor
    from qts.model.export import MultiQueryGraph

    t0 = time.perf_counter()
    model, ckpt = _load_model(Path(ckpt_path))
    pred = Predictor(model, device="cpu", amp=False)
    fp = ckpt.get("glyph_fingerprint")
    if fp and fp != pred.renderer.fingerprint():
        log.warning("glyph font stack differs from training (%s vs %s): query glyphs may not match", pred.renderer.fingerprint(), fp)
    texts = [clip_query(q, model.cfg.max_len) for q in queries]
    if any(len(t) == 0 for t in texts):
        raise ValueError("empty query in the set")
    with torch.inference_mode():
        enc = pred._query_batch(texts)  # padded to the longest query, exactly as Predictor runs them
    tok = enc["tok"].float().clone()
    q = enc["q"].float().clone()
    shapes = [(len(t), enc["qmask"][0, k, : len(t)].clone(), enc["qink"][0, k, : len(t)].clone()) for k, t in enumerate(texts)]
    w, h = size
    graph = MultiQueryGraph(model, shapes, size=(h, w)).eval()
    image = torch.rand(1, 3, h, w) * 255.0
    with export_patches(), torch.no_grad():
        ref = graph(image, tok, q)
        traced = torch.jit.trace(graph, (image, tok, q), check_trace=False)
        t1 = time.perf_counter()
        ins = [ct.TensorType(name=n, shape=tuple(x.shape), dtype=np.float16) for n, x in (("image", image), ("tok", tok), ("q", q))]
        ml = ct.convert(traced, inputs=ins, outputs=[ct.TensorType(name="out", dtype=np.float16)], convert_to="mlprogram",
                        compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.macOS14)
    tmp = out_dir.with_name(out_dir.name + ".partial")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    ml.save(str(tmp / "model.mlpackage"))
    _compile_into(tmp)
    np.savez(tmp / "query.npz", tok=tok.numpy().astype(np.float16), q=q.numpy().astype(np.float16),
             ref_image=image.numpy().astype(np.float16), ref_out=ref.numpy().astype(np.float32))
    meta = {
        "export_version": EXPORT_VERSION, "queries": texts, "size": [w, h], "ckpt": str(ckpt_path), "ckpt_step": ckpt.get("step"),
        "glyph_fingerprint": pred.renderer.fingerprint(), "torch": torch.__version__, "coremltools": ct.__version__,
        "trace_s": round(t1 - t0, 1), "convert_s": round(time.perf_counter() - t1, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)  # the cache entry only ever appears complete
    log.info("exported %d-query Core ML graph %dx%d to %s (trace %.1f s, convert %.1f s)", len(texts), w, h, out_dir, meta["trace_s"], meta["convert_s"])
    return meta


def _compile_into(model_dir: Path) -> Path:
    """``model.mlpackage`` -> ``model.mlmodelc`` next to it. Loading the compiled model from a FIXED path lets macOS
    keep its Neural Engine compilation: on a Mac mini M4 the first load of a 45-query graph takes ~60 s, later loads in
    new processes ~0.4 s. (``MLModel(mlpackage)`` compiles into a temporary directory on every load and pays the 60 s
    each time.) The Neural Engine cache is per user account: the first load by another account pays once more."""
    import coremltools as ct

    dst = model_dir / "model.mlmodelc"
    if not dst.exists():
        t0 = time.perf_counter()
        tmp = Path(ct.utils.compile_model(str(model_dir / "model.mlpackage")))
        part = model_dir / "model.mlmodelc.partial"
        if part.exists():
            shutil.rmtree(part)
        shutil.move(str(tmp), part)
        os.replace(part, dst)
        log.info("compiled %s (%.1f s)", dst, time.perf_counter() - t0)
    return dst


class CoreMLPredictor:
    """``qts.video.FramePredictor`` on a Core ML graph of a fixed query list (see the module docstring)."""

    def __init__(self, model_dir: Path, decode: DecodeConfig | None = None, compute_units: str = "CPU_AND_NE") -> None:
        import coremltools as ct

        if compute_units not in COMPUTE_UNITS:
            raise ValueError(f"compute_units must be one of {COMPUTE_UNITS}")
        self.dir = model_dir
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.queries: list[str] = list(self.meta["queries"])
        self.size: tuple[int, int] = (int(self.meta["size"][0]), int(self.meta["size"][1]))
        z = np.load(model_dir / "query.npz")
        self.tok, self.q = z["tok"], z["q"]
        self.decode_cfg = decode or DecodeConfig()
        t0 = time.perf_counter()
        compiled = _compile_into(model_dir)  # no-op when the cache entry already has it
        self.ml = ct.models.CompiledMLModel(str(compiled), compute_units=getattr(ct.ComputeUnit, compute_units))
        self.load_s = time.perf_counter() - t0
        if self.load_s > 20:
            log.info("first load of this graph by this account compiled it for the device (%.0f s); later loads reuse it", self.load_s)
        self.compute_units = compute_units
        self._index = {t: k for k, t in enumerate(self.queries)}
        p = min(max(float(self.decode_cfg.bin_thr), 1e-6), 1 - 1e-6)
        self._bin_logit = float(np.log(p / (1 - p))) - 1e-3  # prob > bin_thr  <=>  logit > logit(bin_thr)
        self._input: np.ndarray | None = None
        self._last_hw: tuple[int, int] | None = None
        log.info("Core ML graph %s: %d queries, %dx%d, %s, loaded in %.1f s", model_dir.name, len(self.queries), *self.size, compute_units, self.load_s)

    @classmethod
    def open(
        cls, ckpt: str | Path, queries: Sequence[str], size: tuple[int, int] = DEFAULT_SIZE, cache_dir: str | Path | None = None,
        decode: DecodeConfig | None = None, compute_units: str = "CPU_AND_NE", ckpt_sha: str | None = None,
    ) -> CoreMLPredictor:
        """Load the cached graph of this (checkpoint, query list, size), exporting it first when missing."""
        cache = Path(cache_dir).expanduser() if cache_dir else DEFAULT_CACHE
        sha = ckpt_sha or file_sha256(ckpt)
        d = cache / cache_key(sha, list(queries), size)
        if not (d / "meta.json").exists():
            log.info("no cached Core ML graph for this query set (%d queries) in %s: exporting", len(queries), d)
            export_query_set(ckpt, list(queries), size, d)
        return cls(d, decode=decode, compute_units=compute_units)

    def fits(self, width: int, height: int) -> bool:
        return width <= self.size[0] and height <= self.size[1]

    def raw(self, image: np.ndarray) -> np.ndarray:
        """(h, w, 3) uint8 RGB with h, w inside the graph size -> (K, 13, H/4, W/4) float32 maps of the padded frame."""
        w, h = self.size
        ih, iw = image.shape[:2]
        if iw > w or ih > h:
            raise ValueError(f"frame {iw}x{ih} does not fit the {w}x{h} graph: shrink it first (qts.video --input-size)")
        x = self._input
        if x is None:
            x = self._input = np.zeros((1, 3, h, w), np.float16)
        elif (ih, iw) != self._last_hw:  # a smaller frame than the last one: clear the old pixels outside it
            x.fill(0)
        self._last_hw = (ih, iw)
        x[0, :, :ih, :iw] = image.transpose(2, 0, 1)  # zero padding bottom/right stays from the allocation
        out = self.ml.predict({"image": x, "tok": self.tok, "q": self.q})["out"]
        k = len(self.queries)
        return np.asarray(out).reshape(k, N_OUT, h // 4, w // 4)

    def predict(self, image: np.ndarray, queries: Sequence[str]) -> tuple[list[list[Detection]], dict[str, float]]:
        idx = [self._index.get(t) for t in queries]
        if any(i is None for i in idx):
            missing = [t for t, i in zip(queries, idx) if i is None]
            raise KeyError(f"queries not in this Core ML graph: {missing}")
        t0 = time.perf_counter()
        maps = self.raw(image)
        t1 = time.perf_counter()
        # A query whose best cell is below the binarisation threshold has no component, so no detection: decode only
        # the others (on a word list, almost every query on almost every frame). Same result as decoding all of them.
        logits = maps[idx, 0]
        live = np.nonzero(logits.reshape(len(idx), -1).max(1) > self._bin_logit)[0]
        dets: list[list[Detection]] = [[] for _ in idx]
        if len(live):
            sel = maps[[idx[i] for i in live]].astype(np.float32)
            for i, d in zip(live, decode_batch(sel[:, 0], sel[:, 1:], self.decode_cfg)):
                dets[i] = d
        t2 = time.perf_counter()
        return dets, {"backbone": (t1 - t0) * 1e3, "query_enc": 0.0, "query_head": 0.0, "post": (t2 - t1) * 1e3}

    def check_reference(self) -> dict[str, float]:
        """Run the stored export reference (random frame) and compare with PyTorch's fp32 output: max |diff| of the
        match logits and of the geometry, relative to their ranges. A sanity check after export / on a new machine."""
        z = np.load(self.dir / "query.npz")
        x, ref = z["ref_image"], z["ref_out"]
        out = np.asarray(self.ml.predict({"image": x, "tok": self.tok, "q": self.q})["out"], dtype=np.float32)
        k = len(self.queries)
        w, h = self.size
        a, b = out.reshape(k, N_OUT, h // 4, w // 4), ref.reshape(k, N_OUT, h // 4, w // 4)
        res = {
            "match_max_abs": float(np.abs(a[:, 0] - b[:, 0]).max()),
            "match_range": float(np.abs(b[:, 0]).max()),
            "geo_max_abs": float(np.abs(a[:, 1:] - b[:, 1:]).max()),
            "geo_range": float(np.abs(b[:, 1:]).max()),
        }
        log.info("Core ML vs PyTorch on the export reference: %s", res)
        return res
