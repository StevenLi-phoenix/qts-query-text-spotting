"""SynthGenerator: one call = one clip of T frames (1280×720) with per-frame labels.

Lazy, per-process resources (font bank, corpus, background index) make the generator safe to
construct in the parent process and use inside DataLoader workers: each worker initialises its
own caches on first use. Results are a pure function of the ``rng`` passed to ``generate`` (and
the data on disk).
"""

from __future__ import annotations

import dataclasses

import logging
import time
from typing import Any

import cv2
import numpy as np

from qts.synth.background import BackgroundSource
from qts.synth.codec import encode_chain, plan_codec, pre_encode
from qts.synth.config import SynthConfig
from qts.synth.fonts import FontBank
from qts.synth.layouts import Ctx, build_scene
from qts.synth.scene import render_frame
from qts.synth.text import TextSource, get_text_source
from qts.types import ClipSample, FrameLabel

log = logging.getLogger(__name__)


class SynthGenerator:
    def __init__(self, cfg: SynthConfig | dict | None = None, split: str = "train") -> None:
        if split not in ("train", "heldout"):
            raise ValueError(f"split must be 'train' or 'heldout', got {split!r}")
        if isinstance(cfg, dict):  # overrides from a training config file; dict-valued fields are merged key by key
            base = SynthConfig()
            over = {k: ({**getattr(base, k), **v} if isinstance(v, dict) and isinstance(getattr(base, k), dict) else v) for k, v in cfg.items()}
            unknown = [k for k in over if not hasattr(base, k)]
            if unknown:
                raise ValueError(f"unknown SynthConfig fields: {unknown}")
            cfg = dataclasses.replace(base, **over)
        self.cfg = cfg or SynthConfig()
        self.split = split
        self._bank: FontBank | None = None
        self._src: TextSource | None = None
        self._bg: BackgroundSource | None = None
        self._pid: int | None = None
        self.last_timing: dict[str, float] = {}

    # ------------------------------------------------------------------ resources
    def _init(self) -> None:
        import os

        pid = os.getpid()
        if self._pid == pid and self._bank is not None:
            return
        if self.cfg.cv2_threads is not None:
            cv2.setNumThreads(self.cfg.cv2_threads)
        t0 = time.perf_counter()
        self._bank = FontBank(self.cfg, self.split)
        self._src = get_text_source(self.cfg)
        self._bg = BackgroundSource(self.cfg, self.split)
        self._pid = pid
        log.info("SynthGenerator(split=%s) initialised in pid %d in %.2fs", self.split, pid, time.perf_counter() - t0)

    def __getstate__(self) -> dict[str, Any]:  # picklable for DataLoader workers
        d = dict(self.__dict__)
        d["_bank"] = d["_src"] = d["_bg"] = None
        d["_pid"] = None
        return d

    # ------------------------------------------------------------------ main entry
    def generate(self, rng: np.random.Generator, T: int = 1) -> ClipSample:
        if T < 1:
            raise ValueError("T must be >= 1")
        self._init()
        assert self._bank is not None and self._src is not None and self._bg is not None
        cfg = self.cfg
        tm: dict[str, float] = {}
        t_start = time.perf_counter()
        sw = np.asarray(cfg.stride_weights, np.float64)
        stride = int(cfg.strides[int(rng.choice(len(cfg.strides), p=sw / sw.sum()))])
        plan = plan_codec(cfg, rng)
        times = [float(k * stride) for k in range(T)]
        before = [float(-stride * (i + 1)) for i in reversed(range(plan.n_before))]
        after = [float(T * stride + stride * i) for i in range(plan.n_after)]
        all_times = before + times + after

        t0 = time.perf_counter()
        bg_frames, bg_meta = self._bg.sample(rng, all_times)
        tm["bg"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        ref = bg_frames[len(before)]
        thumb = cv2.resize(ref, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        ctx = Ctx(cfg=cfg, rng=rng, bank=self._bank, src=self._src, W=cfg.width, H=cfg.height, bg_small=thumb)
        elements = build_scene(ctx)
        tm["layout"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        frames_f: list[np.ndarray] = []
        labels: list[FrameLabel] = []
        for k, (t, bg) in enumerate(zip(all_times, bg_frames)):
            out_frame = len(before) <= k < len(before) + T
            f, lab = render_frame(elements, bg, t, with_labels=out_frame)
            frames_f.append(f)
            labels.append(lab)
        tm["compose"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        u8 = pre_encode(frames_f, plan, rng)
        tm["pre"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        dec, _types = encode_chain(u8, plan, cfg)
        tm["codec"] = time.perf_counter() - t0
        sl = slice(len(before), len(before) + T)
        out = np.stack(dec[sl]).astype(np.uint8)
        labs = labels[sl]
        tm["total"] = time.perf_counter() - t_start
        self.last_timing = tm
        meta: dict[str, Any] = {
            "split": self.split,
            "T": T,
            "stride": stride,
            "codec": plan.to_meta(),
            "theme": {"wt": ctx.theme.wt if ctx.theme else False, "ui_font": ctx.theme.ui_font.family if ctx.theme else ""},
            "n_elements": len(elements),
            "kinds": sorted({e.kind for e in elements}),
            "stats": dict(ctx.stats),
            "font_source": self._bank.source,
            **bg_meta,
        }
        if log.isEnabledFor(logging.DEBUG):
            log.debug(
                "clip T=%d stride=%d lines/frame=%s codec=%s timing=%s",
                T, stride, [len(lb.instances) for lb in labs], plan.to_meta(),
                {k: round(v * 1e3, 1) for k, v in tm.items()},
            )
        return ClipSample(frames=out, labels=labs, meta=meta)
