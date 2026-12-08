"""Degradation chain: capture-side color/resolution changes, then real H.264 (libx264) encoding.

Real chain of the case video: game render → recorder encode → two video-platform transcodes, ending at
720p ≈ 600 kbps H.264 High, yuv420p, b-pyramid. Measured on the case video (per-macroblock QP
from the decoder's ``venc_params`` side data): I/P frames ≈ QP 24 (p10 21 / p90 28), B frames
≈ QP 32.6 (p10 30 / p90 35), 84 % of frames are B frames.

We reproduce that with CRF encoding (adaptive quantisation on) where ``crf`` ≈ the I/P QP and
``pbratio`` pushes B frames ``pb_offset`` QP higher. The output frames of a clip are made the
frame type that dominates real video by surrounding them with extra anchor frames:

* ``B``: [anchor I] + T frames coded as B + [anchor P] (bframes=T, fixed GOP structure)
* ``P``: [anchor I] + T frames coded as P
* ``I``: the T frames alone (first is I)

Anchor frames are rendered from the same scene at times just outside the clip, so motion
compensation sees real motion. Chroma subsampling (4:2:0) happens in the encoder like in reality.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import av
import cv2
import numpy as np

from qts.synth.config import SynthConfig

log = logging.getLogger(__name__)


@dataclass
class CodecPlan:
    frame_type: str  # "B" | "P" | "I"
    crf: float
    pb_offset: float
    preset: str
    intermediate_crf: float | None = None
    rescale: float | None = None
    rescale_interp: int = cv2.INTER_LINEAR
    grade: dict[str, float] = field(default_factory=dict)
    noise: float = 0.0
    clean: bool = False

    @property
    def n_before(self) -> int:
        return 0 if (self.clean or self.frame_type == "I") else 1

    @property
    def n_after(self) -> int:
        return 1 if (not self.clean and self.frame_type == "B") else 0

    def to_meta(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "frame_type": self.frame_type,
            "crf": round(self.crf, 2),
            "pb_offset": round(self.pb_offset, 2),
            "preset": self.preset,
        }
        if self.intermediate_crf is not None:
            d["intermediate_crf"] = round(self.intermediate_crf, 2)
        if self.rescale is not None:
            d["rescale"] = round(self.rescale, 3)
        if self.grade:
            d["grade"] = {k: round(v, 3) for k, v in self.grade.items()}
        if self.noise:
            d["noise"] = round(self.noise, 4)
        if self.clean:
            d["clean"] = True
        return d


def plan_codec(cfg: SynthConfig, rng: np.random.Generator) -> CodecPlan:
    if cfg.clean:
        return CodecPlan("I", 0.0, 0.0, "none", clean=True)
    types = list(cfg.p_frame_type)
    p = np.asarray([cfg.p_frame_type[k] for k in types], np.float64)
    ft = types[int(rng.choice(len(types), p=p / p.sum()))]
    # QP of I/P frames: concentrated near the measured 24, tails for both cleaner and worse sources
    crf = float(np.clip(rng.normal(26.0, 3.0), *cfg.crf_range))
    pb = float(rng.uniform(*cfg.pb_offset_range))
    preset = str(cfg.x264_presets[int(rng.integers(len(cfg.x264_presets)))])
    plan = CodecPlan(ft, crf, pb, preset)
    if rng.random() < cfg.p_intermediate_encode:
        plan.intermediate_crf = float(rng.uniform(*cfg.intermediate_crf_range))
    if rng.random() < cfg.p_rescale:
        plan.rescale = float(rng.uniform(*cfg.rescale_range))
        plan.rescale_interp = int(rng.choice([cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_AREA]))
    if rng.random() < cfg.p_color_grade:
        plan.grade = {
            "gamma": float(np.exp(rng.normal(0, 0.12))),
            "contrast": float(np.exp(rng.normal(0, 0.08))),
            "brightness": float(rng.normal(0, 0.025)),
            "saturation": float(np.exp(rng.normal(0, 0.15))),
        }
    if rng.random() < cfg.p_noise:
        plan.noise = float(rng.uniform(0.004, 0.02))
    return plan


# --------------------------------------------------------------------------------------------
_NOISE_BANK: np.ndarray | None = None


def _noise_bank() -> np.ndarray:
    """Per-process Gaussian noise texture (fixed seed, so results stay reproducible)."""
    global _NOISE_BANK
    if _NOISE_BANK is None:
        g = np.random.default_rng(12345)
        _NOISE_BANK = np.clip(g.normal(0.0, 32.0, size=(1024, 2048, 3)), -127, 127).astype(np.int8)
    return _NOISE_BANK


def pre_encode(frames: list[np.ndarray], plan: CodecPlan, rng: np.random.Generator) -> list[np.ndarray]:
    """Capture-side changes on uint8 RGB frames (color grade, sensor/dither noise, low-res source)."""
    lut = None
    if plan.grade:
        gr = plan.grade
        x = np.arange(256, dtype=np.float32) / 255.0
        y = (np.power(x, gr["gamma"]) - 0.5) * gr["contrast"] + 0.5 + gr["brightness"]
        lut = np.clip(y * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out: list[np.ndarray] = []
    bank = _noise_bank() if plan.noise > 0 else None
    for f in frames:
        u8 = f
        if lut is not None:
            u8 = cv2.LUT(u8, lut)
            sat = plan.grade["saturation"]
            if abs(sat - 1.0) > 1e-3:
                gray = cv2.cvtColor(cv2.cvtColor(u8, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
                u8 = cv2.addWeighted(u8, sat, gray, 1.0 - sat, 0.0)
        if bank is not None:
            h, w = u8.shape[:2]
            oy = int(rng.integers(0, bank.shape[0] - h + 1)) if bank.shape[0] > h else 0
            ox = int(rng.integers(0, bank.shape[1] - w + 1)) if bank.shape[1] > w else 0
            nz = bank[oy : oy + h, ox : ox + w]
            if nz.shape[:2] != (h, w):
                nz = cv2.resize(nz.astype(np.float32), (w, h)).astype(np.int8)
            scale = plan.noise * 255.0 / 32.0
            u8 = cv2.add(u8.astype(np.int16), (nz.astype(np.int16) * scale).astype(np.int16), dtype=cv2.CV_16S)
            u8 = np.clip(u8, 0, 255).astype(np.uint8)
        if plan.rescale is not None:
            h, w = u8.shape[:2]
            sw, sh = max(16, int(round(w * plan.rescale)) // 2 * 2), max(16, int(round(h * plan.rescale)) // 2 * 2)
            small = cv2.resize(u8, (sw, sh), interpolation=cv2.INTER_AREA)
            u8 = cv2.resize(small, (w, h), interpolation=plan.rescale_interp)
        out.append(np.ascontiguousarray(u8))
    return out


def _encode_decode(
    frames: list[np.ndarray],
    *,
    crf: float,
    preset: str,
    bframes: int,
    pb_offset: float,
    threads: int,
    fps: float,
) -> list[np.ndarray]:
    h, w = frames[0].shape[:2]
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height = w, h
    enc.pix_fmt = "yuv420p"
    fr = Fraction(fps).limit_denominator(1001)
    enc.time_base = 1 / fr
    enc.framerate = fr
    pbratio = 2.0 ** (pb_offset / 6.0)
    params = [
        f"crf={crf:.2f}",
        f"bframes={bframes}",
        "b-adapt=0",
        "b-pyramid=normal" if bframes >= 2 else "b-pyramid=none",
        "scenecut=0",
        "rc-lookahead=0" if bframes == 0 else f"rc-lookahead={bframes + 1}",
        "mbtree=0",
        f"pbratio={pbratio:.3f}",
        "ipratio=1.25",
        "aq-mode=1",
        f"threads={threads}",
        "sliced-threads=0",
        "keyint=250",
    ]
    enc.options = {"preset": preset, "x264-params": ":".join(params)}
    packets: list[av.Packet] = []
    for i, img in enumerate(frames):
        vf = av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24").reformat(format="yuv420p")
        vf.pts = i
        packets.extend(enc.encode(vf))
    packets.extend(enc.encode(None))
    dec = av.CodecContext.create("h264", "r")
    dec.thread_count = threads
    out: list[av.VideoFrame] = []
    for p in packets:
        out.extend(dec.decode(p))
    out.extend(dec.decode(None))
    if len(out) != len(frames):
        raise RuntimeError(f"decoder returned {len(out)} frames for {len(frames)}")
    out.sort(key=lambda f: f.pts if f.pts is not None else 0)
    return [f.to_ndarray(format="rgb24") for f in out]


def encode_chain(
    frames_u8: list[np.ndarray], plan: CodecPlan, cfg: SynthConfig
) -> tuple[list[np.ndarray], list[str]]:
    """Run the (optional) intermediate encode and the final encode. Returns frames + pict types."""
    if plan.clean:
        return frames_u8, ["-"] * len(frames_u8)
    cur = frames_u8
    if plan.intermediate_crf is not None:
        cur = _encode_decode(
            cur, crf=plan.intermediate_crf, preset="ultrafast", bframes=0, pb_offset=0.0,
            threads=cfg.x264_threads, fps=cfg.fps,
        )
    n_out = len(cur) - plan.n_before - plan.n_after
    bframes = min(16, n_out) if plan.frame_type == "B" else 0
    cur = _encode_decode(
        cur, crf=plan.crf, preset=plan.preset, bframes=bframes, pb_offset=plan.pb_offset,
        threads=cfg.x264_threads, fps=cfg.fps,
    )
    types = [plan.frame_type] * len(cur)
    return cur, types


def measure_qp(frames_u8: list[np.ndarray], plan: CodecPlan, cfg: SynthConfig) -> list[tuple[str, float]]:
    """Debug helper: re-run the final encode and report (pict_type, mean MB QP) per frame."""
    h, w = frames_u8[0].shape[:2]
    n_out = len(frames_u8) - plan.n_before - plan.n_after
    bframes = min(16, n_out) if plan.frame_type == "B" else 0
    enc = av.CodecContext.create("libx264", "w")
    enc.width, enc.height, enc.pix_fmt = w, h, "yuv420p"
    fr = Fraction(cfg.fps).limit_denominator(1001)
    enc.time_base, enc.framerate = 1 / fr, fr
    pbratio = 2.0 ** (plan.pb_offset / 6.0)
    enc.options = {
        "preset": plan.preset,
        "x264-params": f"crf={plan.crf:.2f}:bframes={bframes}:b-adapt=0:scenecut=0:mbtree=0:pbratio={pbratio:.3f}"
        f":ipratio=1.25:aq-mode=1:threads=1:rc-lookahead={bframes + 1 if bframes else 0}",
    }
    pk: list[av.Packet] = []
    for i, img in enumerate(frames_u8):
        vf = av.VideoFrame.from_ndarray(img, format="rgb24").reformat(format="yuv420p")
        vf.pts = i
        pk.extend(enc.encode(vf))
    pk.extend(enc.encode(None))
    dec = av.CodecContext.create("h264", "r")
    dec.options = {"export_side_data": "venc_params"}
    res: list[tuple[str, float]] = []
    for p in pk + [None]:  # type: ignore[list-item]
        for f in dec.decode(p):
            sd = f.side_data
            qp = math.nan
            for key in sd.keys():
                if "VIDEO_ENC_PARAMS" in str(key):
                    b = bytes(sd[key])
                    nb = int.from_bytes(b[0:4], "little")
                    off = int.from_bytes(b[8:16], "little")
                    bs = int.from_bytes(b[16:24], "little")
                    base = int.from_bytes(b[28:32], "little", signed=True)
                    if nb and bs:
                        arr = np.frombuffer(b[off : off + nb * bs], dtype=np.int32).reshape(nb, bs // 4)
                        qp = float(base + arr[:, 4].mean())
            res.append((str(f.pict_type), qp))
    return res
