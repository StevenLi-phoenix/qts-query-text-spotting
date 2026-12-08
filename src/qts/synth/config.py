"""Configuration of the synthetic clip generator.

Every knob that changes the data distribution lives here so a training run can log the exact
config it used. Paths default to the repository ``data/`` directory and can be overridden with
the ``QTS_DATA`` / ``QTS_SYNTH_CACHE`` environment variables (useful for DataLoader workers on
another machine).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]


def _data_root() -> Path:
    return Path(os.environ.get("QTS_DATA", str(_REPO / "data")))


def _cache_root() -> Path:
    return Path(os.environ.get("QTS_SYNTH_CACHE", "/tmp/yolo-ocr-synth/cache"))


@dataclass
class SynthConfig:
    # ---- data locations -------------------------------------------------------------------
    data_root: Path = field(default_factory=_data_root)
    cache_dir: Path = field(default_factory=_cache_root)
    # Fallback system fonts are used when data/fonts/manifest.jsonl is missing or empty.
    system_font_dirs: tuple[str, ...] = ("/usr/share/fonts",)

    # ---- frame geometry / timing ----------------------------------------------------------
    width: int = 1280
    height: int = 720
    fps: float = 30000 / 1001
    # Frame stride (in source frames) between consecutive output frames of a clip, with weights.
    strides: tuple[int, ...] = (1, 2, 3, 5)
    stride_weights: tuple[float, ...] = (0.45, 0.25, 0.2, 0.1)

    # ---- backgrounds ----------------------------------------------------------------------
    p_procedural_bg: float = 0.15  # share of procedural backgrounds once real clips exist
    p_dark_grade: float = 0.3  # darken the background (night scenes like the case video)
    max_decode_ahead: int = 24  # frames decoded after a keyframe before the clip start (seek cost cap)

    # ---- text content / layout ------------------------------------------------------------
    # Relative weights of the element kinds (see layouts.py). They are sampled per element.
    layout_weights: dict[str, float] = field(
        default_factory=lambda: {
            "nameplate": 2.2,
            "killfeed": 1.5,
            "chat": 1.2,
            "card": 0.9,
            "scoreboard": 0.35,
            "subtitle": 0.8,
            "danmaku": 0.8,
            "scatter": 1.6,
            "watermark": 0.6,
            "hud": 0.8,
            "banner": 0.5,
            "toast": 0.9,
            "menu": 0.8,
            "tiny": 0.6,
        }
    )
    elements_per_clip: tuple[int, int] = (3, 9)
    only_kinds: tuple[str, ...] | None = None  # debug/preview: build exactly these layout kinds
    p_war_thunder_theme: float = 0.35  # the case-video look: dark-red 3D nameplates, colored killfeed
    p_near_duplicate: float = 0.65  # per clip: add same-style lines differing by one edit
    p_name_reuse: float = 0.7  # per clip: reuse player names across several layouts
    p_occluders: float = 0.35
    # Video-author captions (layouts.caption): big titles, very long subtitle lines and rotated
    # lines added on top of the game UI. Each value is the share of clips (~frames) that get one
    # such element of that category (categories are drawn independently).
    #   xl   upright line, ink height 90-160 px          l    upright line, height 64-90 px
    #   long upright/tilted line of 33-64 characters      wide <=32 characters but >640 px wide
    #   rot90 whole line rotated clockwise / counter-clockwise by ~90 deg, height 20-120 px
    #   rot  other rotation angles > 15 deg (tilted, upside down), height 20-120 px
    caption_probs: dict[str, float] = field(
        default_factory=lambda: {"xl": 0.06, "l": 0.055, "long": 0.12, "wide": 0.03, "rot90": 0.05, "rot": 0.08}
    )
    p_low_contrast: float = 0.08

    # ---- degradation / video coding --------------------------------------------------------
    clean: bool = False  # True: no codec, no blur, no color grading (label-fidelity tests, debugging)
    # Final (B站-like) encode: CRF ~ the QP of I/P frames; B frames get +pb_offset QP.
    # Measured on the case video: I/P frames MB-QP ~24 (p10 21, p90 28), B frames ~32.6, 84% B frames.
    crf_range: tuple[float, float] = (19.0, 32.0)
    pb_offset_range: tuple[float, float] = (6.0, 11.0)
    p_frame_type: dict[str, float] = field(default_factory=lambda: {"B": 0.65, "P": 0.25, "I": 0.10})
    x264_presets: tuple[str, ...] = ("superfast", "veryfast", "veryfast")
    p_intermediate_encode: float = 0.45  # an earlier, milder encode (recording / YouTube)
    intermediate_crf_range: tuple[float, float] = (14.0, 24.0)
    p_rescale: float = 0.12  # pass the frame through a lower resolution (upscaled source)
    rescale_range: tuple[float, float] = (0.6, 0.92)
    supersample_choices: tuple[float, ...] = (1.0, 1.0, 1.0, 1.5, 1.5, 2.0)  # text rendered at s× then downscaled
    p_text_blur: float = 0.15
    p_color_grade: float = 0.5
    p_noise: float = 0.2
    x264_threads: int = 1
    cv2_threads: int | None = 1  # set in each generator process (None = leave OpenCV's default)

    # ---- queries ---------------------------------------------------------------------------
    query_pos_frac: float = 0.5
