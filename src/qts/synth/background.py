"""Backgrounds: short real game clips (``data/bg/manifest.jsonl``) or procedural scenes.

Real clips are decoded with PyAV by seeking to the frames a clip needs (the library clips are
all-intra, so a seek costs one frame decode; long-GOP clips fall back to decoding forward from the
previous keyframe). Procedural scenes are a large canvas (sky/terrain/noise/geometry/texture/UI
gradients) viewed by a moving camera so the background has real motion for the codec.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np

from qts.synth.config import SynthConfig

log = logging.getLogger(__name__)


@dataclass
class BgClip:
    path: Path
    game: str
    split: str
    w: int
    h: int
    fps: float
    n_frames: int


class BackgroundSource:
    def __init__(self, cfg: SynthConfig, split: str) -> None:
        self.cfg = cfg
        self.split = split
        self.clips: list[BgClip] = []
        self._bad: set[str] = set()
        self._manifest_mtime = -1.0
        self._reload()

    def _reload(self) -> None:
        man = self.cfg.data_root / "bg" / "manifest.jsonl"
        if not man.is_file():
            return
        mt = man.stat().st_mtime
        if mt == self._manifest_mtime:
            return
        self._manifest_mtime = mt
        clips: list[BgClip] = []
        root = man.parent
        with man.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if r.get("split", "train") != self.split:
                    continue
                p = root / r["path"]
                if not p.is_file():
                    continue
                clips.append(
                    BgClip(
                        path=p,
                        game=str(r.get("game", "")),
                        split=self.split,
                        w=int(r.get("w", 1280) or 1280),
                        h=int(r.get("h", 720) or 720),
                        fps=float(r.get("fps", 30) or 30),
                        n_frames=int(r.get("n_frames", 30) or 30),
                    )
                )
        clips.sort(key=lambda c: str(c.path))
        self.clips = clips
        games = len({c.game for c in clips})
        log.info("background manifest: %d clips from %d games (split=%s)", len(clips), games, self.split)

    @property
    def has_real(self) -> bool:
        return bool(self.clips)

    # ------------------------------------------------------------------ sampling
    def sample(self, rng: np.random.Generator, times: list[float]) -> tuple[list[np.ndarray], dict]:
        """Background frames (uint8 RGB, H×W×3) for the given frame times."""
        W, H = self.cfg.width, self.cfg.height
        use_real = self.has_real and rng.random() >= self.cfg.p_procedural_bg
        frames: list[np.ndarray] | None = None
        meta: dict = {}
        if use_real:
            for _attempt in range(3):
                clip = self.clips[int(rng.integers(len(self.clips)))]
                if str(clip.path) in self._bad:
                    continue
                try:
                    frames, meta = self._real(clip, rng, times)
                    break
                except Exception as exc:  # noqa: BLE001 - corrupt/partial clip from another agent
                    log.warning("background clip %s failed: %s", clip.path.name, exc)
                    self._bad.add(str(clip.path))
        if frames is None:
            frames, meta = procedural(rng, times, W, H)
        if rng.random() < self.cfg.p_dark_grade:
            k = float(rng.uniform(0.25, 0.7))
            gamma = float(rng.uniform(1.0, 1.6))
            tint = np.asarray([rng.uniform(0.85, 1.0), rng.uniform(0.88, 1.0), rng.uniform(0.95, 1.15)], np.float32)
            x = np.arange(256, dtype=np.float32) / 255.0
            lut = np.stack([np.clip(np.power(x, gamma) * k * tc * 255.0 + 0.5, 0, 255) for tc in tint], axis=1)
            lut = lut.astype(np.uint8)[:, None, :]  # (256, 1, 3) per-channel LUT
            frames = [cv2.LUT(f, lut) for f in frames]
            meta["dark"] = round(k, 3)
        return frames, meta

    def _real(self, clip: BgClip, rng: np.random.Generator, times: list[float]) -> tuple[list[np.ndarray], dict]:
        W, H = self.cfg.width, self.cfg.height
        t0, t1 = min(times), max(times)
        span = t1 - t0
        n = max(1, clip.n_frames)
        speed = 1.0 if span <= n - 1 else (n - 1) / max(span, 1e-6)
        if rng.random() < 0.15:
            speed *= float(rng.uniform(0.3, 1.0))  # slower camera
        start = float(rng.uniform(0, max(0.0, (n - 1) - span * speed)))
        idx = [int(round(start + (t - t0) * speed)) for t in times]
        idx = [min(n - 1, max(0, i)) for i in idx]
        decoded = self._decode(clip, sorted(set(idx)))
        # random zoom/crop (constant over the clip, slight drift)
        zoom = float(rng.uniform(1.0, 1.25)) if rng.random() < 0.5 else 1.0
        out: list[np.ndarray] = []
        cx0, cy0 = rng.uniform(0, 1), rng.uniform(0, 1)
        for i in idx:
            img = decoded[i]
            if img.shape[1] != W or img.shape[0] != H or zoom != 1.0:
                ih, iw = img.shape[:2]
                sc = max(W / iw, H / ih) * zoom
                cw, ch = W / sc, H / sc
                x0 = (iw - cw) * cx0
                y0 = (ih - ch) * cy0
                M = np.float32([[sc, 0, -x0 * sc], [0, sc, -y0 * sc]])
                img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            out.append(np.ascontiguousarray(img))
        return out, {"bg": str(clip.path.relative_to(self.cfg.data_root)), "game": clip.game, "bg_idx": idx}

    def _decode(self, clip: BgClip, wanted: list[int]) -> dict[int, np.ndarray]:
        res: dict[int, np.ndarray] = {}
        with av.open(str(clip.path)) as c:
            vs = c.streams.video[0]
            vs.thread_type = "SLICE"
            vs.codec_context.thread_count = 1
            tb = vs.time_base
            fps = float(vs.average_rate or clip.fps or 30)
            st = vs.start_time or 0

            def ts(i: int) -> int:
                return int(round(i / fps / tb)) + st

            pos = -1  # index of the last decoded frame
            it = None
            for i in wanted:
                if it is None or i - pos > self.cfg.max_decode_ahead or i <= pos:
                    c.seek(ts(i), stream=vs, backward=True, any_frame=False)
                    it = c.decode(vs)
                    pos = -10**9
                for fr in it:
                    fi = int(round(((fr.pts or 0) - st) * tb * fps))
                    pos = fi
                    if fi >= i:
                        res[i] = fr.to_ndarray(format="rgb24")
                        break
                if i not in res:
                    raise RuntimeError(f"frame {i} not decodable")
        return res


# --------------------------------------------------------------------------------------------
# Procedural backgrounds
# --------------------------------------------------------------------------------------------
def _fractal(rng: np.random.Generator, h: int, w: int, octaves: int = 5, base: int = 3, persistence: float = 0.55) -> np.ndarray:
    acc = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        gh, gw = base * 2**o, max(2, int(base * 2**o * w / max(h, 1)))
        g = rng.random((gh, gw)).astype(np.float32)
        acc += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        tot += amp
        amp *= persistence
    acc /= tot
    acc -= acc.min()
    acc /= max(1e-6, float(acc.max()))
    return acc


def _palette(rng: np.random.Generator, n: int, dark: bool = False) -> np.ndarray:
    hues = (rng.random() + np.linspace(0, rng.uniform(0.1, 0.6), n)) % 1.0
    sat = rng.uniform(0.1, 0.7, n)
    val = rng.uniform(0.08, 0.35, n) if dark else rng.uniform(0.25, 0.95, n)
    hsv = np.stack([hues * 180, sat * 255, val * 255], axis=1).astype(np.uint8)[None]
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0].astype(np.float32) / 255.0


def _colorize(v: np.ndarray, pal: np.ndarray) -> np.ndarray:
    x = np.clip(v, 0, 1) * (len(pal) - 1)
    i = np.floor(x).astype(np.int32)
    i1 = np.minimum(i + 1, len(pal) - 1)
    f = (x - i)[..., None]
    return pal[i] * (1 - f) + pal[i1] * f


def _canvas(rng: np.random.Generator, ch: int, cw: int) -> tuple[np.ndarray, str]:
    kind = str(rng.choice(["terrain", "clouds", "geometry", "texture", "night", "ui", "photo"],
                          p=[0.2, 0.12, 0.17, 0.12, 0.17, 0.1, 0.12]))
    lh, lw = max(8, ch // 4), max(8, cw // 4)  # work at quarter res, upscale (cheap & smooth)
    if kind == "terrain":
        sky = _palette(rng, 3)
        horizon = rng.uniform(0.25, 0.6)
        y = np.linspace(0, 1, lh, dtype=np.float32)[:, None, None]
        img = sky[0] * (1 - y / horizon) + sky[1] * (y / horizon)
        ground = _colorize(_fractal(rng, lh, lw, 6), _palette(rng, 4, dark=rng.random() < 0.5))
        img = np.where(y < horizon, img, ground)
    elif kind == "clouds":
        pal = _palette(rng, 4)
        img = _colorize(_fractal(rng, lh, lw, 6, persistence=0.6), pal)
    elif kind == "geometry":
        pal = _palette(rng, 6, dark=rng.random() < 0.4)
        img = np.empty((lh, lw, 3), np.float32)
        img[:] = pal[0]
        for _ in range(int(rng.integers(8, 40))):
            c = tuple(float(v) for v in pal[int(rng.integers(len(pal)))])
            x0, y0 = int(rng.integers(lw)), int(rng.integers(lh))
            sh = int(rng.integers(4))
            if sh == 0:
                cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(5, lw // 2)), y0 + int(rng.integers(5, lh // 2))), c, -1)
            elif sh == 1:
                cv2.circle(img, (x0, y0), int(rng.integers(3, lh // 3)), c, -1, lineType=cv2.LINE_AA)
            elif sh == 2:
                cv2.line(img, (x0, y0), (int(rng.integers(lw)), int(rng.integers(lh))), c, int(rng.integers(1, 4)), cv2.LINE_AA)
            else:
                pts = rng.integers(0, [lw, lh], size=(int(rng.integers(3, 7)), 2)).astype(np.int32)
                cv2.fillPoly(img, [pts], c, lineType=cv2.LINE_AA)
        img = img * (0.85 + 0.3 * _fractal(rng, lh, lw, 4)[..., None])
    elif kind == "texture":
        pal = _palette(rng, 3)
        yy, xx = np.mgrid[0:lh, 0:lw].astype(np.float32)
        period = rng.uniform(4, 20)
        ang = rng.uniform(0, math.pi)
        pat = 0.5 + 0.5 * np.sin((xx * math.cos(ang) + yy * math.sin(ang)) / period * 2 * math.pi)
        if rng.random() < 0.5:
            pat = (pat > 0.5).astype(np.float32) * 0.7 + 0.15
        img = _colorize(0.6 * pat + 0.4 * _fractal(rng, lh, lw, 5), pal)
    elif kind == "night":
        pal = _palette(rng, 4, dark=True) * rng.uniform(0.3, 0.8)
        img = _colorize(_fractal(rng, lh, lw, 6), pal)
        n_l = int(rng.integers(0, 60))
        for _ in range(n_l):
            c = tuple(float(v) for v in rng.uniform(0.5, 1.0, 3))
            cv2.circle(img, (int(rng.integers(lw)), int(rng.integers(lh))), 1, c, -1)
    elif kind == "ui":
        pal = _palette(rng, 2, dark=rng.random() < 0.6)
        y = np.linspace(0, 1, lh, dtype=np.float32)[:, None, None]
        img = pal[0] * (1 - y) + pal[1] * y + np.zeros((1, lw, 3), np.float32)
        if rng.random() < 0.5:
            for _ in range(int(rng.integers(1, 6))):
                c = tuple(float(v) for v in np.clip(pal[0] + rng.normal(0, 0.08, 3), 0, 1))
                x0, y0 = int(rng.integers(lw)), int(rng.integers(lh))
                cv2.rectangle(img, (x0, y0), (x0 + int(rng.integers(10, lw)), y0 + int(rng.integers(4, lh // 3))), c, -1)
    else:  # photo-ish
        pal = _palette(rng, 5)
        img = _colorize(_fractal(rng, lh, lw, 7, base=2, persistence=0.7), pal)
        img = img * (0.6 + 0.8 * _fractal(rng, lh, lw, 3)[..., None])
    if rng.random() < 0.6:  # fine detail (at half resolution, before the final upscale)
        det = cv2.resize(rng.random((lh, lw)).astype(np.float32), (lw * 2, lh * 2), interpolation=cv2.INTER_LINEAR)
        img = cv2.resize(np.clip(img, 0, 1).astype(np.float32), (lw * 2, lh * 2), interpolation=cv2.INTER_CUBIC)
        img = img * (1.0 + (det[..., None] - 0.5) * float(rng.uniform(0.02, 0.15)))
    u8 = cv2.convertScaleAbs(np.clip(img, 0, 1).astype(np.float32), alpha=255.0)
    return cv2.resize(u8, (cw, ch), interpolation=cv2.INTER_CUBIC), kind


def procedural(rng: np.random.Generator, times: list[float], W: int, H: int) -> tuple[list[np.ndarray], dict]:
    margin = 1.25
    cw, ch = int(W * margin), int(H * margin)
    canvas, kind = _canvas(rng, ch, cw)
    vx, vy = rng.normal(0, 2.0), rng.normal(0, 1.0)
    zr = rng.normal(0, 0.003)
    x0, y0 = rng.uniform(0, cw - W), rng.uniform(0, ch - H)
    t0 = min(times)
    out: list[np.ndarray] = []
    for t in times:
        dt = t - t0
        z = math.exp(zr * dt)
        cx = np.clip(x0 + vx * dt, 0, cw - W / z) + W / 2
        cy = np.clip(y0 + vy * dt, 0, ch - H / z) + H / 2
        M = np.float32([[z, 0, W / 2 - z * cx], [0, z, H / 2 - z * cy]])
        out.append(cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT))
    return out, {"bg": f"procedural:{kind}"}
