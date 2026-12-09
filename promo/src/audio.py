"""Sound: synthesized score + sound effects + narration, ducked and loudness-normalised.

Everything except the narration is generated here with numpy (no third-party music or samples): a slow pad on a
four-chord loop, a sub bass, a soft arpeggio that enters in the results half, and short UI sounds placed by the
scenes (Scene.sfx). The score follows the timeline: each scene sets an intensity.
"""
from __future__ import annotations

import json, logging, math, subprocess, wave
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt

import kit

log = logging.getLogger("audio")
SR = 48000
TTS = kit.ROOT / "work" / "tts"
RNG = np.random.default_rng(11)

# intensity per scene: (pad, bass, arp, pulse)
LEVELS = {"open": (0.55, 0.6, 0.0, 0.5), "title": (0.9, 0.9, 0.0, 0.0), "problem": (0.5, 0.5, 0.0, 0.35),
          "idea": (0.7, 0.6, 0.5, 0.0), "data": (0.7, 0.7, 0.7, 0.4), "eval": (0.8, 0.8, 0.8, 0.6),
          "replace": (0.8, 0.8, 0.9, 0.6), "fuzzy": (0.75, 0.8, 0.9, 0.6), "speed": (0.75, 0.8, 1.0, 0.7),
          "limits": (0.6, 0.5, 0.3, 0.0), "outro": (0.9, 0.7, 0.4, 0.0)}
MUSIC_GAIN = 1.7
BPM = 96.0
BEAT = 60.0 / BPM
# D minor-ish loop: Dm9, Bbmaj7, Fmaj7/A, C6 (MIDI notes)
CHORDS = [[50, 57, 62, 64, 65, 69], [46, 53, 57, 62, 65, 69], [45, 53, 57, 60, 64, 69], [48, 55, 60, 64, 67, 69]]


def hz(m): return 440.0 * 2 ** ((m - 69) / 12)


def lowpass(x, fc, order=2):
    sos = butter(order, fc / (SR / 2), btype="low", output="sos"); return sosfilt(sos, x, axis=0)


def bandpass(x, lo, hi, order=2):
    sos = butter(order, [lo / (SR / 2), hi / (SR / 2)], btype="band", output="sos"); return sosfilt(sos, x, axis=0)


def env_adsr(n, a, r):
    e = np.ones(n, np.float32)
    na, nr = min(int(a * SR), n // 2), min(int(r * SR), n // 2)
    if na: e[:na] = np.linspace(0, 1, na) ** 2
    if nr: e[-nr:] *= np.linspace(1, 0, nr) ** 1.5
    return e


def reverb_ir(sec=2.6, damp=3.2):
    n = int(sec * SR); t = np.arange(n) / SR
    ir = RNG.normal(0, 1, (n, 2)).astype(np.float32) * np.exp(-damp * t)[:, None]
    ir = lowpass(ir, 6000); ir[0] = 1.0
    return ir / np.abs(ir).sum(0) * 6


def stereo(x, pan=0.0):
    l = math.cos((pan + 1) * math.pi / 4); r = math.sin((pan + 1) * math.pi / 4)
    return np.stack([x * l, x * r], 1).astype(np.float32)


# ------------------------------------------------------------------ score
def pad_voice(f, n, det=0.006):
    t = np.arange(n) / SR
    out = np.zeros(n, np.float32)
    for d in (-det, 0.0, det):
        ph = RNG.uniform(0, 2 * np.pi)
        for h in range(1, 9):     # soft saw (few harmonics)
            out += (np.sin(2 * np.pi * f * (1 + d) * h * t + ph * h) / h ** 1.3).astype(np.float32)
    return out / 6


def score(total: float, level_at) -> np.ndarray:
    n = int(total * SR) + SR
    mus = np.zeros((n, 2), np.float32)
    bar = 4 * BEAT
    nb = int(math.ceil(total / bar)) + 1
    for b in range(nb):
        t0 = b * bar; ch = CHORDS[b % 4]
        i0 = int(t0 * SR); m = int((bar + 1.2) * SR)
        if i0 >= n: break
        m = min(m, n - i0)
        lv = level_at(t0 + bar / 2)
        # pad
        seg = np.zeros(m, np.float32)
        for k, note in enumerate(ch[1:]):
            seg += pad_voice(hz(note), m) * (0.9 if k < 3 else 0.6)
        seg *= env_adsr(m, 1.0, 1.4) * 0.05 * lv[0]
        seg = lowpass(seg, 1400 + 900 * lv[0])
        mus[i0:i0 + m] += stereo(seg, 0.0) * 1.0
        # sub bass (root an octave down), gentle pulse on beats
        tb = np.arange(m) / SR
        bass = np.sin(2 * np.pi * hz(ch[0] - 12) * tb).astype(np.float32)
        benv = env_adsr(m, 0.08, 1.0)
        if lv[3] > 0:
            pul = np.zeros(m, np.float32)
            for k in range(int(bar / (BEAT / 2))):
                p0 = int(k * BEAT / 2 * SR)
                if p0 >= m: break
                ln = min(m - p0, int(0.38 * SR))
                pul[p0:p0 + ln] += np.exp(-np.arange(ln) / SR * 9)
            benv = benv * (1 - lv[3] * 0.55 + lv[3] * 0.55 * pul)
        mus[i0:i0 + m] += stereo(bass * benv * 0.11 * lv[1])
        # arpeggio (16ths of chord tones, plucked sine + 2nd harmonic), alternating pan
        if lv[2] > 0:
            steps = int(bar / (BEAT / 4))
            notes = ch[1:] + ch[1:][::-1]
            for k in range(steps):
                p0 = int(k * BEAT / 4 * SR); ln = int(0.32 * SR)
                if p0 + ln > m: break
                f = hz(notes[k % len(notes)] + 12)
                tt = np.arange(ln) / SR
                x = (np.sin(2 * np.pi * f * tt) + 0.25 * np.sin(4 * np.pi * f * tt)) * np.exp(-tt * 14)
                acc = 1.0 if k % 4 == 0 else 0.6
                mus[i0 + p0:i0 + p0 + ln] += stereo(x.astype(np.float32) * 0.018 * lv[2] * acc, 0.35 if k % 2 else -0.35)
    wet = fftconvolve(mus, reverb_ir(), axes=0)[:n].astype(np.float32)
    return mus * 0.7 + wet * 0.45


# ------------------------------------------------------------------ sound effects
def _noise(sec): return RNG.normal(0, 1, int(sec * SR)).astype(np.float32)


def sfx(kind: str) -> np.ndarray:
    if kind == "whoosh":
        n = _noise(0.7); t = np.linspace(0, 1, len(n))
        env = np.sin(np.pi * t) ** 2.5
        x = bandpass(n, 300, 3500) * env
        return np.stack([x * (1 - t * 0.6), x * (0.4 + t * 0.6)], 1) * 0.22
    if kind in ("hit", "boom"):
        ln = int(2.2 * SR); t = np.arange(ln) / SR
        f = 55 * np.exp(-t * 3) + 32
        body = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * (2.2 if kind == "boom" else 3.5))
        click = lowpass(_noise(0.03), 2500) * np.linspace(1, 0, int(0.03 * SR))
        body[: len(click)] += click * 0.6
        x = stereo(body.astype(np.float32) * 0.6)
        return x + fftconvolve(x, reverb_ir(2.0, 2.5), axes=0)[:ln] * 0.4
    if kind == "lock":
        out = []
        for f, d in ((1400, 0.05), (2100, 0.09)):
            t = np.arange(int(d * SR)) / SR
            out.append(np.sin(2 * np.pi * f * t) * np.exp(-t * 40))
            out.append(np.zeros(int(0.03 * SR)))
        x = np.concatenate(out).astype(np.float32) * 0.12
        return stereo(x)
    if kind in ("tick_burst", "type", "count"):
        ln = int((1.2 if kind == "count" else 0.9) * SR); x = np.zeros(ln, np.float32)
        k = 0; tt = 0.0
        while tt < (1.1 if kind == "count" else 0.8):
            c = bandpass(_noise(0.004), 2500, 7000) * np.hanning(int(0.004 * SR))
            i = int(tt * SR); x[i:i + len(c)] += c * (0.5 if kind != "type" else 0.35)
            tt += (0.045 if kind != "count" else max(0.025, 0.09 * (1 - tt))) * (RNG.uniform(0.7, 1.3) if kind == "type" else 1)
            k += 1
        return stereo(x * 0.3)
    if kind == "scan":
        ln = int(1.4 * SR); t = np.arange(ln) / SR
        f = 500 + 700 * t / 1.4
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.sin(np.pi * t / 1.4) ** 2
        return stereo(x.astype(np.float32) * 0.025)
    if kind == "error":
        out = []
        for f in (233, 196):
            t = np.arange(int(0.16 * SR)) / SR
            w = np.sign(np.sin(2 * np.pi * f * t)) * 0.5 + np.sin(2 * np.pi * f * t) * 0.5
            out.append(lowpass(w * env_adsr(len(t), 0.005, 0.06), 1800)); out.append(np.zeros(int(0.04 * SR)))
        return stereo(np.concatenate(out).astype(np.float32) * 0.09)
    if kind == "shimmer":
        ln = int(2.0 * SR); t = np.arange(ln) / SR; x = np.zeros(ln)
        for m in (81, 86, 88, 93):
            x += np.sin(2 * np.pi * hz(m) * t + RNG.uniform(0, 6)) * (1 + 0.5 * np.sin(2 * np.pi * 6 * t))
        x *= env_adsr(ln, 0.3, 1.5)
        x = stereo(x.astype(np.float32) * 0.012)
        return x + fftconvolve(x, reverb_ir(), axes=0)[:ln] * 0.6
    if kind in ("swell", "riser", "riser_end"):
        d = 1.4; n = _noise(d); t = np.linspace(0, 1, len(n))
        x = np.zeros_like(n); blk = 2048
        for i in range(0, len(n), blk):
            fc = 300 + 5000 * t[i] ** 2
            x[i:i + blk] = lowpass(n[i:i + blk], fc, 1)
        x *= t ** 2.2 * (np.exp(-np.maximum(0, t - 0.92) * 60) if kind != "swell" else 1)
        return stereo(x.astype(np.float32) * (0.08 if kind != "swell" else 0.06))
    if kind == "glitch":
        n = _noise(0.22); x = np.round(n * 3) / 3
        x = bandpass(x, 800, 6000) * env_adsr(len(x), 0.002, 0.05)
        return stereo(x.astype(np.float32) * 0.07, 0.2)
    if kind in ("freeze", "unfreeze"):
        ln = int(0.55 * SR); t = np.arange(ln) / SR
        f = (420 * np.exp(-t * 4) + 60) if kind == "freeze" else (60 + 420 * (t / 0.55) ** 2)
        x = np.sin(2 * np.pi * np.cumsum(f) / SR) * env_adsr(ln, 0.01, 0.2)
        x += bandpass(_noise(0.55), 200, 2000) * np.exp(-t * 6) * 0.3
        return stereo(x.astype(np.float32) * 0.12)
    raise ValueError(kind)


# ------------------------------------------------------------------ mix
def decode(path: Path) -> np.ndarray:
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32).reshape(-1, 2).copy()


def place(buf, at, clip, gain=1.0):
    i0 = int(round(at * SR))
    if i0 < 0: clip = clip[-i0:]; i0 = 0
    n = min(len(clip), len(buf) - i0)
    if n > 0: buf[i0:i0 + n] += clip[:n] * gain


def mix(tl, out_wav: Path) -> None:
    total = tl.total
    n = int(math.ceil(total * SR)) + SR

    def level_at(T):
        act = tl.active(min(T, total - 1e-3))
        if not act: return (0, 0, 0, 0)
        return LEVELS.get(act[-1][0].name, (0.6, 0.6, 0, 0))
    mus = score(total, level_at)[:n]
    if len(mus) < n: mus = np.pad(mus, ((0, n - len(mus)), (0, 0)))
    voice = np.zeros((n, 2), np.float32); fx = np.zeros((n, 2), np.float32)
    for lid, at in tl.voice_events():
        v = decode(TTS / tl.lang / f"{lid}.mp3")
        place(voice, at, v)
    cache = {}
    for at, kind, g in tl.sfx_events():
        if kind not in cache: cache[kind] = sfx(kind)
        place(fx, at, cache[kind], g)
    # duck the music under the voice: -11 dB, attack 80 ms, release 600 ms
    lvl = np.abs(voice).max(1); hop = 480; fr = len(lvl) // hop
    on = (lvl[: fr * hop].reshape(fr, hop).max(1) > 0.02).astype(np.float32)
    g = np.zeros(fr, np.float32); s = 0.0
    for i, e in enumerate(on):
        s += (e - s) * (0.25 if e > s else 0.016); g[i] = s
    duck = 1 - (1 - 10 ** (-11 / 20)) * np.repeat(g, hop)
    duck = np.pad(duck, (0, n - len(duck)), constant_values=duck[-1] if len(duck) else 1)[:, None]
    # music fades in from 0 and out at the end
    t = np.arange(n) / SR
    fade = np.clip(t / 1.5, 0, 1) * np.clip((total - t) / 3.5, 0, 1)
    m = mus * duck * fade[:, None] * MUSIC_GAIN + fx * 1.0 + voice * 1.0
    def db(x):
        r = float(np.sqrt((x.astype(np.float64) ** 2).mean())); return 20 * math.log10(max(r, 1e-9))
    vm = np.abs(voice).max(1) > 0.02
    log.info("levels (RMS dBFS): voice %.1f (while speaking %.1f) | music under voice %.1f, music alone %.1f | sfx %.1f",
             db(voice), db(voice[vm]), db((mus * duck * fade[:, None] * MUSIC_GAIN)[vm]), db((mus * duck * fade[:, None] * MUSIC_GAIN)[~vm]), db(fx))
    peak = float(np.abs(m).max())
    log.info("mix %.1f s, peak %.2f (voice peak %.2f)", total, peak, float(np.abs(voice).max()))
    m = m / max(1.0, peak / 0.89)
    raw = (np.clip(m[: int(total * SR)], -1, 1) * 32767).astype("<i2").tobytes()
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR); w.writeframes(raw)
    # stems for inspection
    np.save(out_wav.with_suffix(".music_level.npy"), np.array([float(np.sqrt((mus ** 2).mean())), float(np.sqrt((voice ** 2).mean()))]))


def _measure(src: Path, target, tp, lra) -> dict:
    p1 = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-i", str(src), "-af",
                         f"loudnorm=I={target}:TP={tp}:LRA={lra}:print_format=json", "-f", "null", "-"],
                        capture_output=True, text=True, check=True).stderr
    return json.loads(p1[p1.rindex("{"):p1.rindex("}") + 1])


def loudnorm(src: Path, dst: Path, target: float = -14.0, tp: float = -1.5, lra: float = 11.0) -> dict:
    """EBU R128 to `target` LUFS: measure, bring the level up with a transparent peak limiter (so no AGC pumping),
    then ffmpeg loudnorm's two-pass linear mode for the final trim"""
    js = _measure(src, target, tp, lra)
    log.info("loudnorm measure: I=%s TP=%s LRA=%s", js["input_i"], js["input_tp"], js["input_lra"])
    gain = target - float(js["input_i"])
    pre = dst.with_name(dst.stem + "_pre.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(src), "-af",
                    f"volume={gain:.2f}dB,alimiter=limit=0.63:attack=4:release=80:level=disabled:asc=1", "-ar", str(SR), str(pre)], check=True)
    js = _measure(pre, target, tp, lra)
    log.info("after gain %.2f dB + limiter: I=%s TP=%s", gain, js["input_i"], js["input_tp"])
    af = (f"loudnorm=I={target}:TP={tp}:LRA={lra}:measured_I={js['input_i']}:measured_TP={js['input_tp']}:"
          f"measured_LRA={js['input_lra']}:measured_thresh={js['input_thresh']}:offset={js['target_offset']}:linear=true:print_format=json")
    p2 = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-y", "-i", str(pre), "-af", af, "-ar", str(SR), str(dst)],
                        capture_output=True, text=True, check=True).stderr
    js2 = json.loads(p2[p2.rindex("{"):p2.rindex("}") + 1])
    log.info("loudnorm pass 2: output I=%s TP=%s, type %s", js2["output_i"], js2["output_tp"], js2["normalization_type"])
    return js2
