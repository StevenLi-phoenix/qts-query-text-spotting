"""Render the promo.

usage:
  render.py LANG plan                         print the timeline (scene starts, voice lines)
  render.py LANG stills [--at 3.2,10] [--every 2] [--scenes open,idea]   jpg stills (+ a sheet per scene)
  render.py LANG video [--jobs 20]            frames -> chunked x264 -> concat; audio mix + loudnorm; srt
  render.py LANG audio                        audio + srt only (re-mux onto the existing silent video)
Outputs: out/qts_promo_<lang>.mp4 / .srt, work/render/<lang>/ (chunks, audio, stills).
"""
from __future__ import annotations

import argparse, json, logging, math, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kit  # noqa: E402

log = logging.getLogger("render")
ROOT = kit.ROOT
OUT = ROOT / "out"


def setup_log():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(processName)s %(levelname)s %(message)s")


def timeline(lang: str):
    import film, scenes
    return film.Timeline(scenes.build_scenes(), lang)


class Renderer:
    def __init__(self, lang: str):
        import skia
        self.skia = skia
        self.tl = timeline(lang); self.lang = lang
        self.sa = skia.Surface(kit.W, kit.H); self.sb = skia.Surface(kit.W, kit.H)
        self.opened = set()

    def _ensure(self, sc):
        if sc.name not in self.opened:
            t0 = time.time(); sc.open(); self.opened.add(sc.name)
            log.info("opened %s in %.1f s", sc.name, time.time() - t0)

    def _draw(self, surf, sc, lt, n, T):
        import film
        self._ensure(sc)
        c = surf.getCanvas(); c.save()
        sc.draw(film.Ctx(c, lt, sc.dur, self.lang, n, T))
        c.restore()

    def frame(self, n: int):
        skia = self.skia
        T = n / kit.FPS
        act = self.tl.active(T)
        ca = self.sa.getCanvas()
        if not act:
            ca.clear(kit.col(kit.BG))
        elif len(act) == 1:
            self._draw(self.sa, act[0][0], act[0][1], n, T)
        else:
            (sa_, ta), (sb_, tb) = act[0], act[1]
            self._draw(self.sa, sa_, ta, n, T)
            self._draw(self.sb, sb_, tb, n, T)
            p = kit.ease_io(tb / max(1e-3, sb_.xin))
            img = self.sb.makeImageSnapshot()
            if sb_.xstyle == "wipe":
                xw = kit.W * p
                ca.save(); ca.clipRect(skia.Rect(0, 0, xw, kit.H)); ca.drawImage(img, 0, 0); ca.restore()
                ca.drawRect(skia.Rect(xw - 2, 0, xw + 2, kit.H), kit.paint(kit.CYAN, 0.9 * (1 - abs(2 * p - 1)) + 0.1))
                ca.drawRect(skia.Rect(xw - 2, 0, xw + 2, kit.H), kit.paint(kit.CYAN, 0.5, glow=12))
            else:
                pt = skia.Paint(); pt.setAlphaf(p)
                ca.drawImage(img, 0, 0, kit.SAMPLING, pt)
        # subtitles
        for a, b, s in self.tl.subs:
            if a <= T < b:
                al = kit.clamp(min((T - a) / 0.12, (b - T) / 0.12))
                import film
                film.subtitle(ca, s, self.lang, al)
        kit.grain(ca, n, 0.03)
        return self.sa.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)

    def close(self):
        for s in self.tl.scenes:
            if s.name in self.opened: s.close()


def _chunk(args):
    lang, n0, n1, path = args
    setup_log()
    r = Renderer(lang)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{kit.W}x{kit.H}",
           "-r", str(kit.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-tune", "film", "-g", "120", "-threads", "2",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    t0 = time.time()
    try:
        for n in range(n0, n1):
            p.stdin.write(r.frame(n).tobytes())
            if (n - n0) % 300 == 0: log.info("%s chunk %d: frame %d/%d", lang, n0, n - n0, n1 - n0)
    finally:
        p.stdin.close(); p.wait(); r.close()
    if p.returncode: raise RuntimeError(f"ffmpeg failed on {path}")
    log.info("%s chunk %d-%d done in %.0f s (%.1f fps)", lang, n0, n1, time.time() - t0, (n1 - n0) / (time.time() - t0))
    return str(path)


def _stills(args):
    lang, times, d = args
    setup_log()
    r = Renderer(lang)
    out = []
    try:
        for T in times:
            n = int(round(T * kit.FPS))
            arr = r.frame(n)
            from PIL import Image
            p = d / f"{lang}_{T:07.2f}.jpg"
            Image.fromarray(arr[..., :3]).save(p, quality=90); out.append(str(p))
    finally:
        r.close()
    return out


def srt(tl, path: Path):
    def ts(x):
        h = int(x // 3600); m = int(x % 3600 // 60); s = x % 60
        ms = int(round((s - int(s)) * 1000))
        if ms == 1000: ms = 999
        return f"{h:02d}:{m:02d}:{int(s):02d},{ms:03d}"
    rows = [f"{i}\n{ts(a)} --> {ts(b)}\n{s}\n" for i, (a, b, s) in enumerate(tl.subs, 1)]
    path.write_text("\n".join(rows), encoding="utf-8")


def main():
    setup_log()
    ap = argparse.ArgumentParser()
    ap.add_argument("lang", choices=["en", "zh"]); ap.add_argument("mode", choices=["plan", "stills", "video", "audio"])
    ap.add_argument("--at", default=""); ap.add_argument("--every", type=float, default=0.0)
    ap.add_argument("--scenes", default=""); ap.add_argument("--jobs", type=int, default=20)
    ap.add_argument("--chunk", type=float, default=8.0)
    a = ap.parse_args()
    tl = timeline(a.lang)
    work = ROOT / "work" / "render" / a.lang; work.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(exist_ok=True)
    log.info("%s timeline %.2f s", a.lang, tl.total)
    for s, t0 in zip(tl.scenes, tl.t0):
        log.info("  %-8s %6.2f +%5.2f  %s", s.name, t0, s.dur, " ".join(f"{l}@{t0 + s.at(l):.1f}" for l in s.lines))
    if a.mode == "plan":
        for c in tl.subs: log.info("sub %.2f-%.2f %s", *c)
        return
    if a.mode == "stills":
        d = work / "stills"; d.mkdir(exist_ok=True)
        if a.at: times = [float(v) for v in a.at.split(",")]
        else:
            names = set(filter(None, a.scenes.split(",")))
            times = []
            for s, t0 in zip(tl.scenes, tl.t0):
                if names and s.name not in names: continue
                step = a.every or max(1.0, s.dur / 2.2)
                k = 0.0
                while k < s.dur - 0.05:
                    times.append(round(t0 + k + 0.3, 2)); k += step
        jobs = max(1, min(a.jobs, len(times)))
        parts = [times[i::jobs] for i in range(jobs)]
        with mp.get_context("spawn").Pool(jobs) as pool:
            files = sorted(f for fs in pool.map(_stills, [(a.lang, p, d) for p in parts if p]) for f in fs)
        log.info("stills: %d files in %s", len(files), d)
        return
    import audio
    if a.mode == "video":
        nfr = int(math.ceil(tl.total * kit.FPS))
        step = int(a.chunk * kit.FPS)
        chunks = [(a.lang, n0, min(nfr, n0 + step), work / f"chunk_{n0:06d}.mp4") for n0 in range(0, nfr, step)]
        t0 = time.time()
        with mp.get_context("spawn").Pool(a.jobs) as pool:
            for pth in pool.imap_unordered(_chunk, chunks): log.info("finished %s", pth)
        log.info("video: %d frames in %.0f s", nfr, time.time() - t0)
        lst = work / "list.txt"
        lst.write_text("".join(f"file '{c[3]}'\n" for c in chunks))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", str(work / "video.mp4")], check=True)
    wav = work / "mix.wav"
    audio.mix(tl, wav)
    norm = work / "mix_norm.wav"
    audio.loudnorm(wav, norm, target=-14.0)
    srt(tl, OUT / f"qts_promo_{a.lang}.srt")
    if not (work / "video.mp4").exists():
        log.info("no video yet: audio only (%s)", norm); return
    out = OUT / f"qts_promo_{a.lang}.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(work / "video.mp4"), "-i", str(norm), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "320k", "-ar", "48000", "-movflags", "+faststart", "-shortest",
                    "-metadata:s:a:0", f"language={'eng' if a.lang == 'en' else 'chi'}", str(out)], check=True)
    srt(tl, OUT / f"qts_promo_{a.lang}.srt")
    log.info("wrote %s (%.1f s)", out, tl.total)


if __name__ == "__main__":
    main()
