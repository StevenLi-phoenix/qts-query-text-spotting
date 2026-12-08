"""QA for data/bg: contact sheets of 30 random clips (1 frame each) + single-core full-clip decode timing.

  uv run --no-project --with numpy --with pillow python tools/fetch/bg_qa.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import subprocess

from PIL import Image, ImageDraw

import bg_common as C

LG = C.setup_log("bg_qa")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    rows = [json.loads(l) for l in (C.BG / "manifest.jsonl").read_text().splitlines()]
    rng = random.Random(a.seed)
    pick = rng.sample(rows, a.n)
    out = C.BG / "_qa"
    out.mkdir(exist_ok=True)
    cw, ch, cols, per = 480, 270, 5, 10
    for s in range(0, a.n, per):
        grp = pick[s:s + per]
        sheet = Image.new("RGB", (cw * cols, ch * ((len(grp) + cols - 1) // cols)))
        for i, r in enumerate(grp):
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(C.BG / r["path"]), "-vf",
                                  f"select=eq(n\\,15),scale={cw}:{ch}", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                  "pipe:1"], capture_output=True).stdout
            im = Image.frombytes("RGB", (cw, ch), raw) if len(raw) == cw * ch * 3 else Image.new("RGB", (cw, ch))
            ImageDraw.Draw(im).text((4, 4), f"{r['game']} {r['source']} t={r['t_src']:.0f}s {r['split']}", fill=(255, 255, 0))
            sheet.paste(im, ((i % cols) * cw, (i // cols) * ch))
        p = out / f"contact_{s // per + 1}.jpg"
        sheet.save(p, quality=90)
        LG.info("wrote %s", p)
    # decode timing: whole clip (30 frames) on 1 thread, ffmpeg -benchmark utime (CPU time, not wall)
    ts, sizes = [], []
    for r in rng.sample(rows, min(300, len(rows))):
        p = C.BG / r["path"]
        o = subprocess.run(["ffmpeg", "-benchmark", "-threads", "1", "-i", str(p), "-f", "null", "-"],
                           capture_output=True, text=True).stderr
        m = re.search(r"bench: utime=([\d.]+)s", o)
        if m:
            ts.append(float(m.group(1)) * 1000)
            sizes.append(p.stat().st_size / 1e6)
    ts.sort()
    q = lambda f: ts[min(len(ts) - 1, int(f * len(ts)))]  # noqa: E731
    LG.info("decode 30 frames single-thread CPU ms: median=%.0f p10=%.0f p90=%.0f max=%.0f (n=%d); per frame median=%.1f ms; "
            "clip size MB median=%.2f", q(0.5), q(0.1), q(0.9), ts[-1], len(ts), q(0.5) / 30, statistics.median(sizes))
    LG.info("frac clips <=30ms: %.2f", sum(t <= 30 for t in ts) / len(ts))


if __name__ == "__main__":
    main()
