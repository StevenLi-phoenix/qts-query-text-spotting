"""Shared helpers for the background-clip library (data/bg): logging, MP4 sample-table parsing,
Annex-B conversion, clip encoding + quality statistics.

Run scripts with:  uv run --no-project --with requests --with numpy python tools/fetch/bg_*.py
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BG = ROOT / "data" / "bg"
DL = ROOT / "data" / "_dl" / "bg"
PARTS = BG / "_parts"
LOGS = ROOT / "logs"

OUT_W, OUT_H, OUT_FPS, CLIP_FRAMES = 1280, 720, 30, 30
THUMB_W, THUMB_H = 64, 36


def setup_log(name: str) -> logging.Logger:
    LOGS.mkdir(parents=True, exist_ok=True)
    lg = logging.getLogger(name)
    lg.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.FileHandler(LOGS / f"{name}.log"), logging.StreamHandler(sys.stderr)):
        h.setFormatter(fmt)
        lg.addHandler(h)
    return lg


# ----------------------------------------------------------------------------- MP4 parsing
def iter_boxes(buf: bytes, start: int = 0, end: int | None = None):
    """Yield (type, payload_start, box_end) for the boxes in buf[start:end]."""
    end = len(buf) if end is None else end
    p = start
    while p + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[p:p + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", buf[p + 8:p + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - p
        if size < hdr:
            break
        yield typ.decode("latin1"), p + hdr, min(p + size, end)
        p += size


def find_box(buf, path, start=0, end=None):
    """Find the first box along a path like ['moov','trak']; returns (payload_start, box_end) or None."""
    cur = (start, len(buf) if end is None else end)
    for name in path:
        for typ, ps, be in iter_boxes(buf, *cur):
            if typ == name:
                cur = (ps, be)
                break
        else:
            return None
    return cur


class VideoTrack:
    """Sample table of the first video track: per-sample offset/size/dts/keyframe flag + avcC."""


def parse_moov(moov: bytes) -> VideoTrack | None:
    """moov: the full 'moov' box bytes (header included)."""
    top = list(iter_boxes(moov))
    if not top or top[0][0] != "moov":
        return None
    for typ, ps, be in iter_boxes(moov, top[0][1], top[0][2]):
        if typ != "trak":
            continue
        hdlr = find_box(moov, ["mdia", "hdlr"], ps, be)
        if not hdlr or moov[hdlr[0] + 8:hdlr[0] + 12] != b"vide":
            continue
        mdhd = find_box(moov, ["mdia", "mdhd"], ps, be)
        ver = moov[mdhd[0]]
        timescale = struct.unpack(">I", moov[mdhd[0] + (20 if ver == 1 else 12):][:4])[0]
        stbl = find_box(moov, ["mdia", "minf", "stbl"], ps, be)
        if not stbl:
            continue
        boxes = {t: (a, b) for t, a, b in iter_boxes(moov, *stbl)}
        # codec config
        stsd = moov[boxes["stsd"][0]:boxes["stsd"][1]]
        if b"avc1" not in stsd[:24] and b"avc3" not in stsd[:24]:
            return None
        i = stsd.find(b"avcC")
        if i < 0:
            return None
        c = stsd[i + 4:]
        nal_len = (c[4] & 3) + 1
        q, nsps = 6, c[5] & 0x1F
        ps_list = []
        for _ in range(nsps):
            n = struct.unpack(">H", c[q:q + 2])[0]
            ps_list.append(c[q + 2:q + 2 + n])
            q += 2 + n
        npps = c[q]
        q += 1
        for _ in range(npps):
            n = struct.unpack(">H", c[q:q + 2])[0]
            ps_list.append(c[q + 2:q + 2 + n])
            q += 2 + n

        def u32(name, skip):
            a, b = boxes[name]
            return np.frombuffer(moov, dtype=">u4", count=(b - a - skip) // 4, offset=a + skip)

        # stsz
        a, b = boxes["stsz"]
        fixed, count = struct.unpack(">II", moov[a + 4:a + 12])
        sizes = np.full(count, fixed, np.int64) if fixed else u32("stsz", 12)[:count].astype(np.int64)
        # stts -> dts
        st = u32("stts", 8).reshape(-1, 2).astype(np.int64)
        dts = np.concatenate([[0], np.cumsum(np.repeat(st[:, 1], st[:, 0]))])[:count]
        # stsc + chunk offsets
        sc = u32("stsc", 8).reshape(-1, 3).astype(np.int64)
        if "stco" in boxes:
            a, b = boxes["stco"]
            co = u32("stco", 8).astype(np.int64)
        else:
            a, b = boxes["co64"]
            co = np.frombuffer(moov, dtype=">u8", count=(b - a - 8) // 8, offset=a + 8).astype(np.int64)
        nch = len(co)
        runs_end = np.append(sc[1:, 0] - 1, nch)
        spc = np.repeat(sc[:, 1], runs_end - (sc[:, 0] - 1))[:nch]
        chunk_of = np.repeat(np.arange(nch), spc)[:count]
        excl = np.cumsum(sizes) - sizes
        first = np.cumsum(spc) - spc
        offs = co[chunk_of] + excl - excl[first[chunk_of]]
        # keyframes
        if "stss" in boxes:
            key = u32("stss", 8).astype(np.int64) - 1
        else:
            key = np.arange(count)
        t = VideoTrack()
        t.timescale, t.nal_len, t.param_sets = timescale, nal_len, ps_list
        t.sizes, t.offs, t.dts, t.keys = sizes, offs, dts, key
        t.count = count
        t.duration = float(dts[-1] + (st[-1, 1] if len(st) else 0)) / timescale
        return t
    return None


def annexb(track: VideoTrack, k: int, n: int, blob: bytes, blob_off: int) -> bytes:
    """Convert samples [k, k+n) (offsets are absolute in the mp4; blob starts at blob_off) to Annex-B."""
    out = [b"".join(b"\x00\x00\x00\x01" + p for p in track.param_sets)]
    L = track.nal_len
    for s in range(k, k + n):
        o = int(track.offs[s]) - blob_off
        end = o + int(track.sizes[s])
        while o + L <= end:
            ln = int.from_bytes(blob[o:o + L], "big")
            o += L
            out.append(b"\x00\x00\x00\x01")
            out.append(blob[o:o + ln])
            o += ln
    return b"".join(out)


# ----------------------------------------------------------------------------- encode + stats
COLOR = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def encode_clip(stream: bytes | None, out: Path, in_fmt: list[str], pick_every: int, extra_vf: str = "", src: Path | None = None) -> tuple[int, np.ndarray]:
    """Decode `stream` (ffmpeg stdin), take every `pick_every`-th frame, scale to 1280x720, encode all-intra
    H.264 (CAVLC, CRF16) to `out`; returns (n_frames, thumbs[n,36,64] uint8 luma)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    sel = f"select='not(mod(n\\,{pick_every}))',setpts=N/({OUT_FPS}*TB)," if pick_every > 1 else f"setpts=N/({OUT_FPS}*TB),"
    fc = (f"[0:v]{sel}{extra_vf}scale={OUT_W}:{OUT_H}:flags=bicubic,format=yuv420p,split[a][b];"
          f"[b]scale={THUMB_W}:{THUMB_H}:flags=area,format=gray[t]")
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", *in_fmt, "-i", (str(src) if src else "pipe:0"), "-an",
           "-filter_complex", fc, "-filter_threads", "1", "-filter_complex_threads", "1",
           "-map", "[a]", "-frames:v", str(CLIP_FRAMES), "-r", str(OUT_FPS), "-fps_mode", "cfr",
           "-c:v", "libx264", "-preset", "faster", "-crf", "20", "-profile:v", "high", "-coder", "0", "-bf", "0",
           "-x264-params", "keyint=1:min-keyint=1:threads=1:lookahead-threads=1:sliced-threads=0",
           *COLOR, "-movflags", "+faststart", "-f", "mp4", str(tmp),
           "-map", "[t]", "-frames:v", str(CLIP_FRAMES), "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
    r = subprocess.run(cmd, input=stream if src is None else None, capture_output=True)
    if r.returncode != 0 or not tmp.exists():
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"ffmpeg failed rc={r.returncode}: {r.stderr[-300:].decode(errors='replace')}")
    sz = THUMB_W * THUMB_H
    n = len(r.stdout) // sz
    thumbs = np.frombuffer(r.stdout[: n * sz], np.uint8).reshape(n, THUMB_H, THUMB_W)
    os.replace(tmp, out)
    return n, thumbs


def clip_stats(th: np.ndarray) -> dict:
    f = th.astype(np.float32)
    mid = f[len(f) // 2]
    return {
        "mean": float(f.mean()),
        "std": float(f.reshape(len(f), -1).std(axis=1).mean()),
        "motion": float(np.abs(f[-1] - f[0]).mean()),
        "thumb": mid,
    }


def reject_reason(st: dict, seen_static: list[np.ndarray]) -> str | None:
    """Quality filter: near-black / near-flat / static near-duplicate of an already accepted clip."""
    if st["mean"] < 24:
        return "black"
    if st["mean"] > 232:
        return "white"
    if st["std"] < 7:
        return "flat"
    if st["motion"] < 2.0:
        for o in seen_static:
            if float(np.abs(st["thumb"] - o).mean()) < 6.0:
                return "static_dup"
    return None


def write_part(game: str, source: str, rows: list[dict]) -> None:
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{source}__{game}.jsonl"
    tmp = p.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    os.replace(tmp, p)


def part_done(game: str, source: str) -> bool:
    return (PARTS / f"{source}__{game}.jsonl").exists()


def reset_game_dir(game: str) -> None:
    d = BG / "clips" / game
    if d.exists() and d.resolve().parent == (BG / "clips").resolve():
        shutil.rmtree(d)
