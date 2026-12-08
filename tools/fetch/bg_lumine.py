"""Lumine2-data (HF, CC-BY-4.0) -> data/bg/clips/<game>/*.mp4 via HTTP Range requests (no full-shard download).

  python bg_lumine.py index            # walk tar headers of a few shards per game -> data/_dl/bg/lumine/index.json
  python bg_lumine.py run [--workers 8] [--games a,b] [--target 110]

Resumable at game granularity (data/bg/_parts/lumine__<game>.jsonl marks a finished game).
Per clip: keyframe-aligned 60 source frames (1 s @60fps) fetched by byte range using the moov sample table,
converted to Annex-B in memory, piped to ffmpeg: every 2nd frame -> 1280x720 30fps all-intra H.264.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import threading
import time
from pathlib import Path

import numpy as np
import requests

import bg_common as C

LG = C.setup_log("bg_lumine")
HFB = "https://huggingface.co/datasets/LumineResearch/Lumine2-data"
API = "https://huggingface.co/api/datasets/LumineResearch/Lumine2-data"
IDX = C.DL / "lumine" / "index.json"
SRC_FRAMES = 60
MAX_REC = 6
SHARDS_PER_GAME = 4
SMALL_TARGET = {"call_of_duty": 70}  # same-franchise titles get a smaller quota (8 COD titles)

_tl = threading.local()


def sess() -> requests.Session:
    if not hasattr(_tl, "s"):
        _tl.s = requests.Session()
    return _tl.s


def retry(fn, n=6):
    for i in range(n):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            if i == n - 1:
                raise
            time.sleep(1.5 * (i + 1))
            LG.debug("retry %s: %s", i, e)


class Remote:
    """Range reader for one HF file; caches the signed CDN redirect."""

    def __init__(self, path: str):
        self.url = f"{HFB}/resolve/main/{path}"
        self.loc: str | None = None

    def _resolve(self):
        r = sess().get(self.url, headers={"Range": "bytes=0-0"}, allow_redirects=False, timeout=30)
        if r.status_code in (301, 302, 307):
            self.loc = r.headers["location"]
        else:
            r.raise_for_status()
            self.loc = self.url

    def get(self, a: int, b: int) -> bytes:
        """bytes [a, b] inclusive."""
        def go():
            if not self.loc:
                self._resolve()
            r = sess().get(self.loc, headers={"Range": f"bytes={a}-{b}"}, timeout=120)
            if r.status_code in (400, 401, 403):
                self.loc = None
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            if len(r.content) != b - a + 1:
                raise RuntimeError("short read")
            return r.content
        return retry(go)


# ----------------------------------------------------------------------------- index
def walk_tar(rm: Remote, total: int) -> list[tuple[str, int, int]]:
    off, out = 0, []
    while off < total - 1024:
        h = rm.get(off, off + 511)
        typ = h[156:157]
        size = int(h[124:136].split(b"\0")[0].strip() or b"0", 8)
        if typ == b"x":
            d = rm.get(off + 512, off + 512 + size - 1).decode(errors="replace")
            psz = [int(l.split("size=")[1]) for l in d.split("\n") if " size=" in l]
            off += 512 + ((size + 511) // 512) * 512
            h = rm.get(off, off + 511)
            size = psz[0] if psz else size
        name = h[:100].split(b"\0")[0].decode(errors="replace")
        if not name:
            break
        if name.endswith(".mp4"):
            out.append((name, off + 512, size))
        off += 512 + ((size + 511) // 512) * 512
    return out


def index_game(g: str) -> dict:
    shards = retry(lambda: sess().get(f"{API}/tree/main/{g}/shards", timeout=30).json())
    shards = sorted(shards, key=lambda d: d["path"])
    n = len(shards)
    pick = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, min(n, SHARDS_PER_GAME))))
    res = []
    for i in pick:
        sh = shards[i]
        mp4 = walk_tar(Remote(sh["path"]), sh["size"])
        res.append({"shard": sh["path"], "size": sh["size"], "mp4": mp4})
    return {"n_shards": n, "total_bytes": sum(s["size"] for s in shards), "walked": res}


def cmd_index(a):
    games = [d["path"] for d in retry(lambda: sess().get(f"{API}/tree/main", timeout=30).json())
             if d["type"] == "directory" and d["path"] != "assets"]
    idx = json.loads(IDX.read_text()) if IDX.exists() else {}
    todo = [g for g in games if g not in idx]
    LG.info("index: %d games, %d todo", len(games), len(todo))
    IDX.parent.mkdir(parents=True, exist_ok=True)

    def one(g):
        try:
            return g, index_game(g)
        except Exception as e:  # noqa: BLE001
            LG.error("index %s failed: %s", g, e)
            return g, None

    with cf.ThreadPoolExecutor(10) as ex:
        for g, r in ex.map(one, todo):
            if r:
                idx[g] = r
                nm = sum(len(s["mp4"]) for s in r["walked"])
                LG.info("indexed %s shards=%d walked_mp4=%d", g, r["n_shards"], nm)
                IDX.write_text(json.dumps(idx))
    LG.info("index done: %d games", len(idx))


# ----------------------------------------------------------------------------- clip extraction
def pick_recordings(info: dict) -> list[tuple[str, str, int, int]]:
    """-> [(shard_path, name, mp4_off_in_tar, size)] up to MAX_REC, round-robin across walked shards."""
    per = [[(s["shard"], n, o, z) for n, o, z in s["mp4"] if z > 50_000_000] for s in info["walked"]]
    out, i = [], 0
    while len(out) < MAX_REC and any(per):
        lst = per[i % len(per)]
        if lst:
            out.append(lst.pop(0))
        i += 1
    return out


def load_track(shard: str, off: int, size: int):
    rm = Remote(shard)
    p, moov = 0, None
    for _ in range(12):  # top-level box walk
        h = rm.get(off + p, off + p + 15)
        sz = int.from_bytes(h[:4], "big")
        typ = h[4:8]
        if sz == 1:
            sz = int.from_bytes(h[8:16], "big")
        if sz == 0:
            sz = size - p
        if typ == b"moov":
            moov = rm.get(off + p, off + p + sz - 1)
            break
        p += sz
        if p >= size:
            break
    if moov is None:
        raise RuntimeError("no moov")
    tr = C.parse_moov(moov)
    if tr is None:
        raise RuntimeError("no avc video track")
    return rm, tr


def plan_clips(tr, n: int, rng: random.Random) -> list[int]:
    """n keyframe sample indices spread uniformly in time (stratified jitter)."""
    keys = tr.keys[tr.keys + SRC_FRAMES < tr.count]
    if len(keys) == 0:
        return []
    kt = tr.dts[keys] / tr.timescale
    lo, hi = min(15.0, tr.duration * 0.02), tr.duration - 5
    res = set()
    for i in range(n):
        t = lo + (hi - lo) * (i + rng.uniform(0.05, 0.95)) / n
        res.add(int(keys[int(np.abs(kt - t).argmin())]))
    return sorted(res)


def process_game(g: str, info: dict, target: int) -> dict:
    t0 = time.time()
    rng = random.Random(g)
    quota = next((v for k, v in SMALL_TARGET.items() if g.startswith(k)), target)
    cand_total = int(quota * 1.3)
    recs = pick_recordings(info)
    C.reset_game_dir(g)
    loaded = []
    for shard, name, off, size in recs:
        try:
            rm, tr = load_track(shard, off, size)
            loaded.append((name, rm, off, tr))
        except Exception as e:  # noqa: BLE001
            LG.error("%s %s moov failed: %s", g, name, e)
    if not loaded:
        raise RuntimeError("no usable recording")
    tot_dur = sum(tr.duration for _, _, _, tr in loaded)
    rows, seen_static, rej, fail = [], [], {}, 0
    for name, rm, off, tr in loaded:
        n = max(8, round(cand_total * tr.duration / tot_dur))
        rid = name.split(".")[0][:6]
        for k in plan_clips(tr, n, rng):
            try:
                a = int(tr.offs[k])
                last = k + SRC_FRAMES - 1
                b = int(tr.offs[last] + tr.sizes[last])
                if b - a > 120_000_000:
                    continue
                blob = rm.get(off + a, off + b - 1)
                ab = C.annexb(tr, k, SRC_FRAMES, blob, a)
                t_src = float(tr.dts[k]) / tr.timescale
                out = C.BG / "clips" / g / f"{rid}_{int(t_src * 10):06d}.mp4"
                nf, th = C.encode_clip(ab, out, ["-f", "h264"], 2)
            except Exception as e:  # noqa: BLE001
                fail += 1
                LG.warning("%s %s k=%d failed: %s", g, rid, k, str(e)[:200])
                continue
            if nf < 28:
                rej["short"] = rej.get("short", 0) + 1
                out.unlink(missing_ok=True)
                continue
            st = C.clip_stats(th)
            why = C.reject_reason(st, seen_static)
            if why:
                rej[why] = rej.get(why, 0) + 1
                out.unlink(missing_ok=True)
                continue
            if st["motion"] < 2.0:
                seen_static.append(st["thumb"])
            rows.append({"path": f"clips/{g}/{out.name}", "game": g, "source": "lumine2", "split": "train",
                         "w": C.OUT_W, "h": C.OUT_H, "fps": C.OUT_FPS, "n_frames": nf,
                         "t_src": round(t_src, 2), "rec": rid, "rec_dur": round(tr.duration, 1)})
    # trim to quota by random removal (keeps temporal spread in expectation)
    if len(rows) > quota:
        rng.shuffle(rows)
        for r in rows[quota:]:
            (C.BG / r["path"]).unlink(missing_ok=True)
        rows = sorted(rows[:quota], key=lambda r: (r["rec"], r["t_src"]))
    C.write_part(g, "lumine2", rows)
    LG.info("DONE %s clips=%d recs=%d rejected=%s fail=%d in %.0fs", g, len(rows), len(loaded), rej, fail,
            time.time() - t0)
    return {"game": g, "clips": len(rows)}


def cmd_run(a):
    idx = json.loads(IDX.read_text())
    games = a.games.split(",") if a.games else sorted(idx)
    todo = [g for g in games if not C.part_done(g, "lumine2")]
    LG.info("run: %d games, %d todo, workers=%d", len(games), len(todo), a.workers)

    def one(g):
        try:
            return process_game(g, idx[g], a.target)
        except Exception as e:  # noqa: BLE001
            LG.error("GAME FAILED %s: %s", g, e)
            return {"game": g, "clips": 0}

    with cf.ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(one, todo))
    LG.info("run finished: %d games, %d clips", len(res), sum(r["clips"] for r in res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("index")
    r = sp.add_parser("run")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--games", default="")
    r.add_argument("--target", type=int, default=110)
    a = ap.parse_args()
    {"index": cmd_index, "run": cmd_run}[a.cmd](a)
