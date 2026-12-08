"""Choose the frames of the case_p2 eval set and write them as lossless PNGs.

The choice never looks at any legacy detection (``boxes_v3.json`` / ``dets_*.jsonl``): strata are
defined by time (uniform bins, the two hard windows) and by cheap *scene-type* signals computed on
the video itself (kill-card header present, text density of the chat corner, the results screens).

Output (under ``data/eval/case_p2``):
    frames/f<frame:06d>.png     lossless RGB frames, decoded with PyAV
    frames.jsonl                {frame, pts, t, window, tags, image}   one row per frame, ordered by frame

``frame`` = decode (presentation) index; ``pts`` = decoded PTS in 1/16000 s; ``t = pts / 16000``.

    python -m tools.label.sample_frames            # sample + extract
    python -m tools.label.sample_frames --verify   # also cross-check the frame numbering vs cv2
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from tools.label.common import (
    CASE_ROOT,
    LEGACY_FPS,
    TMP,
    VIDEO,
    frame_png,
    iter_frames,
    save_png_rgb,
    setup_logging,
    video_index,
)

log = logging.getLogger("label.sample")

SEED = 20261208
UNIFORM_BIN_S = 3.0
# (name, t0, t1, core_t0, core_t1): every 3rd frame inside the core, every 6th in the flanks
HARD_WINDOWS = (
    ("hard_0327", 204.0, 212.0, 206.0, 210.0),  # 3:24-3:32, core 3:26-3:30
    ("hard_0435", 272.0, 278.0, 274.0, 276.5),  # 4:32-4:38, core 4:34-4:36.5
)
RESULTS_WINDOW = (756.0, 776.0)  # 12:36-12:56 battle-results / lobby screens
RESULTS_STEP_S = 1.25
N_CHAT = 24
CARD_STEP_FRAMES = 30
PRIORITY = ("hard_0327", "hard_0435", "card", "scoreboard", "chat", "uniform")


def _runs(mask: np.ndarray, gap: int) -> list[tuple[int, int]]:
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out: list[tuple[int, int]] = []
    s = p = int(idx[0])
    for i in idx[1:]:
        if i - p > gap:
            out.append((s, p))
            s = int(i)
        p = int(i)
    out.append((s, p))
    return out


def scene_signals(video: Path = VIDEO) -> dict[str, np.ndarray]:
    """Per-frame scene-type signals (card header correlation, chat-corner edge density, mean luma).

    Cached in /tmp/yolo-ocr-label/timeline.npz; the card template is the header strip
    ("已被击毁，攻击者为:") of a frame where the card is visible (frame 6195).
    """
    cache = TMP / "timeline.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in ("card", "chat", "mean")}
    import av

    ref = next(iter_frames([6195]))[2]
    tpl = cv2.cvtColor(ref, cv2.COLOR_RGB2GRAY)[26:52, 480:800]
    n = len(video_index(video))
    card = np.zeros(n, np.float32)
    chat = np.zeros(n, np.float32)
    mean = np.zeros(n, np.float32)
    with av.open(str(video)) as c:
        vs = c.streams.video[0]
        vs.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(vs)):
            g = fr.to_ndarray(format="gray")
            card[i] = cv2.matchTemplate(g[16:64, 470:810], tpl, cv2.TM_CCOEFF_NORMED).max()
            chat[i] = (np.abs(cv2.Sobel(g[420:700, 0:420], cv2.CV_16S, 1, 0)) > 60).mean()
            mean[i] = g.mean()
    TMP.mkdir(parents=True, exist_ok=True)
    np.savez(cache, card=card, chat=chat, mean=mean)
    return {"card": card, "chat": chat, "mean": mean}


def choose_frames(video: Path = VIDEO) -> dict[int, set[str]]:
    """Return {frame: {tags}} (tags from PRIORITY)."""
    vi = video_index(video)
    n = len(vi)
    rng = np.random.default_rng(SEED)
    sig = scene_signals(video)
    tags: dict[int, set[str]] = defaultdict(set)
    dur = float(vi.t(n - 1))

    # uniform: one random frame in every 3 s bin
    nb = int(np.ceil(dur / UNIFORM_BIN_S))
    for b in range(nb):
        lo = vi.frame_at(b * UNIFORM_BIN_S)
        hi = min(n - 1, vi.frame_at(min(dur, (b + 1) * UNIFORM_BIN_S)))
        tags[int(rng.integers(lo, hi + 1))].add("uniform")

    # hard windows: dense in the core, half as dense in the flanks
    for name, t0, t1, c0, c1 in HARD_WINDOWS:
        f0, f1, g0, g1 = vi.frame_at(t0), vi.frame_at(t1), vi.frame_at(c0), vi.frame_at(c1)
        for f in range(f0, f1 + 1):
            step = 3 if g0 <= f < g1 else 6
            if (f - f0) % step == 0:
                tags[f].add(name)

    # kill cards (header template visible): every ~1 s inside each episode
    for s, e in _runs(sig["card"] > 0.55, gap=15):
        for f in range(s, e + 1, CARD_STEP_FRAMES):
            tags[f].add("card")

    # results / lobby screens at the end of the match
    f0, f1 = vi.frame_at(RESULTS_WINDOW[0]), vi.frame_at(RESULTS_WINDOW[1])
    for f in np.linspace(f0, f1, int((RESULTS_WINDOW[1] - RESULTS_WINDOW[0]) / RESULTS_STEP_S) + 1).astype(int):
        tags[int(f)].add("scoreboard")

    # chat-corner text: stratified random over the frames where that corner is text-dense and not a black frame
    cand = np.flatnonzero((sig["chat"] > 0.03) & (sig["mean"] > 20) & (sig["card"] < 0.55))
    if cand.size:
        picks = np.array_split(cand, N_CHAT)
        for chunk in picks:
            if chunk.size:
                tags[int(rng.choice(chunk))].add("chat")
    return tags


def primary(tag_set: set[str]) -> str:
    for p in PRIORITY:
        if p in tag_set:
            return p
    return "uniform"


def write_frames(tags: dict[int, set[str]], root: Path = CASE_ROOT, video: Path = VIDEO) -> list[dict]:
    vi = video_index(video)
    rows: list[dict] = []
    for frame, pts, rgb in iter_frames(tags.keys(), video):
        save_png_rgb(frame_png(frame, root), rgb)
        t = pts * vi.time_base
        rows.append(
            {
                "frame": frame,
                "pts": pts,
                "t": round(t, 6),
                "window": primary(tags[frame]),
                "tags": sorted(tags[frame], key=PRIORITY.index),
                "image": f"frames/f{frame:06d}.png",
            }
        )
    rows.sort(key=lambda r: r["frame"])
    with (root / "frames.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info("wrote %d frames + frames.jsonl to %s", len(rows), root)
    return rows


def verify_numbering(rows: list[dict], n_check: int = 12, root: Path = CASE_ROOT, video: Path = VIDEO) -> dict:
    """Cross-check the frame numbering: (1) round(PTS * cv2 fps) == frame for *every* picture,
    (2) a sequential cv2.VideoCapture read lands on the same picture as the PyAV frame (pixel diff
    smaller to idx than to idx+-1) for a sample of the written PNGs."""
    vi = video_index(video)
    r = np.round(vi.pts * vi.time_base * LEGACY_FPS).astype(np.int64)
    mismatches = int((r != np.arange(len(vi))).sum())
    max_dev = float(np.abs(vi.pts * vi.time_base - np.arange(len(vi)) / LEGACY_FPS).max())
    cap = cv2.VideoCapture(str(video))
    cv_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = [rows[i]["frame"] for i in np.linspace(5, len(rows) - 5, n_check).astype(int)]
    ok = 0
    detail = []
    for f in picks:
        diffs = {}
        for d in (-1, 0, 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f + d)
            okr, bgr = cap.read()
            png = cv2.imread(str(frame_png(f, root)))
            diffs[d] = float(np.abs(bgr.astype(np.int16) - png.astype(np.int16)).mean()) if okr else 1e9
        best = min(diffs, key=diffs.get)
        ok += best == 0
        detail.append((f, round(diffs[0], 2), best))
    res = {
        "n_pictures_pyav": len(vi),
        "n_pictures_cv2": cv_n,
        "round(pts*fps)!=frame": mismatches,
        "max |pts - frame/fps| s": round(max_dev, 4),
        "cv2 seek check": f"{ok}/{len(picks)} sampled frames best-match at offset 0",
        "detail (frame, mean abs diff at 0, best offset)": detail,
    }
    log.info("numbering verification: %s", json.dumps(res, ensure_ascii=False))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=CASE_ROOT)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    a = ap.parse_args()
    setup_logging("sample_frames")
    tags = choose_frames()
    cnt: dict[str, int] = defaultdict(int)
    for ts in tags.values():
        cnt[primary(ts)] += 1
    log.info("plan: %d frames; primary window counts: %s", len(tags), dict(cnt))
    if a.dry_run:
        return
    rows = write_frames(tags, a.root)
    if a.verify:
        verify_numbering(rows, root=a.root)


if __name__ == "__main__":
    main()
