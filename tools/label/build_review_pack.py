"""Cut the frames into review chunks and render the images a reviewer looks at.

Per frame (``chunk_XX/images``):
    f<frame>_a_full.png      the frame at 1:1 with the candidate outlines + numbers and edge rulers (1 image)
    f<frame>_b_zoom<k>.png   one sheet (rarely two) of magnified tiles: every candidate, the kill-feed / chat
                             corner, red text lines and OCR text lines that no candidate covers.  Tiles are 3-4x
                             with rulers in *frame* pixels; dark-red candidate tiles carry a second row with the
                             stretched R plane.  Frames without any text of interest get the full image only.
Per hard window (``chunk_XX/strips``):
    s_<first>_<last>.png     time strip: the same region cropped from 5 consecutive frames, stacked.
Per chunk: ``chunk.md`` (what the reviewer reads), ``chunk.json`` (machine readable), ``result_skeleton.json``.

    python -m tools.label.build_review_pack [--chunk-size 36] [--only chunk_03]
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from tools.label.candidates import CUES_DIR, load_candidates
from tools.label.common import (
    CASE_ROOT,
    CHUNKS_DIR,
    FRAME_H,
    FRAME_W,
    TARGET,
    Box,
    box_cover,
    clip_box,
    fmt_time,
    frame_png,
    load_frame_table,
    load_png_rgb,
    round_box,
    save_png_rgb,
    setup_logging,
)
from tools.label.cues import CHAT_ROI, KILLFEED_ROI
from tools.label.legacy import target_sim
from tools.label.render import Tile, annotate_full, make_tile, pack_sheets
from tools.label.sample_frames import HARD_WINDOWS
from tools.label.common import video_index

log = logging.getLogger("label.pack")

STRIP_GROUP = 5
STRIP_ROI_MAX = (250, 48)
MAX_SHEETS = 1  # gameplay frames: full image + one zoom sheet
MAX_SHEETS_UI = 2  # menu / results screens: dense text
HUD_ZONE = (0, 0, 340, 130)  # static flight HUD, top-left
WATERMARK_ZONE = (990, 10, 1275, 85)  # uploader watermark, present in every frame
DEBUG_LINE_Y = 705  # FPS / ping / build id line at the very bottom


# ------------------------------------------------------------------------------------------- chunking


def plan_chunks(rows: list[dict[str, Any]], chunk_size: int) -> list[list[dict[str, Any]]]:
    """Split the time-ordered frames into chunks; every hard window forms its own chunks."""
    vi = video_index()
    ranges = [(vi.frame_at(t0), vi.frame_at(t1), name) for name, t0, t1, _, _ in HARD_WINDOWS]
    segs: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = []
    cur_key: str | None = None
    for r in rows:
        key = next((n for a, b, n in ranges if a <= r["frame"] <= b), "free")
        if key != cur_key and cur:
            segs.append(cur)
            cur = []
        cur_key = key
        cur.append(r)
    if cur:
        segs.append(cur)
    chunks: list[list[dict[str, Any]]] = []
    for seg in segs:
        k = max(1, int(np.ceil(len(seg) / (chunk_size + 4))))
        for part in np.array_split(np.arange(len(seg)), k):
            chunks.append([seg[i] for i in part])
    return chunks


# ------------------------------------------------------------------------------------------ tile choice


def _in(box: Box, roi: tuple[int, int, int, int]) -> bool:
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    return roi[0] <= cx <= roi[2] and roi[1] <= cy <= roi[3]


def _pad(box: Box, px: float, py: float) -> Box:
    return clip_box((box[0] - px, box[1] - py, box[2] + 2 * px, box[3] + 2 * py))


def _union(boxes: list[Box]) -> Box:
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return (x0, y0, x1 - x0, y1 - y0)


def _src_short(c: dict[str, Any]) -> str:
    return "+".join(s for s in c["src"])


def build_tiles(rgb: np.ndarray, row: dict[str, Any], cands: list[dict[str, Any]], cues: dict[str, Any]) -> list[Tile]:
    """Tiles in priority order: candidates, corner tiles, red-line scans, OCR-line scans (last ones are dropped first)."""
    tiles: list[Tile] = []
    covered: list[Box] = []
    kf = [c for c in cands if c["kind_guess"] == "killfeed"]
    ch = [c for c in cands if c["kind_guess"] == "chat"]
    others = [c for c in cands if c["kind_guess"] not in ("killfeed", "chat")]

    for c in others:
        box = tuple(c["box"])
        roi = _pad(box, 10, 4 if c["loose"] else 8)
        lab = f"#{c['id']} {c['kind_guess']}  src: {_src_short(c)}  box {int(box[0])},{int(box[1])} {int(box[2])}x{int(box[3])}"
        tiles.append(make_tile(rgb, roi, lab, [(box, c["id"])], stretch=True, max_scale=2.0 if c["loose"] else 4.0, min_scale=1.5 if c["loose"] else 2.0))
        covered.append(roi)

    # corner tiles (kill-feed / chat) when they hold any text; candidates inside are outlined
    for name, roi_def, group in (("killfeed", KILLFEED_ROI, kf), ("chat", CHAT_ROI, ch)):
        items = [tuple(o["box"]) for o in cues["ocr"] if _in(tuple(o["box"]), roi_def)]
        items += [tuple(r["box"]) for r in cues["red"] if _in(tuple(r["box"]), roi_def)]
        items += [tuple(c["box"]) for c in group]
        if not items:
            continue
        u = _union(items)
        roi = _pad(u, 6, 6)
        if name == "killfeed":
            roi = clip_box((max(roi[0], roi_def[0] - 20), roi[1], min(roi[2], FRAME_W - max(roi[0], roi_def[0] - 20)), roi[3]))
        ids = ",".join(f"#{c['id']}" for c in group) or "none"
        lab = f"{name} corner  candidates: {ids}  roi {int(roi[0])},{int(roi[1])} {int(roi[2])}x{int(roi[3])}"
        tiles.append(make_tile(rgb, roi, lab, [(tuple(c["box"]), c["id"]) for c in group], max_scale=3.0, stretch=True))
        covered.append(roi)

    # scan tiles: wide-ish red lines without a candidate (nameplates of other players, distance labels ...)
    card_roi = (480, 28, 800, 210) if row.get("card_visible") else (0, 0, 0, 0)
    reds = [
        tuple(r["box"])
        for r in cues["red"]
        if r["box"][2] >= 70 and not _in(tuple(r["box"]), KILLFEED_ROI) and not _in(tuple(r["box"]), CHAT_ROI) and not _in(tuple(r["box"]), card_roi)
    ]
    reds = [b for b in reds if not any(box_cover(b, cv) >= 0.6 for cv in covered)]
    reds.sort(key=lambda b: -b[2])
    for k, b in enumerate(reds[:5], 1):
        roi = _pad(b, 8, 7)
        tiles.append(make_tile(rgb, roi, f"scan R{k}: red text, no candidate  x{int(b[0])} y{int(b[1])} w{int(b[2])}", max_scale=3.5, stretch=True))
        covered.append(roi)

    # other readable lines (OCR) that nothing above covers: banners, card text, menu rows ...  Gameplay frames only get
    # lines that look somewhat like the target; menu / results screens (UI-dense) get the longer lines as a reading aid.
    ui_dense = len(cues["ocr"]) >= 14 or row["window"] == "scoreboard"
    cap = 10 if ui_dense else 3
    lines = []
    for o in cues["ocr"]:
        b = tuple(o["box"])
        txt = o["text"]
        if len(txt) < 4 or o["conf"] < 0.5 or _in(b, KILLFEED_ROI) or _in(b, CHAT_ROI) or _in(b, WATERMARK_ZONE) or b[1] >= DEBUG_LINE_Y:
            continue
        if _in(b, card_roi) or any(box_cover(b, cv) >= 0.6 for cv in covered):
            continue
        sim = target_sim(txt)
        if not ui_dense and (sim < 0.15 or _in(b, HUD_ZONE)):
            continue
        if ui_dense and sim < 0.15 and len(txt) < 6:
            continue
        lines.append((sim * 10 + len(txt) * o["conf"], b, txt))
    lines.sort(key=lambda t: -t[0])
    for k, (_, b, txt) in enumerate(lines[:cap], 1):
        roi = _pad(b, 8, 6)
        tiles.append(make_tile(rgb, roi, f"scan T{k}: OCR line '{txt[:24]}'  x{int(b[0])} y{int(b[1])}", max_scale=2.5, stretch=True))
        covered.append(roi)
    return tiles


# ----------------------------------------------------------------------------------------------- strips


def build_strips(group: list[dict[str, Any]], cand_by_frame: dict[int, dict[str, Any]], out_dir: Path) -> dict[str, Any] | None:
    """One time strip for ``group`` (consecutive hard-window frames): per frame a crop that follows the plate-like
    candidate nearest to the previous row (so the same object can be compared), stacked top to bottom."""
    per: list[list[Box]] = []
    for r in group:
        per.append([tuple(c["box"]) for c in cand_by_frame[r["frame"]]["candidates"] if c["kind_guess"] == "nameplate" and not c["loose"]])  # type: ignore[misc]
    allb = [b for bs in per for b in bs]
    if not allb:
        return None
    ctr = np.median(np.array([[b[0] + b[2] / 2, b[1] + b[3] / 2] for b in allb]), axis=0)
    prev = (float(ctr[0]), float(ctr[1]))
    w, h = STRIP_ROI_MAX
    tiles = []
    rois = []
    for r, bs in zip(group, per):
        if bs:
            b = min(bs, key=lambda b: (b[0] + b[2] / 2 - prev[0]) ** 2 + (b[1] + b[3] / 2 - prev[1]) ** 2)
            prev = (b[0] + b[2] / 2, b[1] + b[3] / 2)
        roi = clip_box((prev[0] - w / 2, prev[1] - h / 2, w, h))
        rois.append(round_box(roi))
        rgb = load_png_rgb(frame_png(r["frame"]))
        tiles.append(make_tile(rgb, roi, f"f{r['frame']}  t={fmt_time(r['t'])}  roi x{int(roi[0])} y{int(roi[1])}", stretch=True, max_scale=3.8))
    sheets = pack_sheets(tiles, gap=3, max_h=1500)
    name = f"s_{group[0]['frame']}_{group[-1]['frame']}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_png_rgb(out_dir / name, sheets[0])
    return {"file": f"strips/{name}", "frames": [r["frame"] for r in group], "rois": rois}


# --------------------------------------------------------------------------------------------- one chunk


def build_chunk(idx: int, rows: list[dict[str, Any]], cand_by_frame: dict[int, dict[str, Any]], root: Path) -> dict[str, Any]:
    name = f"chunk_{idx:02d}"
    cdir = root / name
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "images").mkdir(parents=True)
    frames_out: list[dict[str, Any]] = []
    n_images = 0
    for r in rows:
        f = r["frame"]
        rgb = load_png_rgb(frame_png(f))
        cands = cand_by_frame[f]["candidates"]
        cues = json.loads((CUES_DIR / f"f{f:06d}.json").read_text(encoding="utf-8"))
        full = annotate_full(rgb, [(tuple(c["box"]), c["id"]) for c in cands])  # type: ignore[misc]
        imgs = [f"images/f{f:06d}_a_full.png"]
        save_png_rgb(cdir / imgs[0], full)
        tiles = build_tiles(rgb, {**r, "card_visible": cand_by_frame[f]["card_visible"]}, cands, cues)
        if tiles:
            sheets = pack_sheets(tiles)
            ui_dense = len(cues["ocr"]) >= 14 or r["window"] == "scoreboard"
            keep = MAX_SHEETS_UI if ui_dense else MAX_SHEETS
            if len(sheets) > keep:
                log.info("frame %d: %d zoom sheets -> keeping %d (lowest-priority scan tiles dropped)", f, len(sheets), keep)
                sheets = sheets[:keep]
            for k, sh in enumerate(sheets, 1):
                p = f"images/f{f:06d}_b_zoom{k}.png"
                save_png_rgb(cdir / p, sh)
                imgs.append(p)
        n_images += len(imgs)
        frames_out.append(
            {
                "frame": f,
                "t": r["t"],
                "time": fmt_time(r["t"]),
                "window": r["window"],
                "tags": r["tags"],
                "images": imgs,
                "card_visible": cand_by_frame[f]["card_visible"],
                "candidates": cands,
            }
        )
    strips: list[dict[str, Any]] = []
    hard_rows = [r for r in rows if r["window"].startswith("hard")]
    for i in range(0, len(hard_rows), STRIP_GROUP):
        g = hard_rows[i : i + STRIP_GROUP]
        if len(g) >= 2:
            s = build_strips(g, cand_by_frame, cdir / "strips")
            if s:
                strips.append(s)
    n_images += len(strips)
    manifest = {
        "chunk": name,
        "target": TARGET,
        "n_frames": len(rows),
        "n_images": n_images,
        "frames": frames_out,
        "strips": strips,
    }
    (cdir / "chunk.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    skeleton = {
        "chunk": name,
        "reviewer": "FILL_IN_YOUR_ID",
        "schema": 1,
        "frames": [
            {
                "frame": fo["frame"],
                "scan": None,
                "candidates": [
                    {"id": c["id"], "verdict": None, "kind": None, "certainty": None, "box": None, "text_read": "", "note": ""}
                    for c in fo["candidates"]
                ],
                "extra": [],
                "note": "",
            }
            for fo in frames_out
        ],
    }
    (cdir / "result_skeleton.json").write_text(json.dumps(skeleton, ensure_ascii=False, indent=1), encoding="utf-8")
    (cdir / "chunk.md").write_text(render_md(manifest), encoding="utf-8")
    log.info("%s: %d frames, %d images (%d strips)", name, len(rows), n_images, len(strips))
    return manifest


def render_md(m: dict[str, Any]) -> str:
    lines = [
        f"# {m['chunk']}  ({m['n_frames']} frames, {m['n_images']} images)",
        "",
        f"Target string: `{m['target']}`.  Read `tools/label/REVIEW_GUIDE.md` first (repo root: /home/lishuyu/Codes/yolo-ocr).",
        "Image paths below are relative to this directory.  Per frame: view the images in the listed order, then fill that frame's",
        f"block of the result file `data/eval/case_p2/review/results/{m['chunk']}.json` (copy of `result_skeleton.json`), then run",
        f"`python -m tools.label.review validate|refine data/eval/case_p2/review/results/{m['chunk']}.json`.",
        "",
    ]
    if m["strips"]:
        lines.append("## Time strips (hard window; same region of consecutive frames, top to bottom)")
        for s in m["strips"]:
            lines.append(f"- `{s['file']}`  frames {s['frames'][0]}..{s['frames'][-1]}  each row's roi is in its header")
        lines.append("")
    for fo in m["frames"]:
        lines.append(f"## frame {fo['frame']}  t={fo['time']}  window={fo['window']}" + ("  [kill card on screen]" if fo["card_visible"] else ""))
        lines.append("images: " + "  ".join(f"`{p}`" for p in fo["images"]))
        if not fo["candidates"]:
            lines.append("candidates: none (scan the frame yourself)")
        for c in fo["candidates"]:
            txt = f"  text='{c['text']}'" if c["text"] else ""
            loose = "  LOOSE-BOX" if c["loose"] else ""
            b = c["box"]
            lines.append(f"- #{c['id']} {c['kind_guess']}  box [{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}]  src {','.join(c['src'])}{txt}{loose}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunk-size", type=int, default=36)
    ap.add_argument("--only", default="", help="build just this chunk id (e.g. chunk_03)")
    ap.add_argument("--root", type=Path, default=CHUNKS_DIR)
    a = ap.parse_args()
    setup_logging("build_review_pack")
    rows = load_frame_table()
    cands = load_candidates()
    chunks = plan_chunks(rows, a.chunk_size)
    log.info("%d chunks: sizes %s", len(chunks), [len(c) for c in chunks])
    summary = []
    for i, ch in enumerate(chunks):
        name = f"chunk_{i:02d}"
        if a.only and name != a.only:
            continue
        m = build_chunk(i, ch, cands, a.root)
        summary.append({"chunk": name, "frames": m["n_frames"], "images": m["n_images"], "first": ch[0]["frame"], "last": ch[-1]["frame"], "t0": fmt_time(ch[0]["t"]), "t1": fmt_time(ch[-1]["t"])})
    if not a.only:
        (a.root / "chunks.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
        for s in summary:
            log.info("%s", s)


if __name__ == "__main__":
    main()
