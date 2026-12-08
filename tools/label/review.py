"""Reviewer-facing tools: validate a result file, snap boxes to the ink, render the echo sheets.

    python -m tools.label.review validate <result.json>      # format / completeness check, exit 1 on errors
    python -m tools.label.review refine   <result.json>      # snap boxes to ink, write <result>.refined.json
                                                             # and echo sheets (raw box yellow, snapped box green)

Result file (written by the reviewer, see REVIEW_GUIDE.md)::

    {"chunk": "chunk_03", "reviewer": "<id>", "schema": 1, "frames": [
      {"frame": 6195, "scan": "done", "note": "",
       "candidates": [{"id": 1, "verdict": "confirm|adjust|reject", "kind": "nameplate", "certainty": "sure|unsure",
                       "box": [x, y, w, h] | null, "text_read": "...", "note": "", "wrapped": false,
                       "coverage": 1.0, "track": "a", "snap": true}],
       "extra":      [{"box": [x, y, w, h], "kind": "...", "certainty": "...", "text_read": "...", "note": ""}]}]}
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from tools.label.common import (
    CASE_ROOT,
    CERTAINTIES,
    CHUNKS_DIR,
    FRAME_H,
    FRAME_W,
    KINDS,
    RESULTS_DIR,
    Box,
    clip_box,
    frame_png,
    load_png_rgb,
    round_box,
    save_png_rgb,
    setup_logging,
)
from tools.label.legacy import target_sim
from tools.label.render import make_tile, pack_sheets

log = logging.getLogger("label.review")

VERDICTS = ("confirm", "adjust", "reject")
ECHO_MAX_TILES = 44  # echo sheets show every CHECK instance plus a sample of the rest, so a chunk needs <= ~4 sheets


# ------------------------------------------------------------------------------------------- loading


@dataclass
class Instance:
    frame: int
    box: Box  # reviewer's box (or the candidate's box when confirmed as is)
    kind: str
    certainty: str
    text_read: str = ""
    note: str = ""
    cand: int | None = None  # candidate id, None for 'extra'
    wrapped: bool = False
    coverage: float = 1.0
    track: str = ""
    nosnap: bool = False
    box_snapped: Box | None = None
    snap: dict[str, Any] = field(default_factory=dict)


@dataclass
class Rejected:
    frame: int
    cand: int
    reason: str


def chunk_manifest(chunk: str, chunks_dir: Path = CHUNKS_DIR) -> dict[str, Any]:
    return json.loads((chunks_dir / chunk / "chunk.json").read_text(encoding="utf-8"))


def _is_box(b: Any) -> bool:
    return isinstance(b, (list, tuple)) and len(b) == 4 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in b)


def validate_result(res: dict[str, Any], manifest: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return (errors, warnings)."""
    errs: list[str] = []
    warns: list[str] = []
    if res.get("chunk") != manifest["chunk"]:
        errs.append(f"chunk is {res.get('chunk')!r}, expected {manifest['chunk']!r}")
    if not isinstance(res.get("reviewer"), str) or not res["reviewer"] or res["reviewer"] == "FILL_IN_YOUR_ID":
        errs.append("reviewer must be a non-empty id string")
    got = {f.get("frame"): f for f in res.get("frames", [])}
    for fo in manifest["frames"]:
        fn = fo["frame"]
        f = got.get(fn)
        if f is None:
            errs.append(f"frame {fn}: missing")
            continue
        if f.get("scan") != "done":
            errs.append(f"frame {fn}: scan must be \"done\" (independent full-frame scan)")
        ids = {c["id"]: c for c in fo["candidates"]}
        seen: set[int] = set()
        for ce in f.get("candidates", []):
            cid = ce.get("id")
            if cid not in ids:
                errs.append(f"frame {fn}: unknown candidate id {cid}")
                continue
            if cid in seen:
                errs.append(f"frame {fn}: candidate {cid} listed twice")
            seen.add(cid)
            v = ce.get("verdict")
            tag = f"frame {fn} cand {cid}"
            if v not in VERDICTS:
                errs.append(f"{tag}: verdict must be one of {VERDICTS}, got {v!r}")
                continue
            if v == "reject":
                if not ce.get("note"):
                    warns.append(f"{tag}: rejected without a note (write why: other player / different text / not text ...)")
                continue
            errs += _check_instance(tag, ce, need_box=(v == "adjust" or ids[cid]["loose"]), warns=warns)
        for cid in ids:
            if cid not in seen:
                errs.append(f"frame {fn}: candidate {cid} has no entry")
        for k, ex in enumerate(f.get("extra", []), 1):
            errs += _check_instance(f"frame {fn} extra {k}", ex, need_box=True, warns=warns)
    for fn in got:
        if fn not in {fo["frame"] for fo in manifest["frames"]}:
            errs.append(f"frame {fn}: not part of this chunk")
    return errs, warns


def _check_instance(tag: str, e: dict[str, Any], need_box: bool, warns: list[str]) -> list[str]:
    errs: list[str] = []
    if e.get("kind") not in KINDS:
        errs.append(f"{tag}: kind must be one of {KINDS}, got {e.get('kind')!r}")
    if e.get("certainty") not in CERTAINTIES:
        errs.append(f"{tag}: certainty must be one of {CERTAINTIES}, got {e.get('certainty')!r}")
    b = e.get("box")
    if b is None:
        if need_box:
            errs.append(f"{tag}: box [x,y,w,h] is required here")
    elif not _is_box(b):
        errs.append(f"{tag}: box must be 4 numbers [x,y,w,h]")
    else:
        x, y, w, h = b
        if w < 6 or h < 5 or x < -1 or y < -1 or x + w > FRAME_W + 1 or y + h > FRAME_H + 1:
            errs.append(f"{tag}: box {b} is outside the 1280x720 frame or too small")
        elif w > 420 or h > 60:
            warns.append(f"{tag}: box {b} is very large for one name; it should cover the name only")
    cov = e.get("coverage", 1.0)
    if not isinstance(cov, (int, float)) or not 0 < cov <= 1:
        errs.append(f"{tag}: coverage must be in (0, 1]")
    text = e.get("text_read", "")
    if not text:
        errs.append(f"{tag}: text_read is required (what you can read; '?' for unreadable characters)")
    elif e.get("certainty") == "sure" and target_sim(text) < 0.7 and not e.get("wrapped") and cov >= 0.99:
        warns.append(f"{tag}: marked sure but text_read={text!r} does not look like the target; unsure?")
    return errs


def normalise(res: dict[str, Any], manifest: dict[str, Any]) -> tuple[list[Instance], list[Rejected]]:
    """Flatten a validated result into instances (confirmed / adjusted candidates + extras) and rejections."""
    cand_by = {(fo["frame"], c["id"]): c for fo in manifest["frames"] for c in fo["candidates"]}
    insts: list[Instance] = []
    rej: list[Rejected] = []
    for f in res["frames"]:
        fn = f["frame"]
        for ce in f.get("candidates", []):
            if ce["verdict"] == "reject":
                rej.append(Rejected(fn, ce["id"], ce.get("note", "")))
                continue
            box = tuple(float(v) for v in ce["box"]) if ce.get("box") else tuple(cand_by[(fn, ce["id"])]["box"])
            insts.append(_mk(fn, box, ce, ce["id"]))
        for ex in f.get("extra", []):
            insts.append(_mk(fn, tuple(float(v) for v in ex["box"]), ex, None))
    return insts, rej


def _mk(fn: int, box: Any, e: dict[str, Any], cand: int | None) -> Instance:
    return Instance(
        frame=fn,
        box=box,
        kind=e["kind"],
        certainty=e["certainty"],
        text_read=e.get("text_read", ""),
        note=e.get("note", ""),
        cand=cand,
        wrapped=bool(e.get("wrapped", False)),
        coverage=float(e.get("coverage", 1.0)),
        track=str(e.get("track", "")),
        nosnap=e.get("snap") is False,
    )


# --------------------------------------------------------------------------------------------- snapping


def snap_box(rgb: np.ndarray, box: Box, grow: int = 8, kind: str = "") -> tuple[Box, dict[str, Any]]:
    """Snap a rough box to the ink of a single text line.

    Ink = pixels far (CIE-Lab) from the local background colour (median of the search window, Otsu-thresholded).
    Vertical extent: longest ink-row run through the box centre.  Horizontal extent: columns with ink inside that
    run, words bridged over gaps up to ~0.8 line heights inside the reviewer's box; outside the box the box only
    grows through ink that continues without a gap (<= ``grow`` px per side) so neighbouring names / icons /
    the vehicle in brackets are not swallowed (growth <= 8 px per side, gaps <= 2 px).  For ``kind == "nameplate"`` a leading filled blob (the red marker dot in
    front of the name) is dropped.
    """
    x, y, w, h = box
    mx, my = 14, 4
    x0, y0 = int(max(0, np.floor(x - mx))), int(max(0, np.floor(y - my)))
    x1, y1 = int(min(FRAME_W, np.ceil(x + w + mx))), int(min(FRAME_H, np.ceil(y + h + my)))
    win = rgb[y0:y1, x0:x1]
    info: dict[str, Any] = {"ok": False}
    if win.shape[0] < 5 or win.shape[1] < 6:
        return box, info
    lab = cv2.cvtColor(win, cv2.COLOR_RGB2LAB).astype(np.float32)
    bg = np.median(lab.reshape(-1, 3), axis=0)
    dist = np.sqrt(((lab - bg) ** 2).sum(-1))
    dist8 = np.clip(dist * (255.0 / max(dist.max(), 1.0)), 0, 255).astype(np.uint8)
    thr, _ = cv2.threshold(dist8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr_abs = max(float(thr) * dist.max() / 255.0, 14.0)
    ink = dist > thr_abs
    if ink.sum() < 6:
        return box, info
    bx0, by0, bx1, by1 = x - x0, y - y0, x + w - x0, y + h - y0  # reviewer's box in window coordinates
    # vertical extent
    rows = ink[:, max(0, int(bx0)) : max(1, int(bx1))].sum(1)
    row_on = rows >= max(1, int(0.06 * (bx1 - bx0)))
    ry0, ry1 = _best_row_run(row_on, rows, gap=1)
    if ry0 is None:
        return box, info
    band = ink[ry0 : ry1 + 1]
    cols = band.sum(0) >= 1
    gap_in = max(3, int(0.8 * (ry1 - ry0 + 1)))
    # horizontal extent: inside the reviewer's box bridge word gaps; outside only grow through contiguous ink
    ci = np.flatnonzero(cols[max(0, int(bx0)) : int(np.ceil(bx1))]) + max(0, int(bx0))
    if ci.size == 0:
        return box, info
    runs = _bridge(ci, gap_in)
    # keep the runs that overlap the reviewer's box the most (all of them when they are one line of words)
    cx0, cx1 = runs[0][0], runs[-1][1]
    cx0, cx1 = _grow(cols, cx0, cx1, grow)
    if kind == "nameplate":
        cx0 = _drop_leading_marker(band, cols, cx0, cx1)  # after growing, or the growth would take the dot back
    sx0, sx1 = x0 + cx0 - 1, x0 + cx1 + 2
    sy0, sy1 = y0 + ry0 - 1, y0 + ry1 + 2
    snapped = clip_box((float(sx0), float(sy0), float(sx1 - sx0), float(sy1 - sy0)))
    area_ratio = snapped[2] * snapped[3] / max(1.0, w * h)
    shift = max(abs(snapped[0] - x), abs(snapped[1] - y), abs(snapped[0] + snapped[2] - x - w), abs(snapped[1] + snapped[3] - y - h))
    info = {
        "ok": 0.35 <= area_ratio <= 1.6,
        "area_ratio": round(float(area_ratio), 2),
        "max_edge_shift": round(float(shift), 1),
        "ink_thr": round(float(thr_abs), 1),
    }
    return snapped, info


def _grow(cols: np.ndarray, cx0: int, cx1: int, grow: int, tol: int = 2) -> tuple[int, int]:
    """Extend [cx0, cx1] outwards through ink that continues with gaps <= ``tol`` px, at most ``grow`` px per side."""
    lo, hi = max(0, cx0 - grow), min(len(cols) - 1, cx1 + grow)
    x = cx0
    while x > lo:
        nxt = [i for i in range(max(lo, x - tol - 1), x) if cols[i]]
        if not nxt:
            break
        x = min(nxt)
    cx0 = x
    x = cx1
    while x < hi:
        nxt = [i for i in range(x + 1, min(hi, x + tol + 1) + 1) if cols[i]]
        if not nxt:
            break
        x = max(nxt)
    return cx0, x


def _drop_leading_marker(band: np.ndarray, cols: np.ndarray, cx0: int, cx1: int) -> int:
    """First column of the name once a leading filled dot (plate marker, <= 11 px wide, dense ink, followed by a
    gap of 1-6 px and then more ink) is skipped; ``cx0`` unchanged when there is no such marker."""
    x = cx0
    while x <= cx1 and cols[x]:
        x += 1
    w = x - cx0
    if w == 0 or w > 11 or x > cx1:
        return cx0
    fill = band[:, cx0:x].sum() / max(1, band.shape[0] * w)
    nxt = x
    while nxt <= cx1 and not cols[nxt]:
        nxt += 1
    if fill >= 0.5 and 1 <= nxt - x <= 6 and nxt <= cx1:
        return nxt
    return cx0


def _best_row_run(mask: np.ndarray, weight: np.ndarray, gap: int) -> tuple[int | None, int | None]:
    """The run of ink rows (gaps up to ``gap`` bridged) with the most ink inside the reviewer's box: the name line,
    not the shorter vehicle line under a plate."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None, None
    runs = _bridge(idx, gap)
    return max(runs, key=lambda r: float(weight[r[0] : r[1] + 1].sum()))


def _bridge(idx: np.ndarray, gap: int) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    s = p = int(idx[0])
    for i in idx[1:]:
        if i - p - 1 > gap:
            runs.append((s, p))
            s = int(i)
        p = int(i)
    runs.append((s, p))
    return runs


def refine_result(res: dict[str, Any], manifest: dict[str, Any]) -> tuple[list[Instance], list[Rejected]]:
    insts, rej = normalise(res, manifest)
    cache: dict[int, np.ndarray] = {}
    for it in insts:
        if it.nosnap:
            it.box_snapped, it.snap = clip_box(it.box), {"ok": True, "skipped": "reviewer set snap=false"}
            continue
        rgb = cache.setdefault(it.frame, load_png_rgb(frame_png(it.frame)))
        it.box_snapped, it.snap = snap_box(rgb, it.box, kind=it.kind)
        if not it.snap.get("ok"):
            it.box_snapped = clip_box(it.box)
            it.snap["fallback"] = "reviewer box kept (snap not trusted)"
    return insts, rej


def write_echo(insts: list[Instance], out_dir: Path) -> list[Path]:
    """Echo sheets: raw box yellow, snapped box green; instances whose snap moved an edge a lot come first."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("echo_*.png"):
        old.unlink()
    order = sorted(range(len(insts)), key=lambda i: (not _check(insts[i]), insts[i].frame, insts[i].box[0]))
    flagged = [i for i in order if _check(insts[i])]
    rest = [i for i in order if not _check(insts[i])]
    room = max(0, ECHO_MAX_TILES - len(flagged))
    if len(rest) > room:  # deterministic sample of the unflagged instances (every k-th, in time order)
        step = int(np.ceil(len(rest) / max(room, 1)))
        rest = rest[::step][:room] if room else []
    order = flagged + rest
    tiles = []
    for rank, i in enumerate(order, 1):
        it = insts[i]
        rgb = load_png_rgb(frame_png(it.frame))
        sb = it.box_snapped or it.box
        u = (min(it.box[0], sb[0]), min(it.box[1], sb[1]), max(it.box[0] + it.box[2], sb[0] + sb[2]) - min(it.box[0], sb[0]), max(it.box[1] + it.box[3], sb[1] + sb[3]) - min(it.box[1], sb[1]))
        roi = clip_box((u[0] - 10, u[1] - 6, u[2] + 20, u[3] + 12))
        flag = "CHECK " if _check(it) else ""
        lab = f"{flag}f{it.frame} #{'x' if it.cand is None else it.cand} {it.kind}/{it.certainty}  raw(yellow) {_fmt(it.box)}  snapped(green) {_fmt(sb)}"
        tiles.append(make_tile(rgb, roi, lab, [(it.box, 2), (sb, 3)], max_scale=3.5, stretch=True))
    paths = []
    for k, sheet in enumerate(pack_sheets(tiles, gap=4), 1):
        p = out_dir / f"echo_{k:02d}.png"
        save_png_rgb(p, sheet)
        paths.append(p)
    return paths


def _check(it: Instance) -> bool:
    return bool(it.snap.get("fallback")) or float(it.snap.get("max_edge_shift", 0)) > 4.0


def _fmt(b: Box) -> str:
    return f"[{b[0]:.0f},{b[1]:.0f},{b[2]:.0f},{b[3]:.0f}]"


# -------------------------------------------------------------------------------------------------- cli


def cmd_validate(path: Path) -> int:
    res = json.loads(path.read_text(encoding="utf-8"))
    errs, warns = validate_result(res, chunk_manifest(res.get("chunk", path.stem)))
    for w in warns:
        print("WARN ", w)
    for e in errs:
        print("ERROR", e)
    n_frames = len(res.get("frames", []))
    print(f"{path.name}: {n_frames} frames, {len(errs)} errors, {len(warns)} warnings")
    return 1 if errs else 0


def cmd_refine(path: Path) -> int:
    res = json.loads(path.read_text(encoding="utf-8"))
    manifest = chunk_manifest(res["chunk"])
    errs, _ = validate_result(res, manifest)
    if errs:
        print(f"{len(errs)} validation errors; run `validate` first")
        return 1
    insts, rej = refine_result(res, manifest)
    out = path.with_suffix(".refined.json")
    out.write_text(
        json.dumps(
            {
                "chunk": res["chunk"],
                "reviewer": res["reviewer"],
                "instances": [{**{k: v for k, v in asdict(i).items() if k not in ("box", "box_snapped")}, "box_raw": round_box(i.box), "box": round_box(i.box_snapped or i.box)} for i in insts],
                "rejected": [asdict(r) for r in rej],
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    echo = write_echo(insts, path.parent / f"{path.stem}.echo")
    n_check = sum(_check(i) for i in insts)
    print(f"{len(insts)} instances, {len(rej)} rejected candidates; {n_check} flagged CHECK")
    print(f"refined boxes: {out}")
    print("echo sheets (view them, CHECK tiles first): " + " ".join(str(p) for p in echo))
    for i in insts:
        if _check(i):
            print(f"  CHECK f{i.frame} cand={i.cand} {i.kind}: raw {_fmt(i.box)} -> snapped {_fmt(i.box_snapped or i.box)}  {i.snap}")
    return 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["validate", "refine"])
    ap.add_argument("result", type=Path)
    a = ap.parse_args()
    setup_logging("review")
    sys.exit(cmd_validate(a.result) if a.cmd == "validate" else cmd_refine(a.result))


if __name__ == "__main__":
    main()
