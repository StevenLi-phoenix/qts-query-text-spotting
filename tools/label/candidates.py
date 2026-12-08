"""Build the per-frame candidate boxes (the pre-annotation shown to the reviewers).

Sources of a candidate (``src`` tags, a candidate usually has several):
    legacy_box            loose rectangle that the old pipeline mosaicked (boxes_v3.json) - large padding
    legacy_ocr            Apple-Vision line whose text resembles the target (dets_a/b.jsonl), x-range narrowed
    legacy_tpl:<s>        template-matching hit (dets_tpl.jsonl) with score s
    ocr:<sim>             RapidOCR line resembling the target (independent of the legacy detector)
    red[:<sim>]           wide run of reddish ink (colour/morphology cue) [+ recogniser similarity]
    prop:<frame>          template-tracked from a confident hit in another frame (hard windows)

Stage 1 (``cues``)  : per frame OCR lines + red lines (+ recogniser text), cached in review/cues/f<frame>.json.
Stage 2 (``merge``) : cluster the proposals, propagate through the hard windows, write review/candidates.jsonl.

    python -m tools.label.candidates cues  [--workers 8]
    python -m tools.label.candidates merge
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from tools.label.common import (
    CASE_ROOT,
    FRAME_H,
    FRAME_W,
    Box,
    box_cover,
    box_iou,
    clip_box,
    iter_frames,
    load_frame_table,
    load_png_rgb,
    frame_png,
    round_box,
    setup_logging,
)
from tools.label.cues import (
    KILLFEED_ROI,
    ocr_lines,
    red_channel,
    red_lines,
    rec_text,
    subspan_box,
    track_step,
)
from tools.label.legacy import SIM_MIN, legacy_near, target_sim

log = logging.getLogger("label.cand")

CUES_DIR = CASE_ROOT / "review" / "cues"
CANDIDATES = CASE_ROOT / "review" / "candidates.jsonl"
MAX_PER_FRAME = 10
PROP_RADIUS = 18  # frames


# --------------------------------------------------------------------------------------------- stage 1


def _frame_cues(frame: int) -> dict[str, Any]:
    rgb = load_png_rgb(frame_png(frame))
    lines = ocr_lines(rgb)
    reds = []
    for box, fill in red_lines(rgb):
        txt, sc = rec_text(rgb, box) if box[2] >= 90 else ("", 0.0)
        reds.append({"box": round_box(box), "fill": round(fill, 2), "text": txt, "rec_conf": round(sc, 2)})
    return {
        "frame": frame,
        "ocr": [{"box": round_box(o.box), "text": o.text, "conf": round(o.conf, 3), "region": o.region} for o in lines],
        "red": reds,
    }


def _cue_worker(frame: int) -> int:
    out = CUES_DIR / f"f{frame:06d}.json"
    if not out.exists():
        tmp = out.with_suffix(".tmp")
        tmp.write_text(json.dumps(_frame_cues(frame), ensure_ascii=False), encoding="utf-8")
        tmp.replace(out)  # atomic: an interrupted run never leaves a half-written cue file
    return frame


def run_cues(workers: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    CUES_DIR.mkdir(parents=True, exist_ok=True)
    frames = [r["frame"] for r in load_frame_table()]
    log.info("cues for %d frames with %d workers", len(frames), workers)
    with Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(_cue_worker, frames), 1):
            if i % 50 == 0:
                log.info("cues %d/%d", i, len(frames))


def load_cues(frame: int) -> dict[str, Any]:
    return json.loads((CUES_DIR / f"f{frame:06d}.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- stage 2


def compress_src(srcs: list[str]) -> list[str]:
    """Collapse the per-anchor ``prop:<frame>`` tags into one ``prop(n)`` and keep the best score per source."""
    props = [x for x in srcs if x.startswith("prop:")]
    best: dict[str, tuple[float, str]] = {}
    out: list[str] = []
    for x in srcs:
        if x.startswith("prop:"):
            continue
        name, _, val = x.partition(":")
        sc = float(val) if val.replace(".", "", 1).isdigit() else -1.0
        if name not in best or sc > best[name][0]:
            best[name] = (sc, x)
    out += [v[1] for v in best.values()]
    if props:
        out.append(f"prop({len(props)})")
    return out


HUD_TOPLEFT = (0, 0, 340, 130)
SCORE_BAR = (430, 40, 850, 72)


def _in_box(pt: tuple[float, float], b: tuple[int, int, int, int]) -> bool:
    return b[0] <= pt[0] <= b[2] and b[1] <= pt[1] <= b[3]


def _kind_guess(box: Box, card_visible: bool, window: str, srcs: list[str]) -> str:
    cx, cy = box[0] + box[2] / 2, box[1] + box[3] / 2
    if card_visible and 480 <= cx <= 800 and 28 <= cy <= 210:
        return "card"
    if cx >= KILLFEED_ROI[0] and cy >= KILLFEED_ROI[1]:
        return "killfeed"
    if cx < 480 and cy >= 400:
        return "chat"
    if window == "scoreboard" and not any(s.startswith(("red", "prop", "legacy_tpl")) for s in srcs):
        return "scoreboard"
    if any(s.startswith(("red", "prop", "legacy_tpl")) and 60 <= cy <= 560 for s in srcs):
        return "nameplate"
    return "other"


def _proposals(frame: int, cues: dict[str, Any], card_visible: bool) -> list[dict[str, Any]]:
    """Tight proposals (box, src tag, text, strength) for one frame, plus the loose legacy rectangles."""
    props: list[dict[str, Any]] = []
    for o in cues["ocr"]:
        sim = target_sim(o["text"])
        if sim >= SIM_MIN:
            props.append({"box": subspan_box(o["text"], tuple(o["box"])), "src": f"ocr:{sim:.2f}", "text": o["text"], "w": 3.0 + sim})
    for r in cues["red"]:
        w = r["box"][2]
        if card_visible and 480 <= r["box"][0] + w / 2 <= 800 and 28 <= r["box"][1] + r["box"][3] / 2 <= 210:
            continue  # reddish card artwork / header: the card name row is found by OCR
        sim = target_sim(r["text"]) if r["text"] else 0.0
        if r["text"] and r["rec_conf"] >= 0.8 and sim < 0.15:
            continue  # the recogniser confidently reads some other string (another player's name ...)
        rc = (r["box"][0] + w / 2, r["box"][1] + r["box"][3] / 2)
        if sim < 0.2 and (_in_box(rc, HUD_TOPLEFT) or _in_box(rc, SCORE_BAR)):
            continue  # static flight HUD / team score bar are red too
        if w >= 100 or sim >= 0.2:
            props.append(
                {"box": tuple(r["box"]), "src": "red" + (f":{sim:.2f}" if r["text"] else ""), "text": r["text"], "w": 1.0 + sim + min(w, 220) / 400}
            )
    boxes, hits = legacy_near(frame)
    for h in hits:
        if h.src == "legacy_tpl":
            props.append({"box": h.box, "src": f"legacy_tpl:{h.score:.2f}", "text": "", "w": 1.5 + h.score})
        else:
            sim = target_sim(h.text)
            if sim >= SIM_MIN:
                props.append({"box": subspan_box(h.text, h.box), "src": "legacy_ocr", "text": h.text, "w": 2.0 + sim})
    return props


def _cluster(props: list[dict[str, Any]], loose: list[Box]) -> list[dict[str, Any]]:
    """Greedy clustering of tight proposals, then attach / create the loose legacy rectangles."""
    order = sorted(props, key=lambda p: -p["w"])
    clusters: list[dict[str, Any]] = []
    for p in order:
        for c in clusters:
            b = c["box"]
            if box_iou(p["box"], b) >= 0.25 or max(box_cover(p["box"], b), box_cover(b, p["box"])) >= 0.6:
                if p["src"] not in c["src"]:
                    c["src"].append(p["src"])
                if p["text"] and not c["text"]:
                    c["text"] = p["text"]
                c["w"] += 0.3
                break
        else:
            clusters.append({"box": p["box"], "src": [p["src"]], "text": p["text"], "w": p["w"]})
    for lb in loose:
        inside = [c for c in clusters if box_cover(c["box"], lb) >= 0.5]
        for c in inside:
            c["src"].append("legacy_box")
            c["w"] += 0.5
        if not inside:
            clusters.append({"box": lb, "src": ["legacy_box"], "text": "", "w": 0.6, "loose": True})
    return clusters


def _prop_hits(
    frames_needed: set[int],
    anchors: list[tuple[int, Box, str]],
    planes: dict[int, np.ndarray],
) -> dict[int, list[dict[str, Any]]]:
    """Track every anchor (frame, box, tag) to the frames in ``frames_needed`` within PROP_RADIUS."""
    out: dict[int, list[dict[str, Any]]] = {}
    for fa, box, tag in anchors:
        for sgn in (1, -1):
            cur_box, prev_f, corr_min = box, fa, 1.0
            for step in range(1, PROP_RADIUS + 1):
                f = fa + sgn * step
                if f not in planes or prev_f not in planes:
                    break
                cur_box, corr = track_step(planes[prev_f], planes[f], cur_box, search=5)
                corr_min = min(corr_min, corr)
                prev_f = f
                if corr < 0.45:
                    break
                if f in frames_needed:
                    out.setdefault(f, []).append({"box": cur_box, "src": f"prop:{fa}", "text": "", "w": 1.0 + corr_min, "corr": round(corr_min, 2)})
    return out


def run_merge() -> None:
    from tools.label.sample_frames import scene_signals

    rows = load_frame_table()
    sig = scene_signals()
    by_frame = {r["frame"]: r for r in rows}
    per_frame: dict[int, list[dict[str, Any]]] = {}
    loose_by_frame: dict[int, list[Box]] = {}
    for r in rows:
        f = r["frame"]
        cues = load_cues(f)
        per_frame[f] = _proposals(f, cues, bool(sig["card"][f] > 0.55))
        loose_by_frame[f] = list(legacy_near(f, 0)[0])

    # propagation inside the hard windows: anchors = confident nameplate-like proposals of any sampled frame
    # plus template hits of every frame of the window (the legacy tpl rows exist for ~every 2nd frame)
    hard = [r["frame"] for r in rows if r["window"].startswith("hard")]
    if hard:
        lo, hi = min(hard) - PROP_RADIUS, max(hard) + PROP_RADIUS
        spans = _window_spans(hard)
        for lo, hi in spans:
            lo, hi = lo - PROP_RADIUS, hi + PROP_RADIUS
            planes = {f: red_channel(img) for f, _, img in iter_frames(range(lo, hi + 1))}
            anchors: list[tuple[int, Box, str]] = []
            for f in range(lo, hi + 1):
                if f in per_frame:
                    for p in per_frame[f]:
                        if _is_anchor(p):
                            anchors.append((f, p["box"], p["src"]))
                else:
                    for h in legacy_near(f, 0)[1]:
                        if h.src == "legacy_tpl" and h.score >= 0.85 and 60 <= h.box[1] <= 560 and h.box[0] < 1000:
                            anchors.append((f, h.box, "tpl"))
            log.info("window %d-%d: %d anchors", lo, hi, len(anchors))
            need = {f for f in per_frame if lo <= f <= hi}
            for f, lst in _prop_hits(need, anchors, planes).items():
                per_frame[f].extend(lst)

    with CANDIDATES.open("w", encoding="utf-8") as fh:
        n_total = 0
        for r in rows:
            f = r["frame"]
            card_visible = bool(sig["card"][f] > 0.55)
            cl = _cluster(per_frame[f], loose_by_frame[f])
            cl.sort(key=lambda c: -c["w"])
            cl = cl[:MAX_PER_FRAME]
            cl.sort(key=lambda c: (round(c["box"][1] / 20), c["box"][0]))
            cands = []
            for i, c in enumerate(cl, 1):
                box = clip_box(tuple(c["box"]))  # type: ignore[arg-type]
                cands.append(
                    {
                        "id": i,
                        "box": round_box(box),
                        "src": compress_src(c["src"]),
                        "text": c["text"],
                        "kind_guess": _kind_guess(box, card_visible, by_frame[f]["window"], c["src"]),
                        "loose": bool(c.get("loose", False)),
                    }
                )
            n_total += len(cands)
            fh.write(json.dumps({"frame": f, "card_visible": card_visible, "candidates": cands}, ensure_ascii=False) + "\n")
    log.info("wrote %d candidates for %d frames -> %s", n_total, len(rows), CANDIDATES)


def _is_anchor(p: dict[str, Any]) -> bool:
    src = p["src"]
    cx = p["box"][0] + p["box"][2] / 2
    cy = p["box"][1] + p["box"][3] / 2
    if cx >= 880 and cy >= 575 or (cx < 480 and cy >= 400):
        return False  # killfeed / chat rows do not move with the plane
    if src.startswith("legacy_tpl"):
        return float(src.split(":")[1]) >= 0.85
    if src.startswith("red:"):
        return float(src.split(":")[1]) >= 0.2 and p["box"][2] >= 100
    return src.startswith("ocr:")


def _window_spans(frames: list[int], gap: int = 120) -> list[tuple[int, int]]:
    fs = sorted(frames)
    out, s, p = [], fs[0], fs[0]
    for f in fs[1:]:
        if f - p > gap:
            out.append((s, p))
            s = f
        p = f
    out.append((s, p))
    return out


def load_candidates(root: Path = CASE_ROOT) -> dict[int, dict[str, Any]]:
    out: dict[int, dict[str, Any]] = {}
    for line in (root / "review" / "candidates.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out[int(d["frame"])] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cues")
    c.add_argument("--workers", type=int, default=8)
    sub.add_parser("merge")
    a = ap.parse_args()
    setup_logging("candidates")
    if a.cmd == "cues":
        run_cues(a.workers)
    else:
        run_merge()


if __name__ == "__main__":
    main()
