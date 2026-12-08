"""Merge the reviewers' chunk results into ``data/eval/case_p2/index.jsonl`` (+ statistics).

    python -m tools.label.merge_results                       # all review/results/chunk_*.json
    python -m tools.label.merge_results --results review/results/chunk_03.json
    python -m tools.label.merge_results --require-all         # fail when a chunk of the pack has no result

Mapping (query = the target string):
    certainty sure, coverage >= 0.6, not wrapped  -> QueryTarget.spans
    certainty unsure, or coverage in [0.3, 0.6), or wrapped (target split over two visual lines)
                                                  -> QueryTarget.ignore_spans
    coverage < 0.3                                -> dropped (reported)
Boxes are the snapped boxes (``review.snap_box``).  ``Span.char_quads`` are *approximate* (the box split by
character width, flagged in ``meta["char_quads"]``); ``track_id`` is assigned inside the hard windows only (reviewer ``track`` labels, scoped to the chunk, else greedy linking).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from qts.io import EvalItem, read_index, write_index
from qts.types import QueryTarget, Span
from tools.label.common import (
    CASE_ROOT,
    CHUNKS_DIR,
    CLIP_ID,
    RESULTS_DIR,
    TARGET,
    Box,
    box_cover,
    box_iou,
    box_to_quad,
    load_frame_table,
    round_box,
    setup_logging,
)
from tools.label.sample_frames import HARD_WINDOWS
from tools.label.common import video_index
from tools.label.legacy import SIM_MIN, legacy_near, target_range, target_sim
from tools.label.review import Instance, Rejected, chunk_manifest, refine_result, validate_result

log = logging.getLogger("label.merge")

SURE_MIN_COVERAGE = 0.6
IGNORE_MIN_COVERAGE = 0.3


# ------------------------------------------------------------------------------------------ geometry


def char_quads(box: Box, coverage: float, text_read: str) -> list[np.ndarray | None]:
    """Approximate per-character quads of the *query* inside ``box`` (even split by character width)."""
    chars = TARGET
    inked = [i for i, c in enumerate(chars) if not c.isspace()]
    if coverage >= 0.99:
        vis = inked
    else:
        rng = target_range(text_read)
        vis = inked[rng[0] : rng[1]] if rng else []
    out: list[np.ndarray | None] = [None] * len(chars)
    if not vis:
        return out
    lo, hi = vis[0], vis[-1]
    wts = np.array([0.3 if chars[i].isspace() else 1.0 for i in range(lo, hi + 1)])
    cum = np.concatenate([[0.0], np.cumsum(wts)])
    x, y, w, h = box
    for i in vis:
        a = x + w * cum[i - lo] / cum[-1]
        b = x + w * cum[i - lo + 1] / cum[-1]
        out[i] = box_to_quad((a, y, b - a, h))
    return out


def even_char_quads(text: str, box: Box) -> list[np.ndarray | None]:
    """Approximate per-character quads of ``text`` inside ``box`` (split by character width, spaces get none)."""
    wts = np.array([0.3 if c.isspace() else 1.0 if ord(c) > 0x2E80 else 0.56 for c in text])
    cum = np.concatenate([[0.0], np.cumsum(wts)])
    x, y, w, h = box
    return [None if c.isspace() else box_to_quad((x + w * cum[i] / cum[-1], y, w * wts[i] / cum[-1], h)) for i, c in enumerate(text)]


def to_span(it: Instance, track_id: int) -> Span:
    box = it.box_snapped or it.box
    return Span(quad=box_to_quad(box), char_quads=char_quads(box, it.coverage, it.text_read), track_id=track_id, instance_index=-1, coverage=it.coverage)


def classify(it: Instance) -> str:
    """sure | ignore | drop"""
    if it.wrapped:
        # A wrapped piece is one line of a cross-line match (docs/DESIGN.md section 1): each line's
        # piece is a positive Span of its own; its coverage (~0.5) is the share of the query on that
        # line, not an occlusion.
        return "ignore" if it.certainty == "unsure" else "sure"
    if it.coverage < IGNORE_MIN_COVERAGE:
        return "drop"
    if it.certainty == "unsure" or it.coverage < SURE_MIN_COVERAGE:
        return "ignore"
    return "sure"


# ---------------------------------------------------------------------------------------------- tracks


def assign_tracks(per_frame: dict[int, list[Instance]], dense: set[int]) -> dict[int, dict[int, int]]:
    """track ids for instances of the dense (hard-window) frames: {frame: {id(instance): track_id}}.

    Reviewer ``track`` labels win (scoped to their chunk: an object that crosses a chunk boundary gets a new id); the rest is linked greedily frame to frame: same kind, centre distance <= 10 + 3.5 px per frame
    of gap, at most 8 frames apart, similar width."""
    ids: dict[int, dict[int, int]] = defaultdict(dict)
    next_id = 0
    labelled: dict[str, int] = {}
    active: list[dict[str, Any]] = []  # {id, frame, cx, cy, w, kind}
    for f in sorted(per_frame):
        if f not in dense:
            continue
        taken: set[int] = set()
        for it in sorted(per_frame[f], key=lambda i: i.box_snapped[0] if i.box_snapped else i.box[0]):
            b = it.box_snapped or it.box
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            tid = None
            if it.track:
                if it.track not in labelled:
                    next_id += 1
                    labelled[it.track] = next_id
                tid = labelled[it.track]
            else:
                best, best_d = None, 1e9
                for a in active:
                    gap = f - a["frame"]
                    if a["id"] in taken or a["kind"] != it.kind or gap > 8 or gap <= 0:
                        continue
                    d = float(np.hypot(cx - a["cx"], cy - a["cy"]))
                    if d <= 10 + 3.5 * gap and 0.6 <= b[2] / max(a["w"], 1) <= 1.6 and d < best_d:
                        best, best_d = a, d
                if best is not None:
                    tid = best["id"]
            if tid is None:
                next_id += 1
                tid = next_id
            taken.add(tid)
            ids[f][id(it)] = tid
            active = [a for a in active if a["id"] != tid]
            active.append({"id": tid, "frame": f, "cx": cx, "cy": cy, "w": b[2], "kind": it.kind})
        active = [a for a in active if f - a["frame"] <= 8]
    return ids


# ----------------------------------------------------------------------------------------- legacy check


def legacy_status(it: Instance) -> tuple[bool, bool, bool]:
    """(covered by a mosaicked legacy rectangle, found by a legacy OCR row, found by a legacy template row)."""
    b = it.box_snapped or it.box
    boxes, hits = legacy_near(it.frame, 2)
    boxes0 = legacy_near(it.frame, 0)[0]
    v3 = any(box_cover(b, lb) >= 0.5 for lb in boxes0)
    ocr = tpl = False
    for h in hits:
        if h.src == "legacy_ocr" and target_sim(h.text) < SIM_MIN:
            continue
        if box_cover(b, h.box) >= 0.5 or box_cover(h.box, b) >= 0.5 or box_iou(b, h.box) >= 0.3:
            ocr |= h.src == "legacy_ocr"
            tpl |= h.src == "legacy_tpl"
    return v3, ocr, tpl


# ------------------------------------------------------------------------------------------------ merge


def load_extra_queries(root: Path, frames: set[int]) -> dict[int, dict[str, list[Box]]]:
    """{frame: {query: [box, ...]}} from extra_queries.json (OCR harvested bonus strings), reviewed frames only."""
    p = root / "extra_queries.json"
    out: dict[int, dict[str, list[Box]]] = {}
    if not p.exists():
        return out
    for q, d in json.loads(p.read_text(encoding="utf-8"))["queries"].items():
        for sp in d["spans"]:
            if sp["frame"] in frames:
                out.setdefault(sp["frame"], {}).setdefault(q, []).append(tuple(sp["box"]))  # type: ignore[arg-type]
    return out


def merge(results: list[Path], root: Path, require_all: bool, chunks_dir: Path) -> dict[str, Any]:
    frame_rows = {r["frame"]: r for r in load_frame_table(root)}
    all_inst: list[tuple[str, Instance, dict[str, Any]]] = []  # (chunk, instance, candidate info or {})
    rejected: list[tuple[str, Rejected, dict[str, Any]]] = []
    frames_done: dict[int, tuple[str, str]] = {}
    cand_info: dict[tuple[int, int], dict[str, Any]] = {}
    chunk_ids: list[str] = []
    for p in results:
        res = json.loads(p.read_text(encoding="utf-8"))
        man = chunk_manifest(res["chunk"], chunks_dir)
        errs, _ = validate_result(res, man)
        if errs:
            raise SystemExit(f"{p}: {len(errs)} validation errors, first: {errs[0]}")
        insts, rej = refine_result(res, man)
        chunk_ids.append(res["chunk"])
        for fo in man["frames"]:
            frames_done[fo["frame"]] = (res["chunk"], res["reviewer"])
            for c in fo["candidates"]:
                cand_info[(fo["frame"], c["id"])] = c
        for it in insts:
            if it.track:
                it.track = f"{res['chunk']}:{it.track}"  # reviewer track labels are scoped to their chunk
            all_inst.append((res["chunk"], it, cand_info.get((it.frame, it.cand), {}) if it.cand else {}))
        for r in rej:
            rejected.append((res["chunk"], r, cand_info.get((r.frame, r.cand), {})))
    if require_all:
        packs = sorted(p.name for p in chunks_dir.glob("chunk_*") if p.is_dir())
        missing = sorted(set(packs) - set(chunk_ids))
        if missing:
            raise SystemExit(f"missing results for {missing}")

    per_frame: dict[int, list[Instance]] = defaultdict(list)
    for _, it, _ in all_inst:
        per_frame[it.frame].append(it)
    vi = video_index()
    hard_ranges = [(vi.frame_at(t0), vi.frame_at(t1)) for _, t0, t1, _, _ in HARD_WINDOWS]
    dense = {f for f in frames_done if any(a <= f <= b for a, b in hard_ranges)}  # frames inside a hard window (dense sampling)
    tracks = assign_tracks(per_frame, dense)

    extra = load_extra_queries(root, set(frames_done))
    items: list[EvalItem] = []
    dropped = 0
    for f in sorted(frames_done):
        row = frame_rows[f]
        chunk, reviewer = frames_done[f]
        spans: list[Span] = []
        ign: list[Span] = []
        kinds: Counter[str] = Counter()
        for it in per_frame.get(f, []):
            cls = classify(it)
            if cls == "drop":
                dropped += 1
                continue
            sp = to_span(it, tracks.get(f, {}).get(id(it), -1))
            (spans if cls == "sure" else ign).append(sp)
            kinds[f"{it.kind}_{'sure' if cls == 'sure' else 'unsure'}"] += 1
        queries = [QueryTarget(text=TARGET, spans=spans, ignore_spans=ign)]
        for q, spl in extra.get(f, {}).items():
            queries.append(QueryTarget(text=q, spans=[Span(quad=box_to_quad(b), char_quads=even_char_quads(q, b), coverage=1.0) for b in spl]))
        items.append(
            EvalItem(
                image=row["image"],
                queries=queries,
                clip=CLIP_ID,
                frame=f,
                t=float(row["t"]),
                meta={
                    "window": row["window"],
                    "tags": row["tags"],
                    "pts": row["pts"],
                    "chunk": chunk,
                    "reviewer": reviewer,
                    "n_sure": len(spans),
                    "n_unsure": len(ign),
                    "kinds": dict(kinds),
                    "char_quads": "approx_even_split",
                    **({"extra_queries": "ocr_auto (not human reviewed; absence on this frame unverified)"} if f in extra else {}),
                },
            )
        )
    write_index(root, items)
    stats = compute_stats(all_inst, rejected, frame_rows, frames_done, dropped, chunk_ids)
    (root / "review").mkdir(parents=True, exist_ok=True)
    (root / "review" / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    (root / "review" / "stats.md").write_text(render_stats(stats), encoding="utf-8")
    return stats


def compute_stats(
    all_inst: list[tuple[str, Instance, dict[str, Any]]],
    rejected: list[tuple[str, Rejected, dict[str, Any]]],
    frame_rows: dict[int, dict[str, Any]],
    frames_done: dict[int, tuple[str, str]],
    dropped: int,
    chunk_ids: list[str],
) -> dict[str, Any]:
    by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    by_window: dict[str, Counter[str]] = defaultdict(Counter)
    frames_per_window: Counter[str] = Counter(frame_rows[f]["window"] for f in frames_done)
    legacy: dict[str, Counter[str]] = defaultdict(Counter)
    legacy_by_kind: dict[str, Counter[str]] = defaultdict(Counter)
    missed: list[dict[str, Any]] = []
    source_hit: dict[str, Counter[str]] = defaultdict(Counter)
    frames_with_sure: set[int] = set()
    for chunk, it, cand in all_inst:
        cls = classify(it)
        if cls == "drop":
            continue
        cert = "sure" if cls == "sure" else "unsure"
        w = frame_rows[it.frame]["window"]
        by_kind[it.kind][cert] += 1
        by_window[w][cert] += 1
        if cls == "sure":
            frames_with_sure.add(it.frame)
        v3, ocr, tpl = legacy_status(it)
        det = ocr or tpl
        legacy[cert]["total"] += 1
        legacy[cert]["covered_by_v3_box"] += int(v3)
        legacy[cert]["found_by_legacy_ocr_rows"] += int(ocr)
        legacy[cert]["found_by_legacy_tpl_rows"] += int(tpl)
        legacy[cert]["found_by_any_legacy_row"] += int(det)
        legacy[cert]["missed_by_legacy_ocr_rows"] += int(not ocr)
        legacy[cert]["missed_by_v3_box"] += int(not v3)
        legacy[cert]["missed_by_everything"] += int(not v3 and not det)
        legacy_by_kind[it.kind]["total"] += 1
        legacy_by_kind[it.kind]["missed_by_legacy_ocr_rows"] += int(not ocr)
        legacy_by_kind[it.kind]["missed_by_v3_box"] += int(not v3)
        if not v3:
            missed.append(
                {"frame": it.frame, "t": frame_rows[it.frame]["t"], "window": w, "kind": it.kind, "certainty": cert, "box": round_box(it.box_snapped or it.box), "text_read": it.text_read, "found_by_legacy_row": det}
            )
        # which pre-annotation sources had proposed it (reviewer attached it to candidate id) vs. found by scan only
        srcs = {s.split(":")[0].split("(")[0] for s in cand.get("src", [])} if cand else set()
        if not cand:
            source_hit[cert]["reviewer_scan_only"] += 1
        for s in srcs:
            source_hit[cert][s] += 1
        source_hit[cert]["total"] += 1
    rej_by_src: Counter[str] = Counter()
    for _, r, cand in rejected:
        for s in {x.split(":")[0].split("(")[0] for x in cand.get("src", [])}:
            rej_by_src[s] += 1
    return {
        "chunks": sorted(chunk_ids),
        "frames_reviewed": len(frames_done),
        "frames_per_window": dict(frames_per_window),
        "frames_with_sure_instance": len(frames_with_sure),
        "instances_by_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "instances_by_window": {k: dict(v) for k, v in sorted(by_window.items())},
        "dropped_low_coverage": dropped,
        "legacy_vs_reviewed": {k: dict(v) for k, v in legacy.items()},
        "legacy_vs_reviewed_by_kind": {k: dict(v) for k, v in sorted(legacy_by_kind.items())},
        "legacy_missed_instances": missed,
        "candidate_source_of_reviewed_instances": {k: dict(v) for k, v in source_hit.items()},
        "rejected_candidates_by_source": dict(rej_by_src),
        "rejected_candidates_total": len(rejected),
    }


def render_stats(s: dict[str, Any]) -> str:
    L = [f"# case_p2 review statistics", "", f"chunks: {', '.join(s['chunks'])}", f"frames reviewed: {s['frames_reviewed']}  (with >=1 sure instance: {s['frames_with_sure_instance']})", ""]
    L += ["## instances by kind (sure / unsure)"]
    for k, v in s["instances_by_kind"].items():
        L.append(f"- {k}: {v.get('sure', 0)} / {v.get('unsure', 0)}")
    L += ["", "## instances by window (sure / unsure), frames"]
    for k, v in s["instances_by_window"].items():
        L.append(f"- {k}: {v.get('sure', 0)} / {v.get('unsure', 0)}  ({s['frames_per_window'].get(k, 0)} frames)")
    L += ["", "## legacy detector vs reviewed instances"]
    for cert, v in s["legacy_vs_reviewed"].items():
        L.append(f"- {cert}: total {v['total']}; covered by a mosaicked v3 box {v['covered_by_v3_box']} (missed {v['missed_by_v3_box']}); found by a legacy OCR row {v['found_by_legacy_ocr_rows']} (missed {v['missed_by_legacy_ocr_rows']}); by a template row {v['found_by_legacy_tpl_rows']}; missed by everything legacy {v['missed_by_everything']}")
    L += ["", "legacy OCR-row / v3-box misses by kind (all certainties): " + json.dumps(s["legacy_vs_reviewed_by_kind"], ensure_ascii=False)]
    L += ["", f"## v3-box misses ({len(s['legacy_missed_instances'])})"]
    for m in s["legacy_missed_instances"][:60]:
        L.append(f"- f{m['frame']} t={m['t']:.2f} {m['window']} {m['kind']}/{m['certainty']} box {m['box']} read '{m['text_read']}'" + ("  (a legacy row existed)" if m["found_by_legacy_row"] else ""))
    L += ["", "## where reviewed instances came from (pre-annotation source of the attached candidate)"]
    for cert, v in s["candidate_source_of_reviewed_instances"].items():
        L.append(f"- {cert}: {v}")
    L += ["", f"rejected candidates: {s['rejected_candidates_total']}  by source {s['rejected_candidates_by_source']}"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=CASE_ROOT)
    ap.add_argument("--results", type=Path, nargs="*", help="result files (default: review/results/chunk_*.json)")
    ap.add_argument("--require-all", action="store_true")
    ap.add_argument("--check", action="store_true", help="after writing, read the index back with qts.io.read_index")
    a = ap.parse_args()
    setup_logging("merge_results")
    results_dir = a.root / "review" / "results"
    chunks_dir = a.root / "review" / "chunks"
    files = a.results or sorted(p for p in results_dir.glob("chunk_*.json") if not p.name.endswith(".refined.json"))
    if not files:
        sys.exit("no result files")
    stats = merge(list(files), a.root, a.require_all, chunks_dir)
    print((a.root / "review" / "stats.md").read_text(encoding="utf-8"))
    if a.check:
        items = list(read_index(a.root))
        n_span = sum(len(q.spans) for it in items for q in it.queries)
        n_ign = sum(len(q.ignore_spans) for it in items for q in it.queries)
        print(f"read_index OK: {len(items)} items, {n_span} spans, {n_ign} ignore_spans")


if __name__ == "__main__":
    main()
