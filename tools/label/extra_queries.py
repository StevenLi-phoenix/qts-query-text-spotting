"""Bonus: extra query strings (other players' names, fixed UI texts) harvested from the OCR cue.

NOT human reviewed: the positives are RapidOCR lines (confidence >= 0.93, identical text in >= 6 frames, box snapped
to the ink).  They are only attached to the frames where the OCR found them, so absence on other frames is
unverified -- use them for recall / retrieval checks of the model's generality, not for false-positive rates.

    python -m tools.label.extra_queries [--top 10]     # writes data/eval/case_p2/extra_queries.json
    merge_results.py appends them as additional QueryTargets (meta["extra_queries"] = "ocr_auto") when the file exists.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from tools.label.candidates import CUES_DIR
from tools.label.common import CASE_ROOT, Box, frame_png, load_frame_table, load_png_rgb, round_box, setup_logging
from tools.label.cues import subspan_box
from tools.label.legacy import target_sim
from tools.label.review import snap_box

log = logging.getLogger("label.extra")

MIN_CONF = 0.93
TOKEN_CONF = 0.85  # lines that merely contain a player-name token
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_#\-]{7,}")
MIN_FRAMES = 6
STATIC_HUD = {"猫灯魔女岚栖"}  # the uploader watermark: constant, allowed once
# spelling fixes checked by eye on the zoom tiles (the OCR confuses l / I / 1 and drops spaces)
ALIASES = {"NuLLHarbor8657": "NullHarbor8657"}
# strings the OCR cannot spell reliably: digit next to CJK (the game prints a space there), trailing colon, hex build id
UNRELIABLE = re.compile(r"\d[\u4e00-\u9fff]|[\u4e00-\u9fff]\d|[：:]$|^[0-9][0-9a-z]{12,}$")


def _cjk(s: str) -> bool:
    return bool(re.search(r"[一-鿿]", s))


def harvest(root: Path = CASE_ROOT) -> dict[str, list[dict[str, Any]]]:
    """{string: [{frame, box, conf}]} for strings whose OCR line text matches exactly (or is followed by a bracket)."""
    seen: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in load_frame_table(root):
        cues = json.loads((CUES_DIR / f"f{r['frame']:06d}.json").read_text(encoding="utf-8"))
        for o in cues["ocr"]:
            if o["conf"] < MIN_CONF or o["box"][1] >= 705:
                continue
            txt = o["text"].strip()
            m = re.match(r"^(.*?)\s*[（(][^)）]*[)）]?\s*$", txt)  # "Name (F3F-2)" -> "Name"
            keys = {txt}
            if m and len(m.group(1)) >= 4:
                keys.add(m.group(1).strip())
            for k in keys:
                if len(k) < (6 if k.isascii() else 4) or target_sim(k) >= 0.3 or re.fullmatch(r"[\d\W_]+", k):
                    continue
                seen[k].append({"frame": r["frame"], "ocr_text": txt, "box": o["box"], "conf": o["conf"]})
    # player-name like tokens inside longer OCR lines (kill feed rows, chat lines): letters+digits, >= 8 chars
    for r in load_frame_table(root):
        cues = json.loads((CUES_DIR / f"f{r['frame']:06d}.json").read_text(encoding="utf-8"))
        for o in cues["ocr"]:
            if o["conf"] < TOKEN_CONF or o["box"][1] >= 705:
                continue
            for m in TOKEN_RE.finditer(o["text"]):
                tok = m.group(0)
                if not re.search(r"\d", tok) and "_" not in tok:
                    continue  # words / vehicle names; keep identifiers that look like account names
                seen[tok].append({"frame": r["frame"], "ocr_text": o["text"], "box": o["box"], "conf": o["conf"]})
    return {k: v for k, v in seen.items() if len({x["frame"] for x in v}) >= MIN_FRAMES}


def choose(cands: dict[str, list[dict[str, Any]]], top: int) -> list[str]:
    """Pick a diverse set: about half account-name tokens (ASCII with digits / underscores) and half Chinese or mixed UI
    strings, ranked by frame count; at most one uploader-watermark string; no string contained in another."""
    def n(k: str) -> int:
        return len({x["frame"] for x in cands[k]})

    ranked = sorted((k for k in cands if not UNRELIABLE.search(k)), key=lambda k: (-n(k), k))
    names = [k for k in ranked if k.isascii() and re.search(r"\d", k) and not re.fullmatch(r"[0-9a-f]{12,}", k)]
    ui = [k for k in ranked if k not in names]
    out: list[str] = []
    for pool, quota in ((names, top // 2), (ui, top - top // 2)):
        got = 0
        for k in pool:
            if got >= quota:
                break
            if k in STATIC_HUD and any(o in STATIC_HUD for o in out):
                continue
            if any(k.lower() in o.lower() or o.lower() in k.lower() for o in out):
                continue
            out.append(k)
            got += 1
    return out


def build(root: Path, top: int) -> dict[str, Any]:
    cands = harvest(root)
    chosen = choose(cands, top)
    result: dict[str, Any] = {"note": "auto (RapidOCR conf>=0.93, >=6 frames); not human reviewed; absence on other frames unverified", "queries": {}}
    cache: dict[int, np.ndarray] = {}
    for q0 in chosen:
        q = ALIASES.get(q0, q0)
        spans = []
        for x in cands[q0]:
            box: Box = tuple(x["box"])  # type: ignore[assignment]
            if x["ocr_text"] != q:  # line is "<q> (vehicle)": narrow by character widths
                full = x["ocr_text"]
                i = full.find(q0)
                if i < 0:
                    continue
                w = np.array([1.0 if ord(c) > 0x2E80 else 0.56 for c in full])
                cum = np.concatenate([[0.0], np.cumsum(w)])
                box = (box[0] + box[2] * cum[i] / cum[-1], box[1], box[2] * (cum[i + len(q0)] - cum[i]) / cum[-1], box[3])
            rgb = cache.setdefault(x["frame"], load_png_rgb(frame_png(x["frame"], root)))
            sb, info = snap_box(rgb, box)
            spans.append({"frame": x["frame"], "box": round_box(sb if info.get("ok") else box), "conf": x["conf"]})
        result["queries"][q] = {"n_frames": len({s["frame"] for s in spans}), "spans": spans}
        log.info("extra query %r: %d spans in %d frames", q, len(spans), result["queries"][q]["n_frames"])
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=CASE_ROOT)
    ap.add_argument("--top", type=int, default=10)
    a = ap.parse_args()
    setup_logging("extra_queries")
    res = build(a.root, a.top)
    (a.root / "extra_queries.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    log.info("wrote %s with %d queries", a.root / "extra_queries.json", len(res["queries"]))


if __name__ == "__main__":
    main()
