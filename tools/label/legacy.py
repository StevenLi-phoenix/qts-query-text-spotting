"""Loaders for the legacy (OCR + template matching + tracking) detector's results in ``assets/kaorou-p2``.

All of them are mapped onto decode-frame indices with the convention the legacy tools used
(``frame = round(t * LEGACY_FPS)``, verified in ``sample_frames.verify_numbering`` to equal the PyAV
decode index for every picture of the video).  The OCR rows (``dets_a/b.jsonl``) were produced on
ffmpeg-resampled frames, so their frame is only good to +-1; consumers should use a +-2 window.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache

from tools.label.common import LEGACY_DIR, LEGACY_FPS, TARGET, Box

log = logging.getLogger("label.legacy")

SIM_MIN = 5 / 14  # >= 5 of the 14 inked target characters in order: "looks like the target"


@dataclass(frozen=True)
class LegacyHit:
    frame: int
    box: Box  # x, y, w, h
    src: str  # legacy_ocr | legacy_tpl
    score: float
    text: str


def target_chars(s: str = TARGET) -> str:
    """Inked characters of the query (whitespace dropped)."""
    return "".join(ch for ch in s if not ch.isspace())


def lcs_len(a: str, b: str) -> int:
    """Length of the longest common subsequence of two short strings."""
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return prev[-1]


def target_sim(text: str) -> float:
    """LCS(text, target) / len(target) in [0, 1]; 1.0 = every target character appears in order."""
    tc = target_chars()
    return lcs_len("".join(text.split()), tc) / len(tc)


def target_range(text: str) -> tuple[int, int] | None:
    """Index range [j0, j1) of the target's inked characters (index into ``target_chars()``) that ``text`` matches
    in an LCS alignment; None when fewer than 3 characters match."""
    tc = target_chars()
    t = "".join(text.split())
    n, m = len(t), len(tc)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n):
        for j in range(m):
            dp[i + 1][j + 1] = dp[i][j] + 1 if t[i] == tc[j] else max(dp[i][j + 1], dp[i + 1][j])
    if dp[n][m] < 3:
        return None
    i, j, js = n, m, []
    while i > 0 and j > 0:
        if t[i - 1] == tc[j - 1] and dp[i][j] == dp[i - 1][j - 1] + 1:
            js.append(j - 1)
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return min(js), max(js) + 1


@lru_cache(maxsize=1)
def legacy_boxes() -> dict[int, list[Box]]:
    """``boxes_v3.json``: the loose rectangles that were actually mosaicked, per frame."""
    raw = json.loads((LEGACY_DIR / "boxes_v3.json").read_text())
    return {int(k): [tuple(float(v) for v in b) for b in bs] for k, bs in raw.items()}  # type: ignore[misc]


@lru_cache(maxsize=1)
def legacy_hits() -> dict[int, list[LegacyHit]]:
    """OCR + template rows of ``dets_a/b/tpl.jsonl`` grouped by frame (comment rows skipped)."""
    out: dict[int, list[LegacyHit]] = defaultdict(list)
    n = 0
    for fn, src in (("dets_a", "legacy_ocr"), ("dets_b", "legacy_ocr"), ("dets_tpl", "legacy_tpl")):
        for line in (LEGACY_DIR / f"{fn}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            d = json.loads(line)
            f = int(round(d["t"] * LEGACY_FPS))
            out[f].append(
                LegacyHit(f, (float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"])), src, float(d.get("score", 0)), d.get("text", ""))
            )
            n += 1
    log.info("legacy: %d detection rows over %d frames; boxes_v3 on %d frames", n, len(out), len(legacy_boxes()))
    return out


def legacy_near(frame: int, radius: int = 2) -> tuple[list[Box], list[LegacyHit]]:
    """Legacy mosaic boxes (exact frame) and detection rows within +-radius frames."""
    boxes = legacy_boxes().get(frame, [])
    hits = [h for d in range(-radius, radius + 1) for h in legacy_hits().get(frame + d, [])]
    return boxes, hits
