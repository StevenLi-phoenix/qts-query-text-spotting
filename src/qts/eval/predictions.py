"""Prediction JSONL (one line per (image, query)) reader / writer, shared by every detector."""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from qts.io import detection_from_dict, detection_to_dict
from qts.types import Detection

log = logging.getLogger(__name__)


@dataclass
class PredLine:
    """Detections of one query on one image.

    ``ms`` convention: the wall time spent on this line. A detector that runs the backbone once per
    frame puts the whole per-frame time on the first line of that image and 0.0 on the others, so
    that ``sum(ms over the lines of an image)`` is the cost of answering every query of that frame.
    """

    image: str
    query: str
    dets: list[Detection] = field(default_factory=list)
    ms: float | None = None

    def to_dict(self) -> dict:
        d: dict = {
            "image": self.image,
            "query": self.query,
            "dets": [detection_to_dict(x) for x in self.dets],
        }
        if self.ms is not None:
            d["ms"] = round(float(self.ms), 3)
        return d


def write_predictions(path: Path, lines: Iterable[PredLine]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for ln in lines:
            f.write(json.dumps(ln.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    log.info("wrote %d prediction lines to %s", n, path)
    return n


def read_predictions(path: Path) -> dict[tuple[str, str], PredLine]:
    out: dict[tuple[str, str], PredLine] = {}
    dup = 0
    with path.open(encoding="utf-8") as f:
        for ln_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            key = (d["image"], d["query"])
            if key in out:
                dup += 1
            out[key] = PredLine(
                image=d["image"],
                query=d["query"],
                dets=[detection_from_dict(x) for x in d.get("dets", [])],
                ms=d.get("ms"),
            )
    if dup:
        log.warning("%s: %d duplicate (image, query) lines, the last one wins", path, dup)
    log.info("read %d prediction lines from %s", len(out), path)
    return out
