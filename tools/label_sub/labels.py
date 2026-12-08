"""Label data model of the subtitle-tracking set (one JSON per clip) and its serialisation.

``queries[i]`` = one subtitle text (``lines`` = its visual lines, joined by one space to form the query);
``frames[frame][i]`` = per-frame state of that query: ``absent`` / ``pos`` / ``ign`` and, when present, one
``LineObs`` per visual line (tight quad of the white glyph fill, reading order tl,tr,br,bl, in 720p px).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from tools.label_sub.common import OUT

log = logging.getLogger("label_sub.labels")
LABEL_DIR = OUT / "labels"


@dataclass
class LineObs:
    quad: list[list[float]]  # 4x2
    src: str  # ocr | interp | manual | snap
    alpha: float = 1.0  # estimated sprite opacity
    visible: float = 1.0  # fraction of this line's characters inside the image (partial / cut-off)
    full_w: float = 0.0  # width of the whole (unclipped) line along the reading direction; 0 = same as the quad
    note: str = ""


@dataclass
class QDef:
    text: str
    lines: list[str]
    track_id: int
    tags: list[str] = field(default_factory=list)
    char_edges: dict[str, list] | None = None  # optional hand char extents per line index: [[a, b], ...] along the line


@dataclass
class FrameQ:
    state: str = "absent"  # absent | pos | ign
    reason: str = ""
    lines: list[LineObs] = field(default_factory=list)
    verified: bool = False  # a human looked at this exact frame


@dataclass
class Labels:
    clip: str
    queries: list[QDef]
    frames: dict[int, list[FrameQ]]

    def frame_view(self, frame: int):
        fq = self.frames.get(frame)
        if fq is None:
            return []
        out = []
        for q, f in zip(self.queries, fq):
            if f.state != "absent":
                out.append((q.text, f.state, [np.asarray(l.quad) for l in f.lines]))
        return out

    def save(self, path: Path | None = None) -> Path:
        path = path or LABEL_DIR / f"{self.clip}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        d = {
            "clip": self.clip,
            "queries": [asdict(q) for q in self.queries],
            "frames": {str(k): [asdict(f) for f in v] for k, v in sorted(self.frames.items())},
        }
        path.write_text(json.dumps(d, ensure_ascii=False))
        return path


def load_labels(clip: str, path: Path | None = None) -> Labels:
    d = json.loads((path or LABEL_DIR / f"{clip}.json").read_text())
    qs = [QDef(**q) for q in d["queries"]]
    frames = {
        int(k): [FrameQ(f["state"], f.get("reason", ""), [LineObs(**l) for l in f["lines"]], f.get("verified", False)) for f in v]
        for k, v in d["frames"].items()
    }
    return Labels(d["clip"], qs, frames)
