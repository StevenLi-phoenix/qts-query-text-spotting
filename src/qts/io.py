"""JSON (de)serialisation of the shared contracts and the on-disk formats used by every eval set.

Eval set layout (synthetic val, hand-labelled real frames, injection tests all use it)::

    <root>/index.jsonl      one EvalItem per line
    <root>/frames/...       images referenced by EvalItem.image (path relative to <root>)

Prediction file (one line per (image, query) pair, written by the model and by every baseline)::

    {"image": "frames/000123.png", "query": "...", "dets": [{"quad": [[x, y] * 4], "score": 0.93,
     "track_id": 4}], "ms": 7.1}
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from qts.types import CharBox, Detection, FrameLabel, QueryTarget, Span, TextInstance

log = logging.getLogger(__name__)


def _q(quad: Any) -> list[list[float]]:
    return [[round(float(x), 2), round(float(y), 2)] for x, y in np.asarray(quad, dtype=np.float32)]


def _uq(v: Any) -> np.ndarray:
    return np.asarray(v, dtype=np.float32).reshape(4, 2)


def instance_to_dict(inst: TextInstance) -> dict[str, Any]:
    return {
        "text": inst.text,
        "chars": [None if c is None else {"q": _q(c.quad), "v": round(float(c.vis), 3)} for c in inst.chars],
        "quad": _q(inst.quad),
        "track_id": inst.track_id,
        "kind": inst.kind,
        "truncated": inst.truncated,
        "full_text": inst.full_text,
        "style": inst.style,
        "block_id": inst.block_id,
        "line_index": inst.line_index,
    }


def instance_from_dict(d: dict[str, Any]) -> TextInstance:
    chars: list[CharBox | None] = [
        None if c is None else CharBox(char=ch, quad=_uq(c["q"]), vis=float(c.get("v", 1.0)))
        for ch, c in zip(d["text"], d["chars"], strict=True)
    ]
    return TextInstance(
        text=d["text"],
        chars=chars,
        quad=_uq(d["quad"]),
        track_id=int(d.get("track_id", -1)),
        kind=d.get("kind", "generic"),
        truncated=bool(d.get("truncated", False)),
        full_text=d.get("full_text"),
        style=d.get("style", {}),
        block_id=int(d.get("block_id", -1)),
        line_index=int(d.get("line_index", 0)),
    )


def label_to_dict(label: FrameLabel) -> dict[str, Any]:
    return {"instances": [instance_to_dict(i) for i in label.instances], "ignore": [_q(q) for q in label.ignore]}


def label_from_dict(d: dict[str, Any]) -> FrameLabel:
    return FrameLabel(
        instances=[instance_from_dict(i) for i in d.get("instances", [])],
        ignore=[_uq(q) for q in d.get("ignore", [])],
    )


def span_to_dict(s: Span) -> dict[str, Any]:
    return {
        "quad": _q(s.quad),
        "char_quads": [None if c is None else _q(c) for c in s.char_quads],
        "track_id": s.track_id,
        "instance_index": s.instance_index,
        "coverage": round(float(s.coverage), 3),
    }


def span_from_dict(d: dict[str, Any]) -> Span:
    return Span(
        quad=_uq(d["quad"]),
        char_quads=[None if c is None else _uq(c) for c in d.get("char_quads", [])],
        track_id=int(d.get("track_id", -1)),
        instance_index=int(d.get("instance_index", -1)),
        coverage=float(d.get("coverage", 1.0)),
    )


def query_to_dict(q: QueryTarget) -> dict[str, Any]:
    return {
        "text": q.text,
        "spans": [span_to_dict(s) for s in q.spans],
        "ignore_spans": [span_to_dict(s) for s in q.ignore_spans],
        "neg_kind": q.neg_kind,
    }


def query_from_dict(d: dict[str, Any]) -> QueryTarget:
    return QueryTarget(
        text=d["text"],
        spans=[span_from_dict(s) for s in d.get("spans", [])],
        ignore_spans=[span_from_dict(s) for s in d.get("ignore_spans", [])],
        neg_kind=d.get("neg_kind"),
    )


def detection_to_dict(det: Detection) -> dict[str, Any]:
    return {"quad": _q(det.quad), "score": round(float(det.score), 5), "track_id": int(det.track_id)}


def detection_from_dict(d: dict[str, Any]) -> Detection:
    return Detection(quad=_uq(d["quad"]), score=float(d["score"]), track_id=int(d.get("track_id", -1)))


@dataclass
class EvalItem:
    """One image of an eval set with its queries and ground truth."""

    image: str  # path relative to the eval-set root
    queries: list[QueryTarget]
    clip: str = ""  # frames sharing a clip id form a sequence (ordered by ``frame``) for tracking metrics
    frame: int = -1  # frame index inside the source video / clip
    t: float = -1.0  # seconds inside the source video, when known
    ignore: list[np.ndarray] = field(default_factory=list)  # regions excluded from false-positive counting
    label: FrameLabel | None = None  # full transcription, only for synthetic sets
    meta: dict[str, Any] = field(default_factory=dict)  # tags such as {"window": "hard_0327"}

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "image": self.image,
            "clip": self.clip,
            "frame": self.frame,
            "t": self.t,
            "queries": [query_to_dict(q) for q in self.queries],
            "ignore": [_q(q) for q in self.ignore],
            "meta": self.meta,
        }
        if self.label is not None:
            d["label"] = label_to_dict(self.label)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "EvalItem":
        return EvalItem(
            image=d["image"],
            queries=[query_from_dict(q) for q in d.get("queries", [])],
            clip=d.get("clip", ""),
            frame=int(d.get("frame", -1)),
            t=float(d.get("t", -1.0)),
            ignore=[_uq(q) for q in d.get("ignore", [])],
            label=label_from_dict(d["label"]) if d.get("label") else None,
            meta=d.get("meta", {}),
        )


def write_index(root: Path, items: list[EvalItem]) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    path = root / "index.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it.to_dict(), ensure_ascii=False) + "\n")
    log.info("wrote %d eval items to %s", len(items), path)
    return path


def read_index(root: Path) -> Iterator[EvalItem]:
    with (root / "index.jsonl").open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield EvalItem.from_dict(json.loads(line))
