"""How much of the final labels differs from the fully automatic pre-label (OCR + snapping, no hand keys).

``python -m tools.label_sub.compare_auto``: per clip, over every (query, frame) that is on screen in the final labels,
counts frames where the automatic result is missing, has another state, or its quad has IoU < 0.8 with the final one
(i.e. the hand pass changed it materially).
"""

from __future__ import annotations

import logging

import numpy as np
from shapely.geometry import Polygon

from tools.label_sub.common import CLIPS, WORK
from tools.label_sub.labels import load_labels


def iou(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = Polygon(a), Polygon(b)
    if not pa.is_valid or not pb.is_valid:
        return 0.0
    u = pa.union(pb).area
    return float(pa.intersection(pb).area / u) if u > 0 else 0.0


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    tot = bad = 0
    for clip in CLIPS:
        fin, auto = load_labels(clip), load_labels(clip, WORK / clip / "auto.json")
        n = b = miss = st = geo = 0
        for f, fqs in fin.frames.items():
            for qi, fq in enumerate(fqs):
                if fq.state == "absent":
                    continue
                n += 1
                aq = auto.frames[f][qi]
                if aq.state == "absent" or len(aq.lines) != len(fq.lines):
                    b += 1
                    miss += 1
                elif aq.state != fq.state:
                    b += 1
                    st += 1
                elif min(iou(np.asarray(x.quad), np.asarray(y.quad)) for x, y in zip(aq.lines, fq.lines)) < 0.8:
                    b += 1
                    geo += 1
        print(f"{clip}: {n} on-screen (query,frame) pairs, changed by hand pass {b} ({100 * b / max(n, 1):.1f}%): missing {miss}, state {st}, geometry {geo}")
        tot += n
        bad += b
    print(f"all: {tot} pairs, {bad} changed ({100 * bad / max(tot, 1):.1f}%)")


if __name__ == "__main__":
    main()
