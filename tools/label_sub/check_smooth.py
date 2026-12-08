"""Temporal consistency of the labels: lists adjacent-frame corner jumps and accelerations that look wrong.

``python -m tools.label_sub.check_smooth [--clips ksp_a ...] [--jump 0.25] [--acc 0.12]``
Per track (query line) in a clip, for frames f-1,f,f+1 that all carry a quad (positive or ignore), report
  * jump  : max corner displacement f-1 -> f larger than ``jump`` x line height (or 8 px at least);
  * accel : max |p(f+1) - 2 p(f) + p(f-1)| larger than ``acc`` x line height + 2 px (a kink in an otherwise smooth path);
  * size  : height change between adjacent frames larger than 12 %.
Hard cuts (scene / subtitle changes) show up as jumps by design; they are listed as such so each can be checked.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np

from qts.io import read_index
from tools.label_sub.common import CLIPS, OUT, quad_height

log = logging.getLogger("label_sub.check")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", nargs="*", default=list(CLIPS))
    ap.add_argument("--jump", type=float, default=0.25)
    ap.add_argument("--acc", type=float, default=0.12)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    items = [it for it in read_index(OUT) if it.clip in a.clips]
    flags = 0
    for clip in a.clips:
        its = sorted([i for i in items if i.clip == clip], key=lambda i: i.frame)
        tracks: dict[tuple[str, int], dict[int, tuple[np.ndarray, str]]] = {}  # key (text, track_id): substring spans have their own track id
        for it in its:
            for q in it.queries:
                for kind, spans in (("pos", q.spans), ("ign", q.ignore_spans)):
                    for s in spans:
                        tracks.setdefault((q.text, s.track_id), {})[it.frame] = (np.asarray(s.quad, np.float64), kind)
        for (text, tid), tr in sorted(tracks.items(), key=lambda kv: kv[0][1]):
            fs = sorted(tr)
            out = []
            for f in fs:
                if f - 1 in tr and f in tr:
                    p0, p1 = tr[f - 1][0], tr[f][0]
                    h = max(quad_height(p1), 1.0)
                    d = float(np.abs(p1 - p0).max())
                    if d > max(self_thr := a.jump * h, 8.0):
                        out.append(f"jump f{f - 1}->{f} {d:.1f}px (h {h:.0f})")
                    if abs(quad_height(p1) / max(quad_height(p0), 1e-6) - 1) > 0.12:
                        out.append(f"size f{f - 1}->{f} h {quad_height(p0):.1f}->{quad_height(p1):.1f}")
                    if f + 1 in tr:
                        p2 = tr[f + 1][0]
                        ac = float(np.abs(p2 - 2 * p1 + p0).max())
                        if ac > a.acc * h + 2.0:
                            out.append(f"accel f{f} {ac:.1f}px (h {h:.0f})")
            flags += len(out)
            print(f"{clip} {text!r} track {tid}: {len(fs)} frames with a quad, {len(out)} flags")
            for o in out:
                print("   ", o)
    print("total flags", flags)


if __name__ == "__main__":
    main()
