"""Print per-frame series (state, height, alpha, visible, source) of a labels file: ``python -m tools.label_sub.series CLIP [--pre] [--step 4] [--q 2]``."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tools.label_sub.common import WORK, quad_height, quad_width
from tools.label_sub.labels import load_labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clip")
    ap.add_argument("--pre", action="store_true")
    ap.add_argument("--step", type=int, default=4)
    ap.add_argument("--q", type=int, nargs="*")
    a = ap.parse_args()
    lab = load_labels(a.clip, WORK / a.clip / "pre.json" if a.pre else None)
    for qi, q in enumerate(lab.queries):
        if a.q is not None and qi not in a.q:
            continue
        print(f"== q{qi} {q.text!r} tags={q.tags}")
        row = []
        for f in sorted(lab.frames):
            fq = lab.frames[f][qi]
            if fq.state == "absent" or (f % a.step):
                continue
            if fq.lines:
                h = min(quad_height(np.asarray(l.quad)) for l in fq.lines)
                al = min(l.alpha for l in fq.lines)
                vis = np.mean([l.visible for l in fq.lines])
                row.append(f"{f}:{fq.state[0]}{'/' + fq.reason[:3] if fq.reason else ''} h{h:.0f} a{al:.2f} v{vis:.2f} {fq.lines[0].src[:3]}")
            else:
                row.append(f"{f}:{fq.state[0]}/{fq.reason[:3]}")
        print("\n".join("  ".join(row[i : i + 4]) for i in range(0, len(row), 4)))


if __name__ == "__main__":
    main()
