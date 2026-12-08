"""Statistics of the finished eval set: ``python -m tools.label_sub.stats``  (reads it back through ``qts.io.read_index``)."""

from __future__ import annotations

import collections
import logging

import numpy as np

from qts.io import read_index
from tools.label_sub.common import OUT, quad_height


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    items = list(read_index(OUT))
    print("items", len(items), "clips", sorted({i.clip for i in items}))
    for clip in sorted({i.clip for i in items}):
        its = sorted([i for i in items if i.clip == clip], key=lambda i: i.frame)
        print(f"\n== {clip}: {len(its)} frames, f{its[0].frame}..f{its[-1].frame} (t {its[0].t:.3f}..{its[-1].t:.3f}), contiguous={[i.frame for i in its] == list(range(its[0].frame, its[-1].frame + 1))}")
        texts = [q.text for q in its[0].queries]
        for ti, t in enumerate(texts):
            pos = ign = neg = 0
            hs: list[float] = []
            for it in its:
                q = it.queries[ti]
                if q.spans:
                    pos += 1
                    hs.append(min(quad_height(np.asarray(s.quad)) for s in q.spans))
                elif q.ignore_spans:
                    ign += 1
                else:
                    neg += 1
            hr = f"h {min(hs):.0f}..{max(hs):.0f}px" if hs else "-"
            print(f"  {t!r}: positive {pos}, ignore {ign}, negative {neg}; {hr}")
    return None


if __name__ == "__main__":
    main()
