"""Table of the ``decode_grid.py`` variants: python tools/diag/grid_table.py /tmp/grid/ksp [/tmp/grid/case ...]"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    for d in sys.argv[1:]:
        root = Path(d)
        print(f"== {root}")
        print(f"{'variant':22s} {'AP50':>6s} {'AP70':>6s} {'APpos70':>7s} | fixed tau 0.5: {'P':>5s} {'R':>5s} {'F1_70':>6s} {'cov>=.9':>7s} {'corner':>12s} | best-F1 tau {'F1':>6s} | qFPR@.5")
        for n in json.loads((root / "names.json").read_text()):
            r = json.loads((root / f"{n}.report.json").read_text())
            ap, fx = r["ap"], r["ops"]["fixed"]
            ce = fx["corner_err"]["strict"]
            q = fx.get("query", {})
            print(
                f"{n:22s} {ap['iou50']['ap']:6.3f} {ap['iou70']['ap']:6.3f} {ap['iou70_pos']['ap']:7.3f} | "
                f"               {fx['instance']['iou50']['precision']:5.3f} {fx['instance']['iou50']['recall']:5.3f} {fx['instance']['iou70']['f1']:6.3f} "
                f"{100 * fx['coverage']['frac_ge']:6.1f}% {ce['mean']:5.3f}/{ce.get('p90', float('nan')):5.3f} | "
                f"{ap['iou50']['best_f1_tau']:5.2f} {ap['iou50']['best_f1']:6.3f} | {q.get('fpr', float('nan')):.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
