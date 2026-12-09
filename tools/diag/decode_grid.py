"""Decode-side calibration grid on one checkpoint: the network runs once per frame, every variant of
(logit shift, bin_thr, score_mode) decodes the same match / geometry maps and is scored with ``qts.eval``.

    python tools/diag/decode_grid.py --ckpt runs/qts_s3/last.pt --eval data/eval/ksp_subs --out /tmp/grid/ksp [--limit N]

A logit shift of ln 3 = 1.10 is what a match loss with symmetric focal weights (alpha 0.5 instead of 0.25) would
add to the logits of a calibrated model; the grid shows what the detections look like in that regime before
anything is retrained.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from qts.eval.metrics import ScoreConfig, score
from qts.infer import Predictor
from qts.io import detection_to_dict, read_index
from qts.model.decode import DecodeConfig, decode_batch

log = logging.getLogger("decode_grid")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shifts", default="0,0.55,1.1")
    ap.add_argument("--bin-thrs", default="0.3,0.5")
    ap.add_argument("--modes", default="mean,core")
    ap.add_argument("--min-score", type=float, default=0.1)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    root, out = Path(args.eval), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grid = list(itertools.product([float(x) for x in args.shifts.split(",")], [float(x) for x in args.bin_thrs.split(",")], args.modes.split(",")))
    names = [f"s{s:.2f}_b{b:.2f}_{m}" for s, b, m in grid]
    cfgs = [DecodeConfig(bin_thr=b, min_score=args.min_score, score_mode=m) for _, b, m in grid]
    pred = Predictor.from_checkpoint(args.ckpt, device=args.device)
    raw: list[tuple[list[str], np.ndarray, np.ndarray]] = []

    def grab(texts: list[str], match: np.ndarray, geo: np.ndarray) -> list[list]:
        raw.append((list(texts), match, geo))
        return [[] for _ in texts]

    pred._decode = grab  # type: ignore[method-assign]
    files = [(out / f"{n}.jsonl").open("w", encoding="utf-8") for n in names]
    n_items = 0
    for it in read_index(root):
        if args.limit is not None and n_items >= args.limit:
            break
        n_items += 1
        img = cv2.cvtColor(cv2.imread(str(root / it.image)), cv2.COLOR_BGR2RGB)
        raw.clear()
        queries = list(dict.fromkeys(q.text for q in it.queries))
        pred.infer_scales(img, queries, (1.0,))
        for (shift, _, _), cfg, f in zip(grid, cfgs, files):
            for texts, match, geo in raw:
                for t, dets in zip(texts, decode_batch(match + shift, geo, cfg)):
                    f.write(json.dumps({"image": it.image, "query": t, "dets": [detection_to_dict(d) for d in dets], "ms": 0.0}, ensure_ascii=False) + "\n")
        if n_items % 100 == 0:
            log.info("%d items", n_items)
    for f in files:
        f.close()
    rows = []
    for n in names:
        rep = score(root, out / f"{n}.jsonl", ScoreConfig(limit=args.limit, tau=0.5))
        (out / f"{n}.report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
        rows.append((n, rep))
    (out / "names.json").write_text(json.dumps(names), encoding="utf-8")
    log.info("wrote %d variants x %d items to %s", len(names), n_items, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
