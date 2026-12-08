"""Wiring check: over-fit a small fixed set of stub scenes and score the same scenes through the real
inference path (eval-set directory -> ``qts.infer`` -> prediction JSONL -> metrics).

    python tests/model/overfit_check.py --steps 1500 --out /tmp/yolo-ocr-model/overfit

Every scene has: a line and its off-by-one twin, words with spaces, repeated characters, a slightly rotated
line, a line at an arbitrary angle (including upside-down), a perspective line with wide tracking and
unequal end heights, a sentence wrapped over two lines; queries cover whole lines, substrings (with and
without the differing character), a space, repeats, the rotated / perspective lines, a match across the
line break, off-by-one negatives, and a 20-40 character line queried whole and with one character changed.

Pass criteria (docs/DESIGN.md, section 3 + task brief): instance F1 >= 0.95 at polygon IoU >= 0.5, no
near-miss negative query fires, mean corner error of matched boxes <= 0.15 text heights.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import stub_synth

from qts.infer import Predictor, run_evalset
from qts.model.quickeval import quick_eval
from qts.train import Config, train

log = logging.getLogger("overfit_check")

CRITERIA = {"f1": 0.95, "near_miss_fired": 0, "corner_err_mean": 0.15}


def run(steps: int = 1500, n_images: int = 8, out: str = "/tmp/yolo-ocr-model/overfit", seed: int = 0,
        overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    out_dir = Path(out)
    triples = stub_synth.make_overfit_set(n_images, seed)
    root = stub_synth.write_evalset(out_dir / "evalset", triples)
    k = max(len(t[2]) for t in triples)
    cfg = Config()
    cfg.train.out_dir = str(out_dir / "run")
    cfg.train.steps = steps
    cfg.train.batch_size = n_images
    cfg.train.warmup_steps = min(100, steps // 10)
    cfg.train.log_every = 50
    cfg.train.ckpt_every = 10**9
    cfg.train.keep_ckpts = 0
    cfg.train.eval_every = max(steps // 6, 1)
    cfg.train.eval_sets = [str(root)]
    cfg.train.eval_limit = None
    cfg.train.ema_decay = 0.98
    cfg.train.ema_warmup = 50
    cfg.data.num_workers = 4
    cfg.data.enc.num_queries = k
    for key, val in (overrides or {}).items():
        section, name = key.split(".")
        setattr(getattr(cfg, section), name, val)
    t0 = time.perf_counter()
    res = train(cfg, fixed=triples)
    train_s = time.perf_counter() - t0
    final: dict[str, Any] = {}
    for name in ("ema", "model"):
        pred = Predictor(res[name], device=cfg.train.device, amp=cfg.train.amp, decode=cfg.decode)
        speed = run_evalset(pred, root, out_dir / f"pred_{name}.jsonl")
        final[name] = {**quick_eval(root, out_dir / f"pred_{name}.jsonl"), **speed}
    with (out_dir / "curve.csv").open("w", newline="") as f:
        cols = ["step", "loss", "align", "align_acc_pos", "aux", "aux_acc_char", "match_focal", "match_dice", "geo",
                "geo_corner_err_h", "match_pos_prob", "match_neg_peak", "it_per_s"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for row in res["history"]:
            w.writerow({c: (round(row[c], 4) if isinstance(row.get(c), float) else row.get(c)) for c in cols})
    m = final["ema"]
    ok = m["f1"] >= CRITERIA["f1"] and m["near_miss_fired"] <= CRITERIA["near_miss_fired"] and m["corner_err_mean"] <= CRITERIA["corner_err_mean"]
    summary = {"pass": bool(ok), "steps": steps, "train_seconds": round(train_s, 1), "n_images": n_images, "queries_per_image": k,
               "final": final, "criteria": CRITERIA}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    log.info("over-fit check %s after %d steps (%.0f s): EMA F1 %.3f (P %.3f R %.3f), near-miss fired %d/%d, "
             "negatives fired %d/%d, corner err %.3f h (p90 %.3f); raw F1 %.3f", "PASSED" if ok else "FAILED", steps, train_s,
             m["f1"], m["precision"], m["recall"], m["near_miss_fired"], m["near_miss_queries"], m["neg_fired"], m["neg_queries"],
             m["corner_err_mean"], m["corner_err_p90"], final["model"]["f1"])
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--images", type=int, default=8)
    ap.add_argument("--out", default="/tmp/yolo-ocr-model/overfit")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    summary = run(a.steps, a.images, a.out, a.seed)
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
