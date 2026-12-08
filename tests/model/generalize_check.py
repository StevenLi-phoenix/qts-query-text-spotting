"""Short learning check beyond memorisation: train on a *stream* of random stub scenes, score held-out
scenes with typed queries (off-by-one twins, near-miss negatives, rotation, perspective, wrapped lines).

    python tests/model/generalize_check.py --steps 2400 --out /tmp/yolo-ocr-model/generalize
    python tests/model/generalize_check.py --real-synth ...    # train stream from qts.synth instead

Not a pass / fail test: a few minutes of training cannot reach final quality. It shows whether the
alignment / aggregation mechanism transfers to scenes and strings it has never seen.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import stub_synth

from qts.train import Config, train

log = logging.getLogger("generalize_check")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--out", default="/tmp/yolo-ocr-model/generalize")
    ap.add_argument("--real-synth", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--val-scenes", type=int, default=24)
    a = ap.parse_args()
    out = Path(a.out)
    root = stub_synth.write_evalset(out / "val", stub_synth.make_overfit_set(a.val_scenes, seed=1234))
    cfg = Config()
    if not a.real_synth:
        cfg.data.generator = f"{HERE / 'stub_synth.py'}:StubGenerator"
        cfg.data.query_sampler = f"{HERE / 'stub_synth.py'}:sample_queries"
    cfg.data.num_workers = a.workers
    cfg.train.out_dir = str(out / "run")
    cfg.train.steps = a.steps
    cfg.train.warmup_steps = 200
    cfg.train.ema_decay = 0.995
    cfg.train.ema_warmup = 200
    cfg.train.log_every = 100
    cfg.train.ckpt_every = 10**9
    cfg.train.keep_ckpts = 0
    cfg.train.eval_every = max(a.steps // 4, 1)
    cfg.train.eval_sets = [str(root)]
    cfg.train.eval_limit = None
    res = train(cfg)
    hist = res["history"]
    (out / "history.json").write_text(json.dumps(hist, indent=1) + "\n")
    log.info("done: %d steps, last window %s", res["step"], {k: round(v, 4) for k, v in hist[-1].items() if k in (
        "loss", "align_acc_pos", "aux_acc_char", "match_pos_prob", "match_neg_peak", "geo_corner_err_h", "it_per_s", "data_frac")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
