"""One-off recalibration of a checkpoint: add a constant to the match logit (bias of the match sub-cells of the
aggregator's output layer), in the training weights and the EMA weights.

    python tools/diag/shift_match_bias.py runs/qts_s3/last.pt --shift 1.0986 [--reset-best]

Used when the focal weights of the match loss change (alpha 0.25 -> 0.5 moves the optimum of every logit by
ln 3): the network continues from where the new loss expects it instead of spending steps on moving one bias.
The checkpoint records the shift (``match_bias_shift``); a second call on the same file is refused. The original
is kept next to it as ``<name>.before_shift.pt``. ``--reset-best`` clears the best-score bookkeeping (needed when
the score it was computed with changed).
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import torch

log = logging.getLogger("shift_match_bias")
KEY = "aggregator.out.bias"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--shift", type=float, required=True)
    ap.add_argument("--reset-best", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    path = Path(args.ckpt)
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    if ckpt.get("match_bias_shift"):
        log.error("%s was already shifted by %s: refused", path, ckpt["match_bias_shift"])
        return 2
    backup = path.with_name(path.stem + ".before_shift.pt")
    shutil.copy2(path, backup)
    for part in ("model", "ema"):
        sd = ckpt.get(part)
        if sd is None:
            continue
        keys = [k for k in sd if k.endswith(KEY)]
        if len(keys) != 1:
            raise SystemExit(f"{part}: expected one '{KEY}', found {keys}")
        b = sd[keys[0]]
        before = b[:4].tolist()
        b[:4] += args.shift  # channels 0..3 are the four stride-4 sub-cells of the match logit (pixel shuffle)
        log.info("%s %s[:4]: %s -> %s", part, keys[0], [round(v, 3) for v in before], [round(v, 3) for v in b[:4].tolist()])
    ckpt["match_bias_shift"] = args.shift
    if args.reset_best:
        log.info("best score %.4f -> reset", float(ckpt.get("best", -1.0)))
        ckpt["best"] = -1.0
    torch.save(ckpt, str(path))
    log.info("wrote %s (step %s); original kept as %s", path, ckpt.get("step"), backup.name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
