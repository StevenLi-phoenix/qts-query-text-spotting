"""How well do the chain maps separate a query from its one-edit variants, at the place where the true string is?

    python tools/diag/chain_sep.py --ckpt runs/qts_s3/last.pt --eval data/eval/case_p2_tneg --target "<string>"

For every frame with the target on screen, the target query and its near-miss negatives (``neg_kind`` of the
eval set) are run; inside each ground-truth box of the target the script takes the maximum of the fine-scale
chain bottleneck M, the coarse-scale M and the match probability. Reported per edit kind: AUC (1.0 = every
true query scores above every altered one) and the medians. ``--radius`` re-runs the chain with another reach.
"""

from __future__ import annotations

import argparse
import collections
import logging
from pathlib import Path

import cv2
import numpy as np
import torch

from qts.infer import Predictor
from qts.io import read_index

log = logging.getLogger("chain_sep")


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="stable")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # average ranks of ties
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--radius", type=int, default=None, help="override the chain reach (stride-8 cells)")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pred = Predictor.from_checkpoint(args.ckpt, device=args.device)
    model = pred.model
    if args.radius is not None:
        model.chain.radius = args.radius
    log.info("chain radius %d, theta %s, temp %s", model.chain.radius, model.chain.log_theta.detach().exp().tolist(),
             model.chain.log_temp.detach().exp().tolist())
    root = Path(args.eval)
    rows: dict[str, list[tuple[float, float, float]]] = collections.defaultdict(list)
    n = 0
    for it in read_index(root):
        tq = next((q for q in it.queries if q.text == args.target), None)
        if tq is None or not tq.spans:
            continue
        if args.limit is not None and n >= args.limit:
            break
        n += 1
        img = cv2.cvtColor(cv2.imread(str(root / it.image)), cv2.COLOR_BGR2RGB)
        qs = [(q.text, q.neg_kind or "target") for q in it.queries if q.text == args.target or (q.neg_kind and not q.spans)]
        with torch.inference_mode():
            feats = pred._backbone(img)
            qenc = pred._query_batch([t for t, _ in qs])
            with torch.autocast(pred.device.type, dtype=torch.float16, enabled=pred.amp):
                o = model.match(feats, qenc)
        cm = o["chain_m"][0].float().cpu().numpy()  # (K, 2, h8, w8)
        prob = torch.sigmoid(o["match"][0].float()).cpu().numpy()  # (K, h4, w4)
        for sp in tq.spans:
            if sp.coverage < 0.95:
                continue  # whole occurrences only: a wrapped / cut one cannot complete a chain by construction
            m8 = np.zeros(cm.shape[2:], np.uint8)
            cv2.fillConvexPoly(m8, np.round(sp.quad / 8.0).astype(np.int32), 1)
            m8 = cv2.dilate(m8, np.ones((3, 3), np.uint8)) > 0
            m4 = np.zeros(prob.shape[1:], np.uint8)
            cv2.fillConvexPoly(m4, np.round(sp.quad / 4.0).astype(np.int32), 1)
            m4 = cv2.dilate(m4, np.ones((3, 3), np.uint8)) > 0
            for k, (_, kind) in enumerate(qs):
                rows[kind].append((float(cm[k, 0][m8].max()), float(cm[k, 1][m8].max()), float(prob[k][m4].max())))
    pos = np.array(rows.pop("target"))
    log.info("%d frames, %d whole target occurrences", n, len(pos))
    log.info("%-12s %5s | AUC %6s %6s %6s | median %6s %6s %6s | share above the 10th percentile of the true query: %s",
             "kind", "n", "fine", "coarse", "match", "fine", "coarse", "match", "fine coarse match")
    log.info("%-12s %5d |     %6s %6s %6s |        %6.3f %6.3f %6.3f |", "target", len(pos), "", "", "", *np.median(pos, 0))
    p10 = np.percentile(pos, 10, axis=0)
    for kind, v in sorted(rows.items()):
        a = np.array(v)
        log.info("%-12s %5d |     %6.3f %6.3f %6.3f |        %6.3f %6.3f %6.3f | %5.1f%% %5.1f%% %5.1f%%", kind, len(a),
                 auc(pos[:, 0], a[:, 0]), auc(pos[:, 1], a[:, 1]), auc(pos[:, 2], a[:, 2]), *np.median(a, 0),
                 *(100 * (a >= p10).mean(0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
