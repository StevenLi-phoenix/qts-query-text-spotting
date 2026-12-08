"""Paired near-miss diagnostic (GPU): same image, a query vs. the query with ONE inked character replaced
by an unrelated one of the same script. Scores = best detection overlapping the ground-truth box.

    python tests/model/diag_nearmiss.py <ckpt> data/val/synth_heldout --pairs 480 [--out rows.json]

Pairs are balanced over query-length groups 3-5 / 6-11 / 12-24 / 25-64. Reported per group: mean scores,
how often the altered query still fires at 0.3, and the operating-point numbers: at the score threshold
where 85 % of the original strings are detected (one global threshold, and one per group), which share of
the altered strings is still reported.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from shapely.geometry import Polygon

from qts.data.glyphs import has_ink
from qts.infer import Predictor
from qts.model.decode import DecodeConfig

GROUPS = [(3, 6), (6, 12), (12, 25), (25, 65)]


def _best(dets: list, gt: Polygon) -> float:
    """Score of the best detection that covers more than 30 % of the ground-truth box."""
    s = 0.0
    for d in dets:
        p = Polygon(np.asarray(d.quad))
        if p.is_valid and gt.is_valid and p.intersection(gt).area / max(gt.area, 1e-6) > 0.3:
            s = max(s, d.score)
    return s


def collect(ckpt: str, root: Path, pairs: int, seed: int = 0, recall: float = 0.85) -> dict:
    rng = random.Random(seed)
    pred = Predictor.from_checkpoint(ckpt, device="cuda", decode=DecodeConfig(bin_thr=0.15, min_score=0.05))
    items = [json.loads(line) for line in (root / "index.jsonl").open(encoding="utf-8")]
    rng.shuffle(items)
    pool = [c for it in items[:300] for q in it["queries"] for c in q["text"] if has_ink(c)]
    per_group = pairs // len(GROUPS)
    count = {g: 0 for g in GROUPS}
    rows: list[tuple[float, int, float, float]] = []
    for it in items:
        if all(count[g] >= per_group for g in GROUPS):
            break
        cands = [q for q in it["queries"] if len(q["spans"]) == 1 and not q["ignore_spans"] and 3 <= len(q["text"]) <= 64]
        rng.shuffle(cands)
        for q in cands:
            g = next((g for g in GROUPS if g[0] <= len(q["text"]) < g[1]), None)
            if g is None or count[g] >= per_group:
                continue
            sp = q["spans"][0]
            quad = np.array(sp["quad"], np.float32)
            h = (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1])) / 2
            if h < 10 or sp.get("coverage", 1) < 0.99:
                continue
            idx = [i for i, c in enumerate(q["text"]) if has_ink(c)]
            i = rng.choice(idx)
            cjk = ord(q["text"][i]) > 0x2E80
            repl = rng.choice([c for c in pool if c != q["text"][i] and (ord(c) > 0x2E80) == cjk] or pool)
            neg = q["text"][:i] + repl + q["text"][i + 1 :]
            if any(neg in qq["text"] for qq in it["queries"] if qq["spans"]):
                continue
            img = cv2.cvtColor(cv2.imread(str(root / it["image"])), cv2.COLOR_BGR2RGB)
            out, _ = pred.predict(img, [q["text"], neg])
            gt = Polygon(quad)

            rows.append((float(h), len(q["text"]), _best(out[0], gt), _best(out[1], gt)))
            count[g] += 1
            break
    a = np.array(rows)
    res: dict = {"pairs": len(a), "recall": recall, "groups": {}}
    t_all = float(np.quantile(a[:, 2], 1 - recall))
    res["global_threshold"] = t_all
    for lo, hi in GROUPS:
        m = (a[:, 1] >= lo) & (a[:, 1] < hi)
        if m.sum() < 5:
            continue
        p, n = a[m, 2], a[m, 3]
        t_g = float(np.quantile(p, 1 - recall))
        res["groups"][f"{lo}-{hi - 1}"] = {
            "n": int(m.sum()), "pos_mean": float(p.mean()), "neg_mean": float(n.mean()),
            "pos_found_0.3": float(np.mean(p >= 0.3)), "neg_fires_0.3": float(np.mean(n >= 0.3)),
            "pos_gt_neg": float(np.mean(p > n)),
            "global_op": {"pos_detected": float(np.mean(p >= t_all)), "neg_fires": float(np.mean(n >= max(t_all, 1e-6)))},
            "group_op": {"threshold": t_g, "pos_detected": float(np.mean(p >= t_g)), "neg_fires": float(np.mean(n >= max(t_g, 1e-6)))},
        }  # fmt: skip
    res["rows"] = a.tolist()
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("root")
    ap.add_argument("--pairs", type=int, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    torch.backends.cudnn.benchmark = True
    res = collect(a.ckpt, Path(a.root), a.pairs, a.seed)
    print(f"pairs {res['pairs']}  global threshold for {res['recall']:.0%} detection of the original strings: {res['global_threshold']:.3f}")
    for name, g in res["groups"].items():
        print(
            f"len {name:5s} n={g['n']:3d} | original mean {g['pos_mean']:.3f}, altered mean {g['neg_mean']:.3f}, altered>=0.3: {g['neg_fires_0.3']:.0%}"
            f" | global op: original detected {g['global_op']['pos_detected']:.0%}, altered still reported {g['global_op']['neg_fires']:.0%}"
            f" | group op (thr {g['group_op']['threshold']:.3f}): detected {g['group_op']['pos_detected']:.0%}, altered {g['group_op']['neg_fires']:.0%}"
        )
    if a.out:
        Path(a.out).write_text(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
