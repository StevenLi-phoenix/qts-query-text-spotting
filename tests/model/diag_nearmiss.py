"""Paired near-miss diagnostic (GPU): same image, a query vs. the query changed by ONE edit.

    python tests/model/diag_nearmiss.py <ckpt> data/val/synth_heldout --pairs 480 [--out rows.json] [--scales 0.667]

Originals are balanced over query-length groups 3-5 / 6-11 / 12-24 / 25-64 (single, fully visible
occurrence, text height >= 10 px). Every original gets one altered query per edit kind: substitute (an
unrelated character of the same script), confusable (look-alike), delete, swap (adjacent), insert.
A query's score is the best detection overlapping the ground-truth box. Reported per length group and
kind: at the threshold where 85 % of the originals are detected, the share of altered queries that is
still reported. ``--scales`` runs the predictor on a resized frame (e.g. a teacher at 0.667x input).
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
KINDS = ("substitute", "confusable", "delete", "swap", "insert")


def _best(dets: list, gt: Polygon) -> float:
    """Score of the best detection covering > 30 % of the ground-truth box."""
    best = 0.0
    for d in dets:
        p = Polygon(np.asarray(d.quad))
        if p.is_valid and gt.is_valid and p.intersection(gt).area / max(gt.area, 1e-6) > 0.3:
            best = max(best, float(d.score))
    return best


def _alter(text: str, kind: str, rng: random.Random, nprng: np.random.Generator, pool: list[str]) -> str | None:
    if kind == "substitute":  # an unrelated character of the same script (the original protocol)
        idx = [i for i, c in enumerate(text) if has_ink(c)]
        i = rng.choice(idx)
        cjk = ord(text[i]) > 0x2E80
        repl = rng.choice([c for c in pool if c != text[i] and (ord(c) > 0x2E80) == cjk] or pool)
        return text[:i] + repl + text[i + 1 :]
    from qts.synth import make_near_negatives

    out = make_near_negatives(text, nprng, 1, kinds=[kind])
    return out[0][0] if out else None


def collect(ckpt: str, root: Path, pairs: int, seed: int = 0, recall: float = 0.85, **pred_kw: object) -> dict:
    rng = random.Random(seed)
    nprng = np.random.default_rng(seed)
    pred = Predictor.from_checkpoint(ckpt, device="cuda", decode=DecodeConfig(bin_thr=0.15, min_score=0.05), **pred_kw)
    items = [json.loads(line) for line in (root / "index.jsonl").open(encoding="utf-8")]
    rng.shuffle(items)
    pool = [c for it in items[:300] for q in it["queries"] for c in q["text"] if has_ink(c)]
    per_group = pairs // len(GROUPS)
    count = {g: 0 for g in GROUPS}
    rows: list[dict] = []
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
            on_screen = [qq["text"] for qq in it["queries"] if qq["spans"]]
            alts: dict[str, str] = {}
            for kind in KINDS:
                neg = _alter(q["text"], kind, rng, nprng, pool)
                if neg and neg != q["text"] and len(neg) <= 64 and not any(neg in s for s in on_screen):
                    alts[kind] = neg
            if "substitute" not in alts:
                continue
            img = cv2.cvtColor(cv2.imread(str(root / it["image"])), cv2.COLOR_BGR2RGB)
            out, _ = pred.predict(img, [q["text"], *alts.values()])
            gt = Polygon(quad)
            row = {"len": len(q["text"]), "h": float(h), "orig": _best(out[0], gt)}
            for kind, dets in zip(alts, out[1:]):
                row[kind] = _best(dets, gt)
            rows.append(row)
            count[g] += 1
            break
    res: dict = {"pairs": len(rows), "recall": recall, "rows": rows, "table": {}}
    for mode in ("match",):
        po = np.array([r["orig"] for r in rows])
        t_all = float(np.quantile(po, 1 - recall))
        tab: dict = {"global_threshold": t_all, "groups": {}}
        for lo, hi in GROUPS:
            rs = [r for r in rows if lo <= r["len"] < hi]
            if len(rs) < 5:
                continue
            p = np.array([r["orig"] for r in rs])
            t_g = float(np.quantile(p, 1 - recall))
            ent: dict = {"n": len(rs), "orig_mean": float(p.mean()), "detected_global": float(np.mean(p >= t_all)), "group_threshold": t_g, "kinds": {}}
            for kind in KINDS:
                n = np.array([r[kind] for r in rs if kind in r])
                if len(n):
                    ent["kinds"][kind] = {"n": len(n), "global": float(np.mean(n >= max(t_all, 1e-6))), "group": float(np.mean(n >= max(t_g, 1e-6))), "mean": float(n.mean())}
            tab["groups"][f"{lo}-{hi - 1}"] = ent
        res["table"][mode] = tab
    return res


def show(res: dict) -> None:
    print(f"pairs {res['pairs']}; altered queries still reported at the threshold with {res['recall']:.0%} of the originals detected")
    for mode, tab in res["table"].items():
        print(f"[{mode}] global threshold {tab['global_threshold']:.3f}")
        for name, g in tab["groups"].items():
            cells = " | ".join(f"{k} {v['global']:.0%} ({v['group']:.0%})" for k, v in g["kinds"].items())
            print(f"  len {name:5s} n={g['n']:3d} originals detected {g['detected_global']:.0%} (mean {g['orig_mean']:.2f}) | {cells}   [global thr (per-group thr)]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("root")
    ap.add_argument("--pairs", type=int, default=480)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scales", type=float, nargs="+", default=None, help="inference scales of the predictor (default: 1.0)")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    torch.backends.cudnn.benchmark = True
    kw = {"scales": tuple(a.scales)} if a.scales else {}
    res = collect(a.ckpt, Path(a.root), a.pairs, a.seed, **kw)
    show(res)
    if a.out:
        Path(a.out).write_text(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
