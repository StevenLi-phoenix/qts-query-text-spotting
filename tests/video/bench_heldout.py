"""Tracker on the real synthetic held-out set: GT spans + injected noise -> qts.track -> `qts.eval score`.

    python tests/video/bench_heldout.py [--root data/val/synth_heldout] [--sigma 0.06] [--miss 0.15] [--fp 0.2] [--limit 2000]

Each clip has 4 frames; every positive span becomes a detection with corner jitter, is dropped with probability
``--miss`` (independent per frame) and false positives are added to the queried frames. Prints the scorer's IDF1 /
jitter / recall before (raw noisy detections, no track ids) and after tracking (+post-processing).
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path

import numpy as np

from qts.eval.metrics import ScoreConfig, score
from qts.io import read_index
from qts.track import PostConfig, TrackerConfig, track_file
from qts.types import Detection
from qts.io import detection_to_dict


def make_noisy(root: Path, out: Path, sigma: float, miss: float, fp: float, limit: int, seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    n = 0
    with out.open("w") as f:
        for k, it in enumerate(read_index(root)):
            if k >= limit:
                break
            for q in it.queries:
                dets = []
                for s in q.spans:
                    if rng.random() < miss:
                        continue
                    quad = np.asarray(s.quad, np.float32)
                    h = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))
                    dets.append(Detection(quad + rng.normal(0, sigma * max(h, 4), quad.shape).astype(np.float32), float(rng.uniform(0.6, 0.98))))
                if rng.random() < fp and q.spans:  # a duplicate-ish stray box elsewhere on the frame
                    c = rng.uniform([50, 50], [1200, 650])
                    w, h = rng.uniform(30, 200), rng.uniform(10, 40)
                    dets.append(Detection(np.array([c, c + [w, 0], c + [w, h], c + [0, h]], np.float32), float(rng.uniform(0.15, 0.55))))
                f.write(json.dumps({"image": it.image, "query": q.text, "dets": [detection_to_dict(d) for d in dets]}, ensure_ascii=False) + "\n")
                n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/val/synth_heldout")
    ap.add_argument("--sigma", type=float, default=0.06)
    ap.add_argument("--miss", type=float, default=0.15)
    ap.add_argument("--fp", type=float, default=0.2)
    ap.add_argument("--limit", type=int, default=2000)
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    root = Path(a.root)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw = td / "raw.jsonl"
        n = make_noisy(root, raw, a.sigma, a.miss, a.fp, a.limit)
        trk = td / "tracked.jsonl"
        track_file(raw, trk, root, TrackerConfig(), None)
        post = td / "post.jsonl"
        track_file(raw, post, root, TrackerConfig(), PostConfig())
        cfg = ScoreConfig(iou_thrs=(0.5,), tau=0.3)
        print(f"{n} prediction lines; noise sigma={a.sigma}h miss={a.miss} fp={a.fp}")
        print(f"{'variant':22s}{'IDF1':>8s}{'IDsw':>7s}{'jitter':>9s}{'recall':>8s}{'precision':>10s}")
        for name, p in (("raw (no ids)", raw), ("tracker only", trk), ("tracker + post", post)):
            rep = score(root, p, cfg)
            op = rep["ops"]["fixed"]
            tr = op["tracking"]
            inst = op["instance"]["iou50"] if "instance" in op else {}
            print(f"{name:22s}{tr['idf1'] if tr['idf1'] is not None else float('nan'):8.3f}{tr['idsw']:7d}{(tr['jitter']['mean'] or float('nan')):9.4f}{inst.get('recall', float('nan')):8.3f}{inst.get('precision', float('nan')):10.3f}")


if __name__ == "__main__":
    main()
