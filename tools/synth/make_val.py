"""Write the fixed synthetic validation set (heldout fonts + heldout backgrounds, fixed seeds).

Output is the shared eval-set format of ``qts.io`` (``<out>/index.jsonl`` + ``<out>/frames/``).
Frames come in short clips (``--T`` frames each, same ``clip`` id, ``frame`` = index in the clip) so
tracking metrics can be computed; every frame of a clip carries the *same* query strings (sampled
on the clip's first frame, ground truth recomputed per frame), each EvalItem has the full
``label`` transcription.

Usage:
    python tools/synth/make_val.py --out data/val/synth_heldout            # 2000 frames, 8 workers
    python tools/synth/make_val.py --out /tmp/x --n 40 --workers 4 --fmt png

Deterministic: clip i uses seed ``--seed + i`` regardless of the worker count.
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing as mp
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from qts.io import EvalItem, write_index
from qts.synth import SynthConfig, SynthGenerator, query_target, sample_queries
from qts.synth.queries import LabelIndex

log = logging.getLogger("make_val")
_GEN: SynthGenerator | None = None


def _work(args: tuple[int, int, int, int, str, str, str]) -> list[dict]:
    global _GEN
    clip_idx, seed, T, k, split, out, fmt = args
    if _GEN is None:
        _GEN = SynthGenerator(SynthConfig(), split=split)
    rng = np.random.default_rng(seed)
    clip = _GEN.generate(rng, T=T)
    qrng = np.random.default_rng(seed + 7_000_000)
    q0 = sample_queries(clip.labels[0], qrng, k)
    items: list[dict] = []
    clip_id = f"synth_{clip_idx:05d}"
    for f in range(T):
        rel = f"frames/{clip_id}_{f}.{fmt}"
        path = Path(out) / rel
        bgr = cv2.cvtColor(clip.frames[f], cv2.COLOR_RGB2BGR)
        if fmt == "png":
            cv2.imwrite(str(path), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 3])
        else:
            cv2.imwrite(str(path), bgr, [cv2.IMWRITE_JPEG_QUALITY, 97])
        idx = LabelIndex(clip.labels[f])
        qs = q0 if f == 0 else [query_target(q.text, clip.labels[f], neg_kind=q.neg_kind, index=idx) for q in q0]
        meta = {
            "seed": seed,
            "split": split,
            "codec": clip.meta.get("codec"),
            "kinds": clip.meta.get("kinds"),
            "bg": clip.meta.get("bg"),
            "stride": clip.meta.get("stride"),
        }
        it = EvalItem(image=rel, queries=qs, clip=clip_id, frame=f, label=clip.labels[f], meta=meta)
        items.append(it.to_dict())
    return items


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=2000, help="number of frames")
    ap.add_argument("--T", type=int, default=4, help="frames per clip")
    ap.add_argument("--k", type=int, default=8, help="queries per frame")
    ap.add_argument("--seed", type=int, default=20_261_208)
    ap.add_argument("--split", default="heldout", choices=["heldout", "train"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--fmt", default="png", choices=["png", "jpg"])
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    (a.out / "frames").mkdir(parents=True, exist_ok=True)
    n_clips = (a.n + a.T - 1) // a.T
    jobs = [(i, a.seed + i, a.T, a.k, a.split, str(a.out), a.fmt) for i in range(n_clips)]
    t0 = time.perf_counter()
    results: list[list[dict]] = []
    if a.workers <= 1:
        for j in jobs:
            results.append(_work(j))
    else:
        with mp.get_context("spawn").Pool(a.workers) as pool:
            for i, r in enumerate(pool.imap(_work, jobs, chunksize=4)):
                results.append(r)
                if (i + 1) % 50 == 0:
                    log.info("%d/%d clips (%.1f clips/s)", i + 1, n_clips, (i + 1) / (time.perf_counter() - t0))
    items = [EvalItem.from_dict(d) for r in results for d in r][: a.n]
    write_index(a.out, items)
    n_q = sum(len(it.queries) for it in items)
    n_pos = sum(q.present for it in items for q in it.queries)
    stats = {
        "frames": len(items),
        "clips": n_clips,
        "queries": n_q,
        "positive_queries": n_pos,
        "instances": sum(len(it.label.instances) for it in items if it.label),
        "seed": a.seed,
        "split": a.split,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (a.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    log.info("done: %s", stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
