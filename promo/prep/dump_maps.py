"""Dump the model's internal maps for a video window (for the architecture shots of the promo).

Runs in the yolo-ocr environment on CPU (no GPU needed: 5.6M parameters, a few hundred frames):

    python promo/prep/dump_maps.py --video SRC --ckpt runs/qts_s3/final.pt --query "Bill's Mun Rocket" \
        --start 141 --end 150 --out promo/work/maps/ksp_bill.npz

Per decoded frame (PTS from the container, never from the nominal rate) it stores:
  pts (N,)                      source timestamps, seconds
  match (N, H/4, W/4) uint8     sigmoid(match logit) * 255 at the network input size
  att (N, L, H/8, W/8) uint8    per-character alignment attention * 255 (the chain-check input)
  dets                          json list per frame: decoded quads (source pixels) and scores
The frame is shrunk to fit 1280x720 like ``qts.video --input-size auto``.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import av
import cv2
import numpy as np
import torch

from qts.infer import Predictor

log = logging.getLogger("dump_maps")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--ckpt", default="runs/qts_s3/final.pt")
    ap.add_argument("--query", required=True)
    ap.add_argument("--start", type=float, required=True)
    ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    pred = Predictor.from_checkpoint(a.ckpt, device="cpu")
    model = pred.model
    pts_l, match_l, att_l, dets_l = [], [], [], []
    t_start = time.time()
    with av.open(a.video) as c:
        st = c.streams.video[0]
        c.seek(int(max(0.0, a.start - 2.0) / st.time_base), stream=st, backward=True)
        for fr in c.decode(st):
            t = float(fr.pts * st.time_base)
            if t < a.start - 1e-4:
                continue
            if t > a.end:
                break
            img = fr.to_ndarray(format="rgb24")
            h0, w0 = img.shape[:2]
            s = min(1.0, 1280 / w0, 720 / h0)
            small = cv2.resize(img, (round(w0 * s), round(h0 * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
            with torch.inference_mode():
                feats = pred._backbone(small)
                qenc = pred._query_batch([a.query])
                o = model.match(feats, qenc)
            m = torch.sigmoid(o["match"][0, 0]).numpy()
            att = o["align"]["att8"][0]  # (L, h8*w8)
            h8, w8 = m.shape[0] // 2, m.shape[1] // 2
            att = att.view(att.shape[0], h8, w8).numpy()
            dets, _ = pred.predict(small, [a.query])
            pts_l.append(t)
            match_l.append((np.clip(m, 0, 1) * 255).astype(np.uint8))
            att_l.append((np.clip(att, 0, 1) * 255).astype(np.uint8))
            dets_l.append([{"quad": (d.quad / s).round(2).tolist(), "score": round(float(d.score), 4)} for d in dets[0]])
            if len(pts_l) % 30 == 0:
                log.info("t=%.2f frames=%d (%.1f s)", t, len(pts_l), time.time() - t_start)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, pts=np.array(pts_l), match=np.stack(match_l), att=np.stack(att_l),
                        dets=np.array(json.dumps(dets_l)), scale=np.array(s), query=np.array(a.query))
    log.info("wrote %s: %d frames, match %s, att %s", a.out, len(pts_l), match_l[0].shape, att_l[0].shape)


if __name__ == "__main__":
    main()
