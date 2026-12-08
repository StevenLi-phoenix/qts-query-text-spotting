"""Inference: frame + query strings -> quadrilaterals. Also the CLI that predicts a whole eval-set.

    python -m qts.infer --ckpt runs/qts_base/last.pt --root data/eval/synth_val --out /tmp/pred.jsonl

The backbone runs once per image; each query only pays for alignment + aggregator + decoding. Query
encodings are cached per string (they do not depend on the frame), so on a video they cost nothing after
the first frame. Prediction lines follow ``qts.io`` / ``qts.eval.predictions``: the first line of an image
carries the shared per-frame time, so the ``ms`` of an image's lines add up to the cost of the frame.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from qts.data.dataset import pad_to_multiple
from qts.data.glyphs import GlyphRenderer, clip_query
from qts.io import detection_to_dict, read_index
from qts.model.config import ModelConfig
from qts.model.decode import DecodeConfig, decode_batch
from qts.model.qts import QTSModel, build_model
from qts.types import Detection

log = logging.getLogger(__name__)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Predictor:
    def __init__(
        self,
        model: QTSModel,
        device: str | torch.device = "cuda",
        amp: bool = True,
        decode: DecodeConfig | None = None,
        renderer: GlyphRenderer | None = None,
        query_chunk: int = 16,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        self.amp = amp and self.device.type == "cuda"
        self.decode_cfg = decode or DecodeConfig()
        self.renderer = renderer or GlyphRenderer()
        self.query_chunk = query_chunk
        self.max_len = model.cfg.max_len
        self.query_cache_size = 4096
        self._qcache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cuda", use_ema: bool = True, **kw: Any) -> Predictor:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = build_model(ModelConfig.from_dict(ckpt["model_cfg"]))
        key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
        model.load_state_dict(ckpt[key])
        pred = cls(model, device=device, **kw)
        fp = ckpt.get("glyph_fingerprint")
        if fp and fp != pred.renderer.fingerprint():
            log.warning("glyph font stack differs from training (%s vs %s): query glyphs may not match", pred.renderer.fingerprint(), fp)
        log.info("loaded %s weights from %s (step %s)", key, path, ckpt.get("step"))
        return pred

    # ------------------------------------------------------------------ queries
    @torch.inference_mode()
    def _encode_new(self, texts: Sequence[str]) -> None:
        chars = sorted({c for t in texts for c in t})
        lut = {c: i for i, c in enumerate(chars)}
        glyphs = torch.from_numpy(self.renderer.render_many(chars))[:, None].to(self.device)
        length = max(len(t) for t in texts)
        qidx = torch.zeros(1, len(texts), length, dtype=torch.long)
        qmask = torch.zeros(1, len(texts), length, dtype=torch.bool)
        for k, t in enumerate(texts):
            qidx[0, k, : len(t)] = torch.tensor([lut[c] for c in t])
            qmask[0, k, : len(t)] = True
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            emb = self.model.embed_glyphs(glyphs)
            enc = self.model.encode_queries(emb, qidx.to(self.device), qmask.to(self.device))
        for k, t in enumerate(texts):
            self._qcache[t] = (enc["tok"][0, k, : len(t)].float(), enc["q"][0, k].float())

    def _query_batch(self, texts: Sequence[str]) -> dict[str, torch.Tensor]:
        new = [t for t in dict.fromkeys(texts) if t not in self._qcache]
        if new:
            if len(self._qcache) + len(new) > self.query_cache_size:  # many distinct strings (eval sets): start over
                log.debug("query cache full (%d entries), cleared", len(self._qcache))
                self._qcache.clear()
                new = list(dict.fromkeys(texts))
            self._encode_new(new)
        length = max(len(t) for t in texts)
        d = self._qcache[texts[0]][0].shape[-1]
        tok = torch.zeros(1, len(texts), length, d, device=self.device)
        qmask = torch.zeros(1, len(texts), length, dtype=torch.bool, device=self.device)
        qs = []
        for k, t in enumerate(texts):
            tk, q = self._qcache[t]
            tok[0, k, : len(t)] = tk
            qmask[0, k, : len(t)] = True
            qs.append(q)
        return {"tok": tok, "q": torch.stack(qs)[None], "qmask": qmask}

    # ------------------------------------------------------------------ frames
    @torch.inference_mode()
    def predict(self, image: np.ndarray, queries: Sequence[str]) -> tuple[list[list[Detection]], dict[str, Any]]:
        """``image`` (H, W, 3) uint8 RGB. Returns detections per query (same order) and a timing dict (ms).

        timing: ``image`` (upload + backbone, once), ``query_enc`` (only for strings not seen before),
        ``per_query`` (alignment + aggregator + decoding, one entry per query).
        """
        texts = [clip_query(q, self.max_len) for q in queries]
        t0 = time.perf_counter()
        x = torch.from_numpy(pad_to_multiple(image)).to(self.device, non_blocking=True)
        x = x.permute(2, 0, 1)[None]
        if self.device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            feats = self.model.encode_image(x)
        _sync(self.device)
        t1 = time.perf_counter()
        results: list[list[Detection]] = [[] for _ in texts]
        per_query = [0.0] * len(texts)
        t_qenc = 0.0
        valid = [i for i, t in enumerate(texts) if len(t) > 0]
        for c0 in range(0, len(valid), self.query_chunk):
            ids = valid[c0 : c0 + self.query_chunk]
            ta = time.perf_counter()
            qenc = self._query_batch([texts[i] for i in ids])
            _sync(self.device)
            tb = time.perf_counter()
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                out = self.model.match(feats, qenc)
            match = out["match"][0].float().cpu().numpy()
            geo = out["geo"][0].float().cpu().numpy()
            dets = decode_batch(match, geo, self.decode_cfg)
            tc = time.perf_counter()
            t_qenc += (tb - ta) * 1e3
            for i, d in zip(ids, dets):
                results[i] = d
                per_query[i] = (tc - tb) * 1e3 / len(ids)
        return results, {"image": (t1 - t0) * 1e3, "query_enc": t_qenc, "per_query": per_query}


def run_evalset(predictor: Predictor, root: str | Path, out_path: str | Path, limit: int | None = None) -> dict[str, float]:
    """Predict every (image, query) of an eval-set directory and write the prediction JSONL."""
    root, out_path = Path(root), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_img: list[float] = []
    t_q: list[float] = []
    t_frame: list[float] = []
    n_lines = 0
    with out_path.open("w", encoding="utf-8") as f:
        for n, item in enumerate(read_index(root)):
            if limit is not None and n >= limit:
                break
            bgr = cv2.imread(str(root / item.image), cv2.IMREAD_COLOR)
            if bgr is None:
                log.error("cannot read %s, skipped", root / item.image)
                continue
            texts = list(dict.fromkeys(q.text for q in item.queries))
            dets, tm = predictor.predict(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), texts)
            shared = tm["image"] + tm["query_enc"]
            for i, (text, d) in enumerate(zip(texts, dets)):
                ms = tm["per_query"][i] + (shared if i == 0 else 0.0)
                line = {"image": item.image, "query": text, "dets": [detection_to_dict(x) for x in d], "ms": round(ms, 3)}
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
                n_lines += 1
            t_img.append(tm["image"])
            t_q += tm["per_query"]
            t_frame.append(shared + sum(tm["per_query"]))
    summary = {
        "frames": float(len(t_img)),
        "lines": float(n_lines),
        "ms_image_mean": float(np.mean(t_img)) if t_img else float("nan"),
        "ms_per_query_mean": float(np.mean(t_q)) if t_q else float("nan"),
        "ms_frame_mean": float(np.mean(t_frame)) if t_frame else float("nan"),
        "ms_frame_p95": float(np.percentile(t_frame, 95)) if t_frame else float("nan"),
    }
    log.info("predicted %s -> %s: %s", root, out_path, ", ".join(f"{k}={v:.2f}" for k, v in summary.items()))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", required=True, help="eval-set directory (index.jsonl + frames/)")
    ap.add_argument("--out", required=True, help="prediction JSONL to write")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-ema", action="store_true", help="use the raw weights instead of the EMA")
    ap.add_argument("--bin-thr", type=float, default=DecodeConfig.bin_thr)
    ap.add_argument("--min-score", type=float, default=DecodeConfig.min_score)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    ap.add_argument("--quick-eval", action="store_true", help="print the built-in quick metrics afterwards")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    decode = DecodeConfig(bin_thr=a.bin_thr, min_score=a.min_score)
    torch.backends.cudnn.benchmark = True
    pred = Predictor.from_checkpoint(a.ckpt, device=a.device, use_ema=not a.no_ema, amp=not a.no_amp, decode=decode)
    summary = run_evalset(pred, a.root, a.out, a.limit)
    Path(str(a.out) + ".timing.json").write_text(json.dumps({"summary": summary, "decode": asdict(decode)}, indent=1) + "\n")
    if a.quick_eval:
        from qts.model.quickeval import quick_eval

        log.info("quick eval: %s", json.dumps(quick_eval(Path(a.root), Path(a.out)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
