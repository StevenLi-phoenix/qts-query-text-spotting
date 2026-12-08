"""Inference: frame + query strings -> quadrilaterals. Also the CLI that predicts a whole eval-set.

    python -m qts.infer --ckpt runs/qts_base/last.pt --root data/eval/synth_val --out /tmp/pred.jsonl

The backbone runs once per image; each query only pays for alignment + aggregator + decoding. Query
encodings are cached per string (they do not depend on the frame), so on a video they cost nothing after
the first frame. Prediction lines follow ``qts.io`` / ``qts.eval.predictions``: the first line of an image
carries the shared per-frame time, so the ``ms`` of an image's lines add up to the cost of the frame.

Multi-scale (``--scales 1.0,0.5``): the frame is also run resized by each extra scale (backbone once per scale, all
queries batched on top of it), the detections are mapped back to original pixels and merged per query by
``qts.model.decode.merge_scales`` (one box per instance, taken from the scale where its text height is in the network's
sweet spot, geometry averaged towards the scale with the most precise corners, scores made comparable across scales).
The default is a single scale (1.0) and then the result is exactly the plain single-pass output.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from qts.data.dataset import pad_to_multiple
from qts.data.glyphs import GlyphRenderer, clip_query, has_ink
from qts.io import detection_to_dict, read_index
from qts.model.config import ModelConfig
from qts.model.decode import DecodeConfig, MergeConfig, decode_batch, merge_scales
from qts.model.qts import QTSModel, build_model, load_weights
from qts.types import Detection

log = logging.getLogger(__name__)


def parse_scales(scales: str | Sequence[float]) -> tuple[float, ...]:
    """``"1.0,0.5"`` or a sequence -> sorted-descending unique positive scales (largest first)."""
    vals = [float(x) for x in (scales.split(",") if isinstance(scales, str) else scales) if str(x).strip() != ""]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"scales must be positive numbers, got {scales!r}")
    return tuple(sorted(dict.fromkeys(vals), reverse=True))


def resize_for_scale(image: np.ndarray, scale: float) -> tuple[np.ndarray, tuple[float, float]]:
    """Resize an (H, W, 3) image by ``scale``; returns the image and the exact (sx, sy) factors (new size / old size)
    so that ``x_orig = x_scaled / sx``. Scale 1.0 returns the input untouched."""
    if scale == 1.0:
        return image, (1.0, 1.0)
    h, w = image.shape[:2]
    nw, nh = max(int(round(w * scale)), 8), max(int(round(h * scale)), 8)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(image, (nw, nh), interpolation=interp), (nw / w, nh / h)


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
        scales: Sequence[float] = (1.0,),
        merge: MergeConfig | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        self.amp = amp and self.device.type == "cuda"
        self.decode_cfg = decode or DecodeConfig()
        self.renderer = renderer or GlyphRenderer()
        self.query_chunk = query_chunk
        self.scales = parse_scales(scales)
        self.merge_cfg = merge or MergeConfig()
        self.max_len = model.cfg.max_len
        self.query_cache_size = 4096
        self.decode_override: dict[str, DecodeConfig] = {}  # per query string (used by qts.verify for its window queries)
        self.match_sink: Callable[[Sequence[str], np.ndarray, float, float], None] | None = None  # (texts, logits (K,h,w), sx, sy)
        self._qcache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str = "cuda", use_ema: bool = True, **kw: Any) -> Predictor:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
        model = build_model(ModelConfig.from_dict(ckpt["model_cfg"]))
        key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
        load_weights(model, ckpt[key], f"{path} ({key})")  # older checkpoints lack the chain head: identity init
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
        qink = torch.zeros(1, len(texts), length, dtype=torch.bool)  # characters with ink (chain check skips spaces)
        qs = []
        for k, t in enumerate(texts):
            tk, q = self._qcache[t]
            tok[0, k, : len(t)] = tk
            qmask[0, k, : len(t)] = True
            qink[0, k, : len(t)] = torch.tensor([has_ink(c) for c in t])
            qs.append(q)
        return {"tok": tok, "q": torch.stack(qs)[None], "qmask": qmask, "qink": qink.to(self.device)}

    # ------------------------------------------------------------------ frames
    def _backbone(self, image: np.ndarray) -> dict[str, torch.Tensor]:
        x = torch.from_numpy(pad_to_multiple(image)).to(self.device, non_blocking=True)
        x = x.permute(2, 0, 1)[None]
        if self.device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
            return self.model.encode_image(x)

    def _decode(self, texts: Sequence[str], match: np.ndarray, geo: np.ndarray) -> list[list[Detection]]:
        """``decode_batch`` with ``decode_override`` (per query string); identical to it when nothing is overridden."""
        if not self.decode_override or not any(t in self.decode_override for t in texts):
            return decode_batch(match, geo, self.decode_cfg)
        out: list[list[Detection]] = [[] for _ in texts]
        cfgs = [self.decode_override.get(t, self.decode_cfg) for t in texts]
        for cfg in {id(c): c for c in cfgs}.values():
            sel = [k for k, c in enumerate(cfgs) if c is cfg]
            for k, d in zip(sel, decode_batch(match[sel], geo[sel], cfg)):
                out[k] = d
        return out

    @torch.inference_mode()
    def infer_scales(
        self, image: np.ndarray, queries: Sequence[str], scales: Sequence[float] | None = None
    ) -> tuple[list[list[list[Detection]]], dict[str, Any]]:
        """Raw (un-merged) detections per scale: ``out[scale_index][query_index]``, coordinates already mapped back
        to ``image``. The backbone runs once per scale, the queries are batched on top of it.

        timing (ms, summed over scales): ``backbone`` (resize + upload + image encoder), ``query_enc`` (only strings not
        seen before), ``query_head`` (alignment + aggregator), ``post`` (connected components + geometry),
        ``per_query`` (head + post share of every query), ``per_scale`` (backbone + head + post of each scale)."""
        scales = self.scales if scales is None else parse_scales(scales)
        texts = [clip_query(q, self.max_len) for q in queries]
        valid = [i for i, t in enumerate(texts) if len(t) > 0]
        out: list[list[list[Detection]]] = []
        per_query = [0.0] * len(texts)
        tm = {"backbone": 0.0, "query_enc": 0.0, "query_head": 0.0, "post": 0.0}
        per_scale: list[float] = []
        for s in scales:
            ts = time.perf_counter()
            img_s, (sx, sy) = resize_for_scale(image, s)
            feats = self._backbone(img_s)
            _sync(self.device)
            t1 = time.perf_counter()
            tm["backbone"] += (t1 - ts) * 1e3
            res: list[list[Detection]] = [[] for _ in texts]
            for c0 in range(0, len(valid), self.query_chunk):
                ids = valid[c0 : c0 + self.query_chunk]
                ta = time.perf_counter()
                qenc = self._query_batch([texts[i] for i in ids])
                _sync(self.device)
                tb = time.perf_counter()
                with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                    o = self.model.match(feats, qenc)
                match = o["match"][0].float().cpu().numpy()
                geo = o["geo"][0].float().cpu().numpy()
                tc = time.perf_counter()
                if self.match_sink is not None:  # raw match logits of this batch (qts.verify reads its window queries from them)
                    self.match_sink([texts[i] for i in ids], match, sx, sy)
                dets = self._decode([texts[i] for i in ids], match, geo)
                td = time.perf_counter()
                tm["query_enc"] += (tb - ta) * 1e3
                tm["query_head"] += (tc - tb) * 1e3
                tm["post"] += (td - tc) * 1e3
                for i, d in zip(ids, dets):
                    res[i] = [Detection(quad=(x.quad / np.array([sx, sy], np.float32)).astype(np.float32), score=x.score) for x in d]
                    per_query[i] += (td - tb) * 1e3 / len(ids)
            del feats
            per_scale.append((time.perf_counter() - ts) * 1e3)
            out.append(res)
        tm["per_query"] = per_query  # type: ignore[assignment]
        tm["per_scale"] = per_scale  # type: ignore[assignment]
        return out, tm

    def merge_raw(self, raw: list[list[list[Detection]]], scales: Sequence[float]) -> list[list[Detection]]:
        """Merge the output of ``infer_scales`` (``raw[scale_index][query_index]``) into one list per query."""
        if len(raw) == 1:  # single scale: nothing to merge, the detections are returned untouched
            return raw[0]
        return [merge_scales([(s, raw[j][i]) for j, s in enumerate(scales)], self.merge_cfg) for i in range(len(raw[0]))]

    def predict(
        self, image: np.ndarray, queries: Sequence[str], scales: Sequence[float] | None = None
    ) -> tuple[list[list[Detection]], dict[str, Any]]:
        """``image`` (H, W, 3) uint8 RGB. Returns detections per query (same order, coordinates in ``image``) and a
        timing dict (ms). With several scales the per-scale detections are merged (``qts.model.decode.merge_scales``).

        timing: ``image`` (resize + upload + backbone, once per scale), ``query_enc`` (only for strings not seen
        before), ``per_query`` (alignment + aggregator + decoding, one entry per query, summed over scales)."""
        scales = self.scales if scales is None else parse_scales(scales)
        raw, tm = self.infer_scales(image, queries, scales)
        t0 = time.perf_counter()
        results = self.merge_raw(raw, scales)
        t_merge = (time.perf_counter() - t0) * 1e3
        pq = [v + t_merge / max(len(queries), 1) for v in tm["per_query"]]
        log.debug("predict scales=%s: %s, merge %.2f ms", scales, ", ".join(f"{k}={v:.1f}" for k, v in tm.items() if isinstance(v, float)), t_merge)
        return results, {"image": tm["backbone"], "query_enc": tm["query_enc"], "per_query": pq, "per_scale": tm["per_scale"], "merge": t_merge}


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
    ap.add_argument("--scales", default="1.0", help="comma-separated input scales, e.g. 1.0,0.5 (detections of all scales are merged)")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--no-ema", action="store_true", help="use the raw weights instead of the EMA")
    ap.add_argument("--bin-thr", type=float, default=DecodeConfig.bin_thr)
    ap.add_argument("--min-score", type=float, default=DecodeConfig.min_score)
    ap.add_argument("--limit", type=int, default=None, help="only the first N images")
    ap.add_argument("--quick-eval", action="store_true", help="print the built-in quick metrics afterwards")
    ap.add_argument("--verify", default="off", choices=["off", "chunks"], help="chunks: re-score long queries with short overlapping sub-queries (qts.verify)")
    ap.add_argument("--verify-opts", default="", help="qts.verify.VerifyConfig overrides, e.g. 'lens=4,6;stride=2;fuse=min'")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    decode = DecodeConfig(bin_thr=a.bin_thr, min_score=a.min_score)
    torch.backends.cudnn.benchmark = True
    pred = Predictor.from_checkpoint(a.ckpt, device=a.device, use_ema=not a.no_ema, amp=not a.no_amp, decode=decode, scales=a.scales)
    runner: Any = pred
    vcfg = None
    if a.verify == "chunks":
        from qts.verify import ChunkVerifier, VerifyConfig

        vcfg = VerifyConfig.from_opts(a.verify_opts)
        runner = ChunkVerifier(pred, vcfg)
        log.info("chunk verification on: %s", vcfg)
    summary = run_evalset(runner, a.root, a.out, a.limit)
    info = {"summary": summary, "decode": asdict(decode), "scales": list(pred.scales), "merge": asdict(pred.merge_cfg)}
    if vcfg is not None:
        info["verify"] = asdict(vcfg)
    Path(str(a.out) + ".timing.json").write_text(json.dumps(info, indent=1) + "\n")
    if a.quick_eval:
        from qts.model.quickeval import quick_eval

        log.info("quick eval: %s", json.dumps(quick_eval(Path(a.root), Path(a.out)), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
