"""Speed / memory report on real batches from the data pipeline (stub generator by default).

    python tests/model/bench_speed.py [--real-synth] [--batch 16] [--queries 6] [section.key=value ...]

Training: one AMP step at batch 16 x 6 queries x 640x640 crops, split into forward / loss / backward /
optimizer + EMA. Inference: 1280x720 frame, 1 / 4 / 16 queries, split into backbone / per-query / decode.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from qts.data.dataset import make_loader, to_device
from qts.infer import Predictor
from qts.model.loss import QTSLoss
from qts.model.qts import build_model
from qts.train import ModelEMA, load_config, make_optimizer

log = logging.getLogger("bench_speed")


def _t(fn, n: int = 10, warm: int = 3) -> float:
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n * 1e3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real-synth", action="store_true", help="use qts.synth instead of the stub generator")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--queries", type=int, default=6)
    ap.add_argument("--batches", type=int, default=4, help="distinct batches cycled through")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--out", default="/tmp/yolo-ocr-model/bench_speed.json")
    ap.add_argument("overrides", nargs="*")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(None, a.overrides)
    cfg.data.enc.num_queries = a.queries
    if not a.real_synth:
        cfg.data.generator = f"{HERE / 'stub_synth.py'}:StubGenerator"
        cfg.data.query_sampler = f"{HERE / 'stub_synth.py'}:sample_queries"
    cfg.data.num_workers = 8
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    model = build_model(cfg.model).to(dev).to(memory_format=torch.channels_last)
    counts = model.param_groups()
    crit = QTSLoss(cfg.loss)
    opt = make_optimizer(model, 1e-4, 0.05)
    scaler = torch.amp.GradScaler()
    ema = ModelEMA(model, 0.9995, 2000)
    t0 = time.perf_counter()
    loader = make_loader(cfg.data, a.batch, a.batch * a.batches)
    batches = []
    for b in loader:
        b.pop("timing")
        batches.append(to_device(b, dev))
    t_load = time.perf_counter() - t0
    qlens = torch.cat([b["qmask"].sum(-1).flatten() for b in batches]).float()
    toks = torch.cat([b["qmask"].sum((1, 2)) for b in batches]).float()
    log.info("%d batches in %.1f s; query length mean %.1f max %d; tokens per image mean %.0f max %d; glyphs/batch %s",
             len(batches), t_load, qlens.mean(), int(qlens.max()), toks.mean(), int(toks.max()), [b["glyphs"].shape[0] for b in batches])
    state = {"i": 0, "out": None, "loss": None}

    def nxt() -> dict:
        state["i"] += 1
        return batches[state["i"] % len(batches)]

    def fwd(b: dict) -> dict:
        with torch.autocast("cuda", dtype=torch.float16):
            return model(b["image"].permute(0, 3, 1, 2), b["glyphs"][:, None], b["qidx"], b["qmask"])

    def full() -> None:
        b = nxt()
        with torch.autocast("cuda", dtype=torch.float16):
            out = fwd(b)
            loss, _ = crit(out, b, model)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)

    torch.cuda.reset_peak_memory_stats()
    step_ms = _t(full, a.steps, 6)
    mem = torch.cuda.max_memory_allocated() / 2**30
    # split (each part timed with its own synchronisation, so the parts add up to a bit more than the step)
    parts: dict[str, float] = {}
    b0 = batches[0]
    with torch.autocast("cuda", dtype=torch.float16):
        img = b0["image"].permute(0, 3, 1, 2)
        with torch.no_grad():
            parts["fwd_backbone"] = _t(lambda: model.encode_image(img))
            feats = model.encode_image(img)
            parts["fwd_glyph_query_enc"] = _t(lambda: model.encode_queries(model.embed_glyphs(b0["glyphs"][:, None]), b0["qidx"], b0["qmask"]))
            qenc = model.encode_queries(model.embed_glyphs(b0["glyphs"][:, None]), b0["qidx"], b0["qmask"])
            parts["fwd_aligner"] = _t(lambda: model.aligner(feats["p"], qenc["tok"], qenc["qmask"]))
            parts["fwd_match_total"] = _t(lambda: model.match(feats, qenc))
            out = fwd(b0)
            parts["loss_only"] = _t(lambda: crit(out, b0, model))
    parts["fwd_total"] = _t(lambda: fwd(b0))

    def fwd_loss_bwd() -> None:
        with torch.autocast("cuda", dtype=torch.float16):
            loss, _ = crit(fwd(b0), b0, model)
        model.zero_grad(set_to_none=True)
        loss.backward()

    parts["fwd_loss_bwd"] = _t(fwd_loss_bwd)
    train = {"step_ms": step_ms, "it_per_s": 1e3 / step_ms, "peak_mem_gb": mem, **parts}
    log.info("TRAIN batch %d x %d queries: %.1f ms/step = %.2f it/s, peak memory %.2f GB", a.batch, a.queries, step_ms, 1e3 / step_ms, mem)
    log.info("  parts (ms): %s", ", ".join(f"{k} {v:.1f}" for k, v in parts.items()))

    # ---- inference -------------------------------------------------------------------------------
    # fresh weights: the match prior keeps the map empty, as on a frame without the query; decoding cost
    # with real components is measured separately below
    pred = Predictor(build_model(cfg.model), device="cuda", amp=True)
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    texts = ["大汉奸陈睿开拍 现招募大汉三名", "Bill's Mun Rocket", "ultimate weapon", "击杀"] + [f"玩家名字{i:02d}号" for i in range(12)]
    infer: dict[str, float] = {}
    for kq in (1, 4, 16):
        qs = texts[:kq]
        for _ in range(8):
            pred.predict(frame, qs)
        tm = [pred.predict(frame, qs)[1] for _ in range(40)]
        img_ms = float(np.median([t["image"] for t in tm]))
        q_ms = float(np.median([sum(t["per_query"]) for t in tm]))
        infer[f"k{kq}_image_ms"] = img_ms
        infer[f"k{kq}_queries_ms"] = q_ms
        infer[f"k{kq}_total_ms"] = img_ms + q_ms
        log.info("INFER 1280x720, %2d queries: backbone %.2f ms + queries (align+aggregate+transfer+decode) %.2f ms = %.2f ms",
                 kq, img_ms, q_ms, img_ms + q_ms)
    # decoding alone on a map with 6 text-line-sized components
    from qts.model.decode import decode_query

    prob = np.zeros((184, 320), np.float32)
    for i in range(6):
        prob[20 + 25 * i : 22 + 25 * i, 40 : 40 + 20 * (i + 1)] = 0.9
    geo = np.random.default_rng(0).normal(0, 1, (12, 184, 320)).astype(np.float32)
    t0 = time.perf_counter()
    for _ in range(200):
        decode_query(prob, geo)
    infer["decode_6_components_ms"] = (time.perf_counter() - t0) / 200 * 1e3
    log.info("decode alone, 6 components on a 320x184 map: %.3f ms", infer["decode_6_components_ms"])
    report = {"params": counts, "train": train, "infer": infer, "batch": a.batch, "queries": a.queries}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")
    log.info("report written to %s", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
