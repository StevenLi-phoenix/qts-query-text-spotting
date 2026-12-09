"""Export a training checkpoint as ONE fp16 Core ML graph per (query shape, input size) + a reference for the Mac check.

Run on n8, CPU only (the GPU belongs to training), from the repo root:

    OMP_NUM_THREADS=4 .venv-coreml/bin/python tools/bench_mac/export_single.py --ckpt runs/qts_s3/eval_0160000.pt \
        --query "大汉奸陈睿开拍 现招募大汉三名" --frame data/eval/case_p2_tneg/frames/f006028.png \
        --query "Bill's Mun Rocket" --frame data/eval/ksp_subs/frames/ksp_a/004316.png \
        --sizes 1280x736,1120x640,960x544 --out runs/bench_m4/single_160000/export

``--query`` (repeat) fixes the graph's query shape (length, which characters are spaces / padding) and gives real
``tok`` / ``q``; ``--frame`` (repeat, paired with ``--query`` by position) is the real frame for the reference.
``--length N [--spaces 3,7]`` builds a query of N placeholder characters instead (shape only; no frame needed).
Weights are the EMA ones unless ``--no-ema``. Query encoding follows ``qts.infer.Predictor``.

Writes ``<out>/<tag>_<W>x<H>.mlpackage`` for every query and size, ``<out>/<tag>_<W>x<H>.ref.npz`` (the uint8 frame fed
to the graph, ``tok`` / ``q`` / ``qink``, and PyTorch's fp32 output on that input) for the sizes in ``--ref-sizes``
(default: the first size), and ``<out>/manifest.json``. ``bench_single_mac.py`` consumes that directory on the Mac,
``compare_single.py`` decodes boxes from both sides afterwards.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import coremltools as ct  # noqa: E402
from common import export_patches  # noqa: E402  (also puts <repo>/src on sys.path)
from export import convert, dir_mb, spec_io  # noqa: E402

from qts.data.glyphs import has_ink  # noqa: E402
from qts.infer import Predictor  # noqa: E402
from qts.model.config import ModelConfig  # noqa: E402
from qts.model.export import SingleQueryGraph  # noqa: E402
from qts.model.qts import QTSModel, build_model, load_weights  # noqa: E402

log = logging.getLogger("bench_mac.export_single")
PLACEHOLDER_CHARS = "玩家名字测试一二三四五六七八九十ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"


def parse_sizes(text: str) -> list[tuple[int, int]]:
    """``"1280x736,960x544"`` -> [(W, H), ...]; both sides multiples of 32."""
    out = []
    for item in text.split(","):
        w, h = (int(v) for v in item.lower().split("x"))
        if w % 32 or h % 32:
            raise ValueError(f"size {item} is not a multiple of 32")
        out.append((w, h))
    return out


def load_model(path: Path, use_ema: bool) -> tuple[QTSModel, dict, str]:
    """Checkpoint -> eval-mode model with export-friendly attention (plain matmul/softmax, same maths)."""
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["model_cfg"])
    cfg.use_sdpa = False
    model = build_model(cfg)
    key = "ema" if use_ema and ckpt.get("ema") is not None else "model"
    load_weights(model, ckpt[key], f"{path} ({key})")
    log.info("checkpoint %s: step %s, weights '%s'", path, ckpt.get("step"), key)
    return model.eval(), ckpt, key


def placeholder_query(length: int, spaces: list[int]) -> str:
    chars = [PLACEHOLDER_CHARS[i % len(PLACEHOLDER_CHARS)] for i in range(length)]
    for i in spaces:
        chars[i] = " "
    return "".join(chars)


def prepare_frame(path: Path, w: int, h: int) -> tuple[np.ndarray, float]:
    """Frame -> (H, W, 3) uint8 RGB the way ``Predictor`` feeds it: shrink to fit the network size (if bigger or of
    another size), zero-pad bottom/right. Returns the image and the scale factor applied to the frame."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    scale = min(w / rgb.shape[1], h / rgb.shape[0])
    if abs(scale - 1.0) > 1e-9:
        nw, nh = min(w, round(rgb.shape[1] * scale)), min(h, round(rgb.shape[0] * scale))
        rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(rgb, 0, h - rgb.shape[0], 0, w - rgb.shape[1], cv2.BORDER_CONSTANT, value=(0, 0, 0)), scale


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--no-ema", action="store_true", help="use the raw weights instead of the EMA")
    ap.add_argument("--query", action="append", default=[], help="query string (repeat)")
    ap.add_argument("--frame", action="append", default=[], help="reference frame for the query at the same position (repeat)")
    ap.add_argument("--length", type=int, default=0, help="placeholder query of this many characters (shape only)")
    ap.add_argument("--spaces", default="", help="with --length: comma-separated positions that are spaces")
    ap.add_argument("--sizes", default="1280x736", help="comma-separated WxH list (multiples of 32)")
    ap.add_argument("--ref-sizes", default="", help="sizes that get a reference file (default: the first size)")
    ap.add_argument("--out", type=Path, default=None, help="default runs/bench_m4/single_<step>/export")
    args = ap.parse_args()
    if not args.query and not args.length:
        ap.error("give --query (repeatable) or --length")

    torch.set_num_threads(4)
    sizes = parse_sizes(args.sizes)
    ref_sizes = parse_sizes(args.ref_sizes) if args.ref_sizes else sizes[:1]
    model, ckpt, key = load_model(args.ckpt, not args.no_ema)
    step = ckpt.get("step")
    out: Path = args.out or (HERE.parents[1] / "runs" / "bench_m4" / f"single_{step}" / "export")
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / "export.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(fh)
    log.info("torch %s, coremltools %s, ckpt %s step %s (%s weights), sizes %s, out %s",
             torch.__version__, ct.__version__, args.ckpt, step, key, sizes, out)

    pred = Predictor(model, device="cpu")  # query encoding exactly as in inference
    fp = ckpt.get("glyph_fingerprint")
    if fp and fp != pred.renderer.fingerprint():
        log.warning("glyph font stack differs from training (%s vs %s)", pred.renderer.fingerprint(), fp)

    jobs: list[dict] = []
    for i, text in enumerate(args.query):
        jobs.append({"text": text, "frame": Path(args.frame[i]) if i < len(args.frame) and args.frame[i] else None})
    if args.length:
        spaces = [int(v) for v in args.spaces.split(",") if v.strip()]
        jobs.append({"text": placeholder_query(args.length, spaces), "frame": None, "placeholder": True})

    manifest: list[dict] = []
    for qi, job in enumerate(jobs):
        text = job["text"]
        with torch.inference_mode():
            enc = pred._query_batch([text])
        tok, q = enc["tok"][0:1, 0:1].clone(), enc["q"][0:1, 0:1].reshape(1, 1, -1).clone()
        qmask, qink = enc["qmask"][0, 0].clone(), enc["qink"][0, 0].clone()
        length = int(tok.shape[2])
        assert bool(qmask.all()) and length == len(text)
        spaces = [i for i, c in enumerate(text) if not has_ink(c)]
        tag = f"q{qi}_L{length}"
        log.info("query %d %r: length %d, spaces at %s, tag %s", qi, text, length, spaces, tag)
        graph = SingleQueryGraph(model, length, qmask, qink).eval()
        for (w, h) in sizes:
            name = f"{tag}_{w}x{h}"
            rec: dict = {"name": name, "file": f"{name}.mlpackage", "tag": tag, "query": text, "length": length, "spaces": spaces,
                         "size": [w, h], "ref": None, "frame": str(job["frame"]) if job["frame"] else None}
            t0 = time.time()
            try:
                if job["frame"] is not None:
                    img_u8, scale = prepare_frame(job["frame"], w, h)
                else:
                    img_u8, scale = (np.random.default_rng(0).integers(0, 256, (h, w, 3))).astype(np.uint8), 1.0
                image = torch.from_numpy(img_u8).permute(2, 0, 1)[None].float().contiguous()
                example = (image, tok, q)
                with torch.no_grad():  # original ops, fp32: the truth the Mac output is compared with
                    ref = graph(*example)
                    if (w, h) in ref_sizes:  # the graph is the same function as encode_image + match
                        feats = model.encode_image(image / 255.0)
                        o = model.match(feats, {"tok": tok, "q": q, "qmask": qmask.view(1, 1, -1), "qink": qink.view(1, 1, -1)})
                        full = torch.cat([o["match"][:, 0, None], o["geo"][:, 0]], 1)
                        rec["graph_vs_model_max_abs"] = float((ref - full).abs().max())
                        log.info("%s: graph vs encode_image+match max|diff| %.3g (ref max %.1f)", name, rec["graph_vs_model_max_abs"], float(full.abs().max()))
                path = out / rec["file"]
                with export_patches():
                    _, rec["trace_rel_diff"] = convert(graph, example, ["image", "tok", "q"], ["out"], path)
                rec["inputs"], rec["outputs"] = spec_io(path)
                rec["size_mb"] = round(dir_mb(path), 2)
                if (w, h) in ref_sizes:
                    rp = out / f"{name}.ref.npz"
                    np.savez_compressed(rp, img=img_u8.transpose(2, 0, 1), tok=tok.numpy(), q=q.numpy(), qink=qink.numpy(),
                                        out=ref.numpy().astype(np.float32), query=np.array(text), scale=np.float32(scale))
                    rec["ref"] = rp.name
                rec["status"] = "ok"
            except Exception as e:
                rec["status"] = "failed"
                rec["error"] = f"{type(e).__name__}: {e}"[:600]
                log.error("FAILED %s\n%s", name, traceback.format_exc())
                if (out / rec["file"]).exists():
                    shutil.rmtree(out / rec["file"])
            rec["export_seconds"] = round(time.time() - t0, 1)
            log.info("%-24s %-6s %6s MB %6.1f s  trace-vs-eager %s", name, rec["status"], rec.get("size_mb"), rec["export_seconds"],
                     rec.get("trace_rel_diff"))
            manifest.append(rec)

    meta = {"ckpt": str(args.ckpt), "step": step, "weights": key, "torch": torch.__version__, "coremltools": ct.__version__,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"), "target": "macOS14, mlprogram, fp16 I/O and compute", "model_cfg": ckpt["model_cfg"]}
    (out / "manifest.json").write_text(json.dumps({"meta": meta, "packages": manifest}, indent=1, ensure_ascii=False, default=str))
    bad = [r["name"] for r in manifest if r["status"] != "ok"]
    log.info("done: %d ok, %d failed %s; manifest %s", len(manifest) - len(bad), len(bad), bad, out / "manifest.json")
    return 1 if bad else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    raise SystemExit(main())
