"""Export the QTS graphs (and random-weight slim variants) as Core ML `mlprogram` packages for the Mac benchmark.

Run on n8, CPU only (GPU is busy with training):

    OMP_NUM_THREADS=4 .venv-coreml/bin/python tools/bench_mac/export.py            # everything
    OMP_NUM_THREADS=4 .venv-coreml/bin/python tools/bench_mac/export.py --only bb_slim

`.venv-coreml` = uv venv with torch 2.7.0 (CPU) + coremltools 9.0 (coremltools 9.0 is tested up to torch 2.7,
the main .venv has torch 2.15), plus opencv-python-headless / pillow / scipy for `import qts`.
Writes dist/<name>.mlpackage, dist/manifest.json and dist/ref_cur_1280x736.npz (reference for the Mac-side check).
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import shutil
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import coremltools as ct
from common import (BackboneExport, MatchExport, ModelConfig, VerifierPlaceholder, count_flops, export_patches,
                    load_ckpt_model, n_params, random_model, reference_forward, scaled_cfg)

HERE = Path(__file__).resolve().parent
log = logging.getLogger("bench_mac.export")
FP16 = np.float16

# input sizes: (tag, H, W). 640x368 is not a multiple of 32 (the backbone has no stride-32 stage, so it runs);
# the aggregator needs an even stride-16 grid, so its 640-wide package uses height 384.
RES = {"1280": (736, 1280), "960": (544, 960), "640": (368, 640)}
MATCH_RES = {"1280": (736, 1280), "960": (544, 960), "640": (384, 640)}


def bb_variants(base: ModelConfig) -> dict[str, tuple[ModelConfig, str]]:
    """name -> (config, description). Random weights; widths x m, or targeted stride-4 slimming."""
    C = scaled_cfg
    return {
        "w100": (C(base, 1.0), "all widths x1.0 (random weights, same structure as the current net)"),
        "w075": (C(base, 0.75), "all widths x0.75"),
        "w067": (C(base, 0.67), "all widths x0.67"),
        "w050": (C(base, 0.5), "all widths x0.5"),
        "s4half": (C(base, 1.0, c4=48, f4=64), "only the stride-4 level halved (c4 96->48, f4 128->64)"),
        "s4blk1": (C(base, 1.0, n4=1, nf4=1), "stride-4 blocks 2->1 (bottom-up) and 2->1 (FPN output)"),
        "s4half_blk1": (C(base, 1.0, c4=48, f4=64, n4=1, nf4=1), "stride-4 level halved and 1 block each"),
        "stem16": (C(base, 1.0, c2=16), "stride-2 stem width 32->16"),
        "slimA": (C(base, 1.0, c2=16, c4=64, f4=64, n4=1, nf4=1), "stem16 + c4 64 + f4 64 + 1 block at stride 4 (c8/c16 kept)"),
        "slimB": (C(base, 1.0, c2=16, c4=64, f4=64, n4=1, nf4=1, c8=96, c16=192, f8=96), "slimA + c8 96, c16 192, f8 96"),
    }


def match_variants(base: ModelConfig) -> dict[str, tuple[ModelConfig, str]]:
    C = scaled_cfg
    return {
        "agg_m": (C(base, 1.0, a8=64, a16=128, agg_attn_dim=192), "aggregator a8 64, a16 128, attention dim 192, 2 layers"),
        "agg_s": (C(base, 1.0, a8=48, a16=96, agg_attn_dim=128, agg_attn_layers=1), "aggregator a8 48, a16 96, attention dim 128, 1 layer"),
        "agg_xs": (C(base, 1.0, a8=48, a16=96, agg_attn_layers=0), "aggregator a8 48, a16 96, no global attention"),
        "agg_s_nochain": (C(base, 1.0, a8=48, a16=96, agg_attn_dim=128, agg_attn_layers=1, chain=False), "agg_s without the chain check"),
    }


def convert(module: torch.nn.Module, example: tuple, in_names: list[str], out_names: list[str], path: Path) -> tuple[ct.models.MLModel, float]:
    """Trace + convert + save. Also returns the max relative difference traced-vs-eager on a *different* random input
    (catches anything baked into the trace from the example values)."""
    module.eval()
    with export_patches(), torch.no_grad():
        traced = torch.jit.trace(module, example, check_trace=False)
        ex2 = tuple(torch.rand_like(e) * 255 if n == "image" else torch.randn_like(e) for n, e in zip(in_names, example))
        a, b = module(*ex2), traced(*ex2)
        a, b = (a if isinstance(a, tuple) else (a,)), (b if isinstance(b, tuple) else (b,))
        trace_diff = max(float((x - y).abs().max() / x.abs().max().clamp_min(1e-6)) for x, y in zip(a, b))
        ins = [ct.TensorType(name=n, shape=tuple(e.shape), dtype=FP16) for n, e in zip(in_names, example)]
        outs = [ct.TensorType(name=n, dtype=FP16) for n in out_names]
        ml = ct.convert(traced, inputs=ins, outputs=outs, convert_to="mlprogram", compute_precision=ct.precision.FLOAT16,
                        minimum_deployment_target=ct.target.macOS14)
    if path.exists():
        shutil.rmtree(path)
    ml.save(str(path))
    return ml, trace_diff


def spec_io(path: Path) -> tuple[list[dict], list[dict]]:
    """Reload (without compiling, Linux cannot) and read inputs / outputs from the Core ML spec."""
    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    assert spec.WhichOneof("Type") == "mlProgram", "not an mlprogram"
    dt = {65552: "float16", 65568: "float32", 131104: "int32"}

    def d(f):
        return {"name": f.name, "shape": list(f.type.multiArrayType.shape), "dtype": dt.get(f.type.multiArrayType.dataType, "?")}

    return [d(f) for f in spec.description.input], [d(f) for f in spec.description.output]


def dir_mb(p: Path) -> float:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6


def op_histogram(path: Path) -> dict[str, int]:
    spec = ct.models.MLModel(str(path), skip_model_load=True).get_spec()
    blk = next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    hist: dict[str, int] = {}
    for op in blk.operations:
        hist[op.type] = hist.get(op.type, 0) + 1
    hist.pop("const", None)
    return dict(sorted(hist.items(), key=lambda kv: -kv[1]))


def load_frame(h: int, w: int) -> torch.Tensor:
    """A real 1280x720 probe frame padded (replicate) to the model size, (1, 3, H, W) float 0..255 RGB."""
    import cv2

    frames = sorted(Path("/tmp/yolo-ocr-eval/frames").glob("*.png"))
    if not frames:
        return torch.rand(1, 3, h, w) * 255
    img = cv2.cvtColor(cv2.imread(str(frames[0])), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (w, min(h, int(img.shape[0] * w / img.shape[1]))))
    img = cv2.copyMakeBorder(img, 0, h - img.shape[0], 0, 0, cv2.BORDER_REPLICATE)
    return torch.from_numpy(img).permute(2, 0, 1)[None].float().contiguous()


def encode_query(model, text: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Real query tokens (1, 1, L, d) and global vector (1, 1, d) from the model's own query encoder."""
    try:
        from qts.data.glyphs import GlyphRenderer

        chars = sorted(set(text))
        lut = {c: i for i, c in enumerate(chars)}
        glyphs = torch.from_numpy(GlyphRenderer().render_many(chars))[:, None]
    except Exception as e:  # fonts missing: random glyph bitmaps still give valid tokens for timing / numerics
        log.warning("GlyphRenderer failed (%s): random glyphs", e)
        chars = sorted(set(text))
        lut = {c: i for i, c in enumerate(chars)}
        glyphs = (torch.rand(len(chars), 1, 32, 32) * 255).to(torch.uint8)
    qidx = torch.tensor([[[lut[c] for c in text]]])
    qmask = torch.ones_like(qidx, dtype=torch.bool)
    with torch.no_grad():
        enc = model.encode_queries(model.embed_glyphs(glyphs), qidx, qmask)
    return enc["tok"], enc["q"]


QUERY16 = "玩家名字测试一二三四五六七八九十"
QUERY32 = QUERY16 + "ABCDEFGH-0123456 "


def numerics(model, cfg, dist: Path) -> dict:
    """Wrapper vs original module in fp32, then wrapper in fp16 (CPU torch emulation of the Core ML precision)."""
    out: dict = {}
    h, w = RES["1280"]
    img = load_frame(h, w)
    tok, q = encode_query(model, QUERY16)
    with torch.no_grad():
        ref = reference_forward(model, img, tok, q)  # original ops, fp32
        bb, mm = BackboneExport(model).eval(), MatchExport(model, tok.shape[2]).eval()
        with export_patches():
            f32 = bb(img)
            o32 = mm(*f32, tok, q)
    names = ["p_hat", "slim8", "ctx8", "out"]
    got = [*f32, o32]
    out["wrapper_fp32_vs_original"] = {n: float((a - b).abs().max()) for n, a, b in zip(names, got, ref)}
    log.info("wrapper(fp32) vs original max|diff|: %s", out["wrapper_fp32_vs_original"])
    # the rewritten chain (no new_ones / rank-6 upsample / length buckets) against the original
    from qts.model.chain import chain_stack

    from common import chain_stack_export
    att = torch.softmax(torch.randn(1, 16, 92, 160) * 3, 1) * (torch.rand(1, 16, 92, 160) > 0.3)
    ink, ql = torch.ones(1, 16, dtype=torch.bool), torch.full((1,), 16)
    with torch.no_grad():
        out["chain_stack_rewrite_max_diff"] = float((chain_stack(att, ink, ql, 3) - chain_stack_export(att, ink, ql, 3)).abs().max())
    log.info("chain_stack rewrite max|diff| %.3g", out["chain_stack_rewrite_max_diff"])
    # fp16 emulation: weights and activations half, as Core ML computes (accumulation precision may differ)
    t0 = time.time()
    try:
        with torch.no_grad(), export_patches():
            m16 = copy.deepcopy(model).half()
            bbh, mmh = BackboneExport(m16).eval(), MatchExport(m16, tok.shape[2]).eval()
            h16 = bbh(img.half())
            o16 = mmh(*h16, tok.half(), q.half())
        res = {}
        for n, a, b in zip(names, [*h16, o16], got):
            a32 = a.float()
            res[n] = {"finite": bool(torch.isfinite(a32).all()), "max_abs_diff": float((a32 - b).abs().max()),
                      "ref_max_abs": float(b.abs().max())}
        out["wrapper_fp16_vs_fp32"] = res
        out["fp16_seconds"] = round(time.time() - t0, 1)
    except Exception as e:  # CPU half kernels can be missing for some ops
        out["wrapper_fp16_vs_fp32"] = f"failed: {e!r}"
    log.info("wrapper(fp16 emulation) vs fp32: %s", out["wrapper_fp16_vs_fp32"])
    # reference for the Mac: the uint8 frame the Mac will feed, with the original fp32 output on exactly that input
    img_u8 = img.round().clamp(0, 255)
    with torch.no_grad():
        ref2 = reference_forward(model, img_u8, tok, q)
    np.savez_compressed(dist / "ref_cur_1280x736.npz", img=img_u8[0].to(torch.uint8).numpy(), tok=tok.numpy(), q=q.numpy(),
                        out=ref2[3].numpy().astype(np.float16), p_hat_crop=ref2[0][..., 40:56, 100:140].numpy(),
                        query=np.array(QUERY16))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "dist")
    ap.add_argument("--only", default="", help="export only names containing this substring")
    ap.add_argument("--skip-numerics", action="store_true")
    ap.add_argument("--numerics-only", action="store_true", help="only redo the torch-side numeric checks and the Mac reference file")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
    log.setLevel(logging.INFO)
    torch.set_num_threads(4)
    dist: Path = args.out
    dist.mkdir(parents=True, exist_ok=True)
    log.info("torch %s, coremltools %s", torch.__version__, ct.__version__)

    model, base = load_ckpt_model()
    manifest: list[dict] = []
    jobs: list[dict] = []

    # ---- backbones (encode_image: image -> P, slim8, ctx8)
    for tag, (h, w) in RES.items():
        jobs.append(dict(name=f"bb_cur_{w}x{h}", kind="backbone", res=tag, model=model, weights="ckpt_96k (real)",
                         desc=f"current backbone + pixel heads, {w}x{h}", cfg=base))
    for vn, (cfg, desc) in bb_variants(base).items():
        jobs.append(dict(name=f"bb_{vn}_1280x736", kind="backbone", res="1280", model=None, cfg=cfg, weights="random", desc=desc, variant=vn))
    for tag in ("960", "640"):
        h, w = RES[tag]
        cfg, desc = bb_variants(base)["slimB"]
        jobs.append(dict(name=f"bb_slimB_{w}x{h}", kind="backbone", res=tag, model=None, cfg=cfg, weights="random",
                         desc=f"slimB at {w}x{h}: " + desc, variant="slimB"))
    # ---- match heads (single query)
    for tag, (h, w) in MATCH_RES.items():
        jobs.append(dict(name=f"match_cur_L16_{w}x{h}", kind="match", res=tag, model=model, cfg=base, length=16, weights="ckpt_96k (real)",
                         desc=f"current aggregator + chain check, 16-character query, {w}x{h}"))
    jobs.append(dict(name="match_cur_L32_1280x736", kind="match", res="1280", model=model, cfg=base, length=32, weights="ckpt_96k (real)",
                     desc="current aggregator, 32-character query"))
    nochain = ModelConfig.from_dict({**base.to_dict(), "chain": False})
    mnc = None
    jobs.append(dict(name="match_cur_nochain_L16_1280x736", kind="match", res="1280", model="nochain", cfg=nochain, length=16,
                     weights="ckpt_96k (real)", desc="current aggregator without the chain check (the chain head is zero-initialised in this checkpoint)"))
    for vn, (cfg, desc) in match_variants(base).items():
        for L in (16, 32) if vn == "agg_s" else (16,):
            jobs.append(dict(name=f"match_{vn}_L{L}_1280x736", kind="match", res="1280", model=None, cfg=cfg, length=L, weights="random", desc=desc, variant=vn))
    for tag in ("960", "640"):
        h, w = MATCH_RES[tag]
        cfg, desc = match_variants(base)["agg_s"]
        jobs.append(dict(name=f"match_agg_s_L16_{w}x{h}", kind="match", res=tag, model=None, cfg=cfg, length=16, weights="random",
                         desc=f"agg_s at {w}x{h}: " + desc, variant="agg_s"))
    # ---- candidate-line verifier placeholders
    vsizes = {"s": dict(widths=(24, 48, 96), dim=128, layers=2), "m": dict(widths=(40, 80, 160), dim=192, layers=2)}
    for vs, kw in vsizes.items():
        for b in (1, 4):
            jobs.append(dict(name=f"verif_{vs}_b{b}", kind="verifier", res="-", model=None, cfg=None, batch=b, vkw=kw, weights="random",
                             desc=f"verifier placeholder ({vs}): strip 3x32x256 + 16 query tokens, batch {b} candidate(s)"))

    if args.only:
        jobs = [j for j in jobs if args.only in j["name"]]
    if args.numerics_only:
        jobs = []
    log.info("%d packages to export", len(jobs))

    for j in jobs:
        name, kind = j["name"], j["kind"]
        rec = {"name": name, "file": f"{name}.mlpackage", "kind": kind, "res_tag": j["res"], "weights": j["weights"], "desc": j["desc"]}
        t0 = time.time()
        try:
            if kind == "backbone":
                h, w = RES[j["res"]]
                m = j["model"] or random_model(j["cfg"])
                mod = BackboneExport(m)
                example = (torch.rand(1, 3, h, w) * 255,)
                in_names, out_names = ["image"], ["p_hat", "slim8", "ctx8"]
                rec.update(structure={k: getattr(j["cfg"], k) for k in ("c2", "c4", "c8", "c16", "f4", "f8", "n4", "n8", "n16", "nf4", "nf8")}, size=[w, h])
            elif kind == "match":
                h, w = MATCH_RES[j["res"]]
                cfg = j["cfg"]
                m = j["model"]
                if m is None:
                    m = random_model(cfg)
                elif m == "nochain":
                    m, _ = load_ckpt_model()
                    m.chain = None
                    m.cfg.chain = False
                    m.aggregator.use_chain = False
                    m.aggregator.chain_in = m.aggregator.chain_feat = m.aggregator.chain_out = None
                L = j["length"]
                mod = MatchExport(m, L)
                h4, w4 = h // 4, w // 4
                example = (torch.randn(1, cfg.embed_dim, h4, w4), torch.randn(1, cfg.a8, h4 // 2, w4 // 2), torch.randn(1, cfg.a8, h4 // 2, w4 // 2),
                           torch.randn(1, 1, L, cfg.tok_dim), torch.randn(1, 1, cfg.tok_dim))
                in_names, out_names = ["p_hat", "slim8", "ctx8", "tok", "q"], ["out"]
                rec.update(structure={k: getattr(cfg, k) for k in ("a8", "a16", "agg_attn_dim", "agg_attn_layers", "agg_heads", "chain", "embed_dim")},
                           query_len=L, size=[w, h])
            else:
                b = j["batch"]
                mod = VerifierPlaceholder(**j["vkw"])
                example = (torch.rand(b, 3, 32, 256), torch.randn(b, 16, 192))
                in_names, out_names = ["strip", "tok"], ["verify", "chars"]
                rec.update(structure=j["vkw"], batch=b, query_len=16)
            mod.eval()
            with export_patches():
                rec["gflops"] = round(count_flops(mod, *example) / 1e9, 3)
            rec["params_m"] = round(n_params(mod) / 1e6, 3)
            if kind == "verifier":
                rec["gflops_per_candidate"] = round(rec["gflops"] / j["batch"], 3)
            path = dist / rec["file"]
            _, rec["trace_rel_diff"] = convert(mod, example, in_names, out_names, path)
            rec["inputs"], rec["outputs"] = spec_io(path)
            rec["size_mb"] = round(dir_mb(path), 2)
            rec["op_histogram"] = op_histogram(path)
            rec["out_mb"] = round(sum(int(np.prod(o["shape"])) * 2 for o in rec["outputs"]) / 1e6, 2)
            rec["status"] = "ok"
        except Exception as e:  # keep going: record the failing op / message
            rec["status"] = "failed"
            rec["error"] = f"{type(e).__name__}: {e}"[:600]
            rec["fallback"] = "needs to be run another way on the Mac (e.g. coremltools on the Mac from a torch.export program)"
            log.error("FAILED %s\n%s", name, traceback.format_exc())
        rec["export_seconds"] = round(time.time() - t0, 1)
        log.info("%-34s %-6s %7s GFLOPs %7s Mparams %6s MB", name, rec["status"], rec.get("gflops"), rec.get("params_m"), rec.get("size_mb"))
        manifest.append(rec)

    num = {} if args.skip_numerics or (args.only and not args.numerics_only) else numerics(model, base, dist)
    meta = {"torch": torch.__version__, "coremltools": ct.__version__, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "checkpoint": str(Path("/tmp/yolo-ocr-eval/ckpt_96k.pt")), "numerics": num, "target": "macOS14, mlprogram, fp16 I/O and compute"}
    mpath = dist / "manifest.json"
    if (args.only or args.numerics_only) and mpath.exists():  # partial run: merge into the existing manifest
        old = json.loads(mpath.read_text())
        keep = [r for r in old["packages"] if r["name"] not in {r2["name"] for r2 in manifest}]
        manifest = keep + manifest
        meta["numerics"] = num or old.get("meta", {}).get("numerics", {})
    mpath.write_text(json.dumps({"meta": meta, "packages": manifest}, indent=1, ensure_ascii=False))
    bad = [r["name"] for r in manifest if r["status"] != "ok"]
    log.info("done: %d ok, %d failed %s; manifest %s", len(manifest) - len(bad), len(bad), bad, mpath)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
