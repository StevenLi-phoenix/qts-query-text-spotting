"""FLOPs profile of the QTS inference graphs (run in the main .venv, CPU): python tools/bench_mac/profile_flops.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import torch  # noqa: E402

from common import BackboneExport, MatchExport, count_flops, load_ckpt_model, n_params  # noqa: E402

torch.set_num_threads(4)
model, cfg = load_ckpt_model()
H, W, L = 736, 1280, 16


def table(counts: dict, root: str, depth_names: list[str], total: float):
    rows = [(k, v) for k, v in counts.items() if k != "Global" and any(k == n or k.startswith(n + ".") for n in depth_names)]
    for k, v in rows:
        print(f"  {k:48s} {v / 1e9:8.3f} G  {100 * v / total:5.1f}%")


bb = BackboneExport(model)
img = torch.rand(1, 3, H, W) * 255
tot, cnt = count_flops(bb, img, by_module=True)
print(f"== backbone export graph {W}x{H}: {tot / 1e9:.2f} GFLOPs, params {n_params(bb) / 1e6:.3f}M")
for k, v in sorted(cnt.items(), key=lambda kv: kv[0]):
    if k == "Global" or k.count(".") > 2:
        continue
    print(f"  {k:48s} {v / 1e9:8.3f} G  {100 * v / tot:5.1f}%")
print("-- backbone stage detail (depth 2)")
for k, v in sorted(cnt.items()):
    if k.startswith("BackboneExport.backbone.") and k.count(".") == 2:
        print(f"  {k:48s} {v / 1e9:8.3f} G  {100 * v / tot:5.1f}%")

feats = bb(img)
for length in (16, 32):
    mm = MatchExport(model, length)
    tok, q = torch.randn(1, 1, length, cfg.tok_dim), torch.randn(1, 1, cfg.tok_dim)
    tot2, cnt2 = count_flops(mm, *feats, tok, q, by_module=True)
    print(f"== match export graph L={length}: {tot2 / 1e9:.2f} GFLOPs, params {n_params(mm) / 1e6:.3f}M")
    for k, v in sorted(cnt2.items()):
        if k == "Global" or k.count(".") > 1:
            continue
        print(f"  {k:48s} {v / 1e9:8.3f} G  {100 * v / tot2:5.1f}%")
    if length == 16:
        print("-- aggregator detail")
        for k, v in sorted(cnt2.items()):
            if k.startswith("MatchExport.aggregator.") and k.count(".") == 2:
                print(f"  {k:48s} {v / 1e9:8.3f} G  {100 * v / tot2:5.1f}%")
