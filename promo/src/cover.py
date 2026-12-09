"""16:9 covers (1920x1080): out/cover_en.jpg, out/cover_zh.jpg.

usage: cover.py   (run where the footage and work/maps are, like render.py)
Background: the KSP frame with the model's own quad for "Bill's Mun Rocket"; numbers are those of the film (SOURCES.md).
"""
import json, sys
from pathlib import Path

import numpy as np
import skia

sys.path.insert(0, str(Path(__file__).parent))
import kit, media  # noqa: E402
from kit import AMBER, BG, CYAN, INK, MUTED, RED, W, H  # noqa: E402
from scenes import Cam  # noqa: E402

OUT = kit.ROOT / "out"


def main():
    OUT.mkdir(exist_ok=True)
    z = media.npz(str(media.WORK / "maps" / "ksp_bill.npz"))
    pts = list(z["pts"]); dets = json.loads(str(z["dets"]))
    # the frame where the subtitle is largest while sitting in the right half, clear of the text block and the chips
    def ok(k):
        ds = [d for d in dets[k] if d["score"] >= 0.5]
        if not ds: return None
        d = max(ds, key=lambda d: d["score"]); q = np.asarray(d["quad"]); cx, cy = q.mean(0)
        return (q[:, 0].min() > 820 and q[:, 0].max() < 1900 and 200 < cy < 640) and float(np.linalg.norm(q[3] - q[0]))
    cand = [(ok(k), k) for k in range(len(pts)) if ok(k)]
    i = max(cand)[1] if cand else min(range(len(pts)), key=lambda k: abs(pts[k] - 145.6))
    v = media.Video(media.SRC["ksp"]); rgb, _ = v.frame(pts[i]); v.close()
    img = kit.to_image(rgb)
    d = max(dets[i], key=lambda d: d["score"])
    q0 = np.asarray(d["quad"])
    for lang in ("en", "zh"):
        s = skia.Surface(W, H); c = s.getCanvas(); c.clear(kit.col(BG))
        # place the frame so the tracked subtitle sits right of the title block, well above the chips
        z = 1.1; qc = q0.mean(0); ox, oy = 1330 - qc[0] * z, 600 - qc[1] * z
        c.save(); c.translate(ox, oy); c.scale(z, z)
        kit.draw_image(c, img, skia.Rect(0, 0, 1920, 1080), hq=True, bright=0.9)
        c.restore()
        e = max(0.0, ox) + 160
        c.drawRect(skia.Rect(0, 0, e, H), kit.paint(BG, 0.97))
        sh = skia.GradientShader.MakeLinear([skia.Point(e, 0), skia.Point(1250, 0)], [kit.col(BG, 0.97), kit.col(BG, 0.0)])
        c.drawRect(skia.Rect(e, 0, W, H), skia.Paint(Shader=sh))
        bot = oy + 1080 * z
        kit.vgrad(c, bot - 260, bot, BG, 0.0, BG, 1.0)
        c.drawRect(skia.Rect(0, bot - 1, W, H), kit.paint(BG, 1.0))
        q = [(p[0] * z + ox, p[1] * z + oy) for p in d["quad"]]
        kit.polyline(c, q, CYAN, 3, 1, closed=True, glow=10)
        kit.corner_brackets(c, q, CYAN, 5, 1, glow=10)
        kit.text(c, f"{d['score']:.2f}", q[0][0], q[0][1] - 16, kit.font("monob", 30), CYAN, 1, shadow=8)
        # query chip
        fq = kit.font("monob", 34)
        kit.rrect(c, 110, 150, kit.text_w("QUERY  Bill's Mun Rocket", fq) + 48, 64, 32, (8, 11, 16), 0.9, stroke=AMBER, sw=2)
        kit.text(c, "QUERY", 134, 194, kit.font("monob", 22), MUTED, 1, tracking=0.12)
        kit.text(c, "Bill's Mun Rocket", 134 + kit.text_w("QUERY  ", fq), 194, fq, AMBER, 1)
        kit.text(c, "QTS", 100, 470, kit.font("display", 250), INK, 1, tracking=-0.02, glow=30, glow_a=0.15, glow_color=CYAN, shadow=20)
        if lang == "en":
            l1, l2 = "Find any string,", "in every video frame."
            f = kit.font("title", 72)
        else:
            l1, l2 = "给一串字，", "逐帧找出它在哪。"
            f = kit.font("display", 84, "zh")
        kit.text(c, l1, 106, 590, f, INK, 1, shadow=14)
        kit.text(c, l2, 106, 690, f, CYAN, 1, shadow=14)
        chips = ([("14 ms / frame", "Apple Neural Engine"), ("AP@0.7  0.999", "OCR baseline 0.114"), ("from scratch", "no pretrained weights")]
                 if lang == "en" else [("14 毫秒 / 帧", "苹果神经引擎"), ("AP@0.7  0.999", "OCR 基线 0.114"), ("从零训练", "不用预训练权重")])
        x = 106
        for big, small in chips:
            fb = kit.F("title", 40, lang, big); fs = kit.F("body", 24, lang, small)
            w = max(kit.text_w(big, fb), kit.text_w(small, fs)) + 48
            kit.rrect(c, x, 790, w, 128, 18, (10, 14, 20), 0.88, stroke=kit.LINE, sw=2)
            kit.text(c, big, x + 24, 846, fb, CYAN, 1)
            kit.text(c, small, x + 24, 890, fs, MUTED, 1)
            x += w + 22
        kit.text(c, "Steven Li", W - 80, H - 60, kit.font("semi", 30), INK, 0.85, align="r", tracking=0.25, shadow=10)
        arr = s.makeImageSnapshot().toarray(colorType=skia.kRGBA_8888_ColorType)
        from PIL import Image
        p = OUT / f"cover_{lang}.jpg"
        Image.fromarray(arr[..., :3]).save(p, quality=93)
        print(p)


if __name__ == "__main__":
    main()
