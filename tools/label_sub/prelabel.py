"""Pre-labelling: OCR seeds -> ink snapping -> temporal interpolation -> second snapping pass.

``python -m tools.label_sub.prelabel CLIP``  (main venv; reads ``/tmp/yolo-ocr-ksp/<clip>/ocr_orig.jsonl`` written by
``ocr_clip`` and the hand-written query specs of ``specs.py``; writes ``data/eval/ksp_subs/labels/<clip>.json`` with
every frame ``verified=False``).  The pre-labels are NOT ground truth: ``review.py`` / the human pass overrides them.

Per (query, line):
  1. OCR lines of the sampled frames are matched to the line text (adjacent lines on one row are concatenated; fuzzy
     ratio >= 0.85 on the text without spaces).  Manual key quads from the spec are added as seeds;
  2. every seed is snapped to the white glyph fill (``ink.measure``);
  3. frames in between get the linear interpolation of the neighbouring snapped quads as a seed and are snapped again;
  4. state: pos / ign (tiny, faded, partly out of frame) from height, estimated opacity and visible fraction.
"""

from __future__ import annotations

import argparse
import difflib
from dataclasses import replace as dc_replace
import json
import logging
from pathlib import Path

import cv2
import numpy as np

from tools.label_sub.common import CLIPS, H, OUT, W, WORK, char_fractions, lerp_quad, log, quad_height, quad_width
from tools.label_sub.ink import AlphaTemplate, measure
from tools.label_sub.labels import FrameQ, LineObs, Labels, QDef, load_labels
from tools.label_sub.specs import SPECS, QSpec

MIN_HEIGHT = 6.0  # px: below this the line goes to ignore
MIN_ALPHA = 0.30  # sprite opacity below this goes to ignore (practically invisible)
ABSENT_ALPHA = 0.04  # template opacity below this: the sprite is not on screen (negative frame)
MIN_VISIBLE = 0.6  # visible-character fraction for a positive
SNAP_MAX_SHIFT = 0.45  # a snapped quad may differ from its seed by at most this x seed height at any corner, else rejected


def norm(s: str) -> str:
    return "".join(s.split())


def _bbox(q: np.ndarray) -> tuple[float, float, float, float]:
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def match_ocr(line: str, ocr_lines: list[dict], region: tuple[int, int, int, int] | None, min_ratio: float = 0.85):
    """Best OCR line (or row-concatenation of lines) for ``line``: returns (quad, ratio) or None."""
    cands = []
    for ln in ocr_lines:
        q = np.asarray(ln["quad"], np.float64).reshape(4, 2)
        x0, y0, x1, y1 = _bbox(q)
        if region and not (region[0] <= (x0 + x1) / 2 <= region[2] and region[1] <= (y0 + y1) / 2 <= region[3]):
            continue
        cands.append((ln["text"], q, ln["score"]))
    best = None
    target = norm(line)
    # singles, then pairs/triples adjacent on a row
    groups = [[c] for c in cands]
    for i, a in enumerate(cands):
        ax0, ay0, ax1, ay1 = _bbox(a[1])
        for j, b in enumerate(cands):
            if i == j:
                continue
            bx0, by0, bx1, by1 = _bbox(b[1])
            ov = min(ay1, by1) - max(ay0, by0)
            if ov > 0.6 * min(ay1 - ay0, by1 - by0) and bx0 >= ax0 and bx0 - ax1 < 0.5 * (ay1 - ay0):
                groups.append([a, b])
                for k, c in enumerate(cands):
                    cx0, cy0, cx1, cy1 = _bbox(c[1])
                    ov2 = min(ay1, cy1) - max(ay0, cy0)
                    if k not in (i, j) and ov2 > 0.6 * (ay1 - ay0) and cx0 >= bx0 and cx0 - bx1 < 0.5 * (ay1 - ay0):
                        groups.append([a, b, c])
    for g in groups:
        text = norm("".join(t for t, _, _ in g))
        r = difflib.SequenceMatcher(None, target, text).ratio()
        if r >= min_ratio and (best is None or r > best[1]):
            allp = np.concatenate([q for _, q, _ in g])
            x0, y0, x1, y1 = _bbox(allp)
            # keep the rotation of single lines, axis-aligned union for merged ones
            quad = g[0][1] if len(g) == 1 else np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
            best = (quad, r)
    return best


def aabb(q: np.ndarray) -> np.ndarray:
    x0, y0, x1, y1 = _bbox(np.asarray(q, np.float64))
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def snap(img: np.ndarray, seed: np.ndarray, style: str = "outline", shift_max: float = SNAP_MAX_SHIFT):
    ink = measure(img, seed, style=style)
    if not ink.ok:
        return None
    h0 = quad_height(seed)
    if np.abs(ink.quad - np.asarray(seed)).max() > shift_max * max(h0, 8.0) + 6:
        return None
    return ink


def interp_seed(R: dict[int, np.ndarray], f: int, max_gap: int = 60) -> np.ndarray | None:
    ks = sorted(R)
    lo = [k for k in ks if k <= f]
    hi = [k for k in ks if k >= f]
    if lo and hi:
        a, b = lo[-1], hi[0]
        if a == b:
            return R[a]
        if b - a > max_gap:
            return None
        return lerp_quad(R[a], R[b], (f - a) / (b - a))
    return None  # outside the anchors: handled by propagation


def build_clip(clip: str, use_ocr: bool = True, auto: bool = False) -> Labels:
    cd = CLIPS[clip]
    specs = SPECS[clip]
    if auto:  # automatic baseline: no hand seeds, OCR everywhere
        specs = [dc_replace(s_, keys={}, nosnap=set(), use_ocr=True) for s_ in specs]
    ocr: dict[int, list[dict]] = {}
    p = WORK / clip / "ocr_orig.jsonl"
    if use_ocr and p.exists():
        for l in p.read_text().splitlines():
            d = json.loads(l)
            ocr[d["frame"]] = d["lines"]
    log.info("%s: %d OCR frames", clip, len(ocr))
    imgs: dict[int, np.ndarray] = {}

    def img(f: int) -> np.ndarray:
        if f not in imgs:
            imgs[f] = cv2.imread(str(OUT / "frames" / clip / f"{f:06d}.png"), cv2.IMREAD_COLOR)
            if len(imgs) > 40:
                imgs.pop(next(iter(imgs)))
        return imgs[f]

    qdefs = [QDef(s.text, list(s.lines), i, list(s.tags), {str(k): v for k, v in s.char_edges.items()} if s.char_edges else None) for i, s in enumerate(specs)]
    frames = {f: [FrameQ() for _ in specs] for f in range(cd.f0, cd.f1)}
    stats: dict[str, int] = {}
    for qi, s in enumerate(specs):
        pres = sorted({f for a, b in s.present for f in range(a, b + 1)})
        for li, line in enumerate(s.lines):
            # 1) seeds
            seeds: dict[int, tuple[np.ndarray, str]] = {}
            for f in pres:
                if f in s.keys:
                    seeds[f] = (np.asarray(s.keys[f][li], np.float64), "manual")
                elif f in ocr and s.use_ocr:
                    m = match_ocr(line, ocr[f], s.region)
                    if m:
                        seeds[f] = (m[0] if s.rotated else aabb(m[0]), "ocr")
            # 2) snap seeds
            R: dict[int, np.ndarray] = {}
            meta: dict[int, tuple[str, float]] = {}
            for f, (q, src) in seeds.items():
                if f in s.nosnap:
                    R[f] = q
                    meta[f] = (src, 1.0)
                    continue
                ink = snap(img(f), q, s.style)
                if ink is not None:
                    R[f] = ink.quad
                    meta[f] = (src, ink.alpha)
                elif src == "manual":
                    R[f] = q
                    meta[f] = ("manual-nosnap", 1.0)
            log.info("%s q%d/%d %r: %d seeds, %d snapped", clip, qi, li, line, len(seeds), len(R))
            # 3) all frames.  trusted = snapped on an opaque, uncut frame (or a hand key).  Static sprites take the
            #    median of the trusted quads on every frame; moving ones interpolate between trusted frames.
            def trusted(f: int) -> bool:
                q = R[f]
                cut = q[:, 0].min() <= 10.0 or q[:, 0].max() >= W - 10.0 or q[:, 1].min() <= 1.0 or q[:, 1].max() >= H - 1.0
                return (meta[f][1] >= 0.9 and not cut) or meta[f][0].startswith("manual")

            T = {f: R[f] for f in R if trusted(f)}
            # a rigid sprite keeps its width/height ratio: drop snaps whose ratio is off (stray ink, wrong rows)
            if len(T) >= 3:
                rr = {f: quad_width(q) / quad_height(q) for f, q in T.items()}
                r_med = float(np.median(list(rr.values())))
                for f in sorted(T):
                    if abs(rr[f] / r_med - 1) > 0.07 and not (f in seeds and seeds[f][1] == "manual"):
                        log.info("  f%d dropped: aspect %.2f vs %.2f", f, rr[f], r_med)
                        T.pop(f)
            final: dict[int, tuple[np.ndarray, str, float, bool]] = {}
            extrap_n: dict[int, int] = {}

            def step_dir(f: int, T: dict) -> int:
                return 1 if f > max(T) else -1

            if s.static and len(T) >= 1:
                med = np.median(np.stack(list(T.values())), axis=0)
                log.info("  static quad from %d frames: %s (spread %.2f px)", len(T), med.round(1).tolist(),
                         float(np.abs(np.stack(list(T.values())) - med).max()))
                for f in pres:
                    al = measure(img(f), med, style=s.style).alpha
                    final[f] = (med, "static", al, True)
            elif s.fit_x is not None and len(T) >= 3:
                # rigid sprite sliding in x: constant y / size, x0(t) polynomial from the trusted frames
                uncut = {f: q for f, q in T.items() if q[:, 0].min() > 2 and q[:, 0].max() < W - 2}
                fs = np.array(sorted(uncut), float)
                x0s = np.array([uncut[int(f)][:, 0].min() for f in fs])
                co = np.polyfit(fs, x0s, s.fit_x)
                res = x0s - np.polyval(co, fs)
                y0 = float(np.median([q[:, 1].min() for q in uncut.values()]))
                y1 = float(np.median([q[:, 1].max() for q in uncut.values()]))
                wfull = float(np.median([q[:, 0].max() - q[:, 0].min() for q in uncut.values()]))
                log.info("  x-fit deg %d on %d frames: residual max %.2f px, w=%.1f y=[%.1f,%.1f]", s.fit_x, len(fs), float(np.abs(res).max()), wfull, y0, y1)
                for f in pres:
                    xa = float(np.polyval(co, f))
                    xb = xa + wfull
                    xa_c, xb_c = max(xa, 0.0), min(xb, float(W))
                    if xb_c - xa_c < 2.0:
                        continue
                    q = np.array([[xa_c, y0], [xb_c, y0], [xb_c, y1], [xa_c, y1]])
                    final[f] = (q, "model", measure(img(f), q, style=s.style).alpha, True)
            else:
                head = [f for f in pres if T and f < min(T)]
                rest = [f for f in pres if f not in head]
                for f in rest + head[::-1]:
                    if f in T:
                        final[f] = (T[f], meta[f][0] if meta[f][0].startswith("manual") else "snap", meta[f][1], True)
                        continue
                    sd = interp_seed(T, f, max_gap=80) if T else None
                    from_prop = sd is None
                    if sd is None:
                        # beyond the first / last anchor: propagate frame by frame with constant-velocity extrapolation
                        step = 1 if (T and f > max(T)) else -1
                        p1, p2 = final.get(f - step), final.get(f - 2 * step)
                        if p1 is not None and p1[3]:
                            sd = p1[0] + (p1[0] - p2[0]) * 1.0 if (p2 is not None and p2[3]) else p1[0]
                    if sd is None:
                        continue
                    got = None
                    if len(T) >= 3:
                        r_med = float(np.median([quad_width(q) / quad_height(q) for q in T.values()]))
                        cur = sd
                        for pad in (0.15, 0.3, 0.5, 0.8, 0.15):
                            ink = measure(img(f), cur, pad_x=pad, pad_y=pad, style=s.style)
                            cut_ = ink.quad[:, 0].min() <= 10.0 or ink.quad[:, 0].max() >= W - 10.0
                            if ink.ok and ink.alpha >= 0.33 and (cut_ or abs(ink.width / ink.height / r_med - 1) < 0.06):
                                cur = ink.quad
                                got = ink
                                if pad == 0.15:
                                    break
                    if got is not None:
                        final[f] = (got.quad, "snap", got.alpha, True)
                    elif from_prop and extrap_n.get(step_dir(f, T), 0) < 4:
                        # too faint to measure: keep the constant-velocity extrapolation for a few frames (state will be ignore)
                        extrap_n[step_dir(f, T)] = extrap_n.get(step_dir(f, T), 0) + 1
                        final[f] = (sd, "extrap", measure(img(f), sd, style=s.style).alpha, True)
                    else:
                        final[f] = (sd, "interp", measure(img(f), sd, style=s.style).alpha, False)
            # visible fraction: full width/height ratio from uncut frames
            ratios = [quad_width(q) / quad_height(q) for f, (q, _, _, _) in final.items()
                      if q[:, 0].min() > 3 and q[:, 0].max() < W - 3 and quad_height(q) > 14 and q[:, 1].min() > 3 and q[:, 1].max() < H - 3]
            ratio = float(np.median(ratios)) if ratios else None
            # opacity by template contrast (outline style): reference = the most opaque uncut frame of this line;
            # cut frames use the visible columns of the template only; a 9-frame median removes misalignment flicker
            if s.style == "outline" and final:
                cand = [f for f, (q, _, a_, ok_) in final.items() if ok_ and a_ == a_ and a_ >= 0.97
                        and q[:, 0].min() > 3 and q[:, 0].max() < W - 3 and quad_height(q) >= 14]
                if cand:
                    fref = cand[len(cand) // 2]
                    tmpl = AlphaTemplate(img(fref), final[fref][0])
                    if tmpl.ok:
                        raw: dict[int, float] = {}
                        for f, (q, src, a_, ok_) in final.items():
                            h_, w_ = quad_height(q), quad_width(q)
                            cutl = q[:, 0].min() <= 10.0 and ratio is not None and w_ < 0.97 * ratio * h_
                            # cut frames: the percentile estimate of ink_mask (template columns do not register there)
                            raw[f] = a_ if cutl else tmpl.alpha(img(f), q)
                        fs_ = sorted(raw)
                        for i, f in enumerate(fs_):
                            win = [raw[g] for g in fs_[max(0, i - 4) : i + 5] if raw[g] == raw[g]]
                            q, src, a_, ok_ = final[f]
                            final[f] = (q, src, float(np.median(win)) if win else a_, ok_)
                        log.info("  template alpha from f%d (ref contrast %.0f)", fref, tmpl.ref)
            for f, (q, src, alpha, snapped) in final.items():
                h, w = quad_height(q), quad_width(q)
                cut = q[:, 0].min() <= 10.0 or q[:, 0].max() >= W - 10.0 or q[:, 1].min() <= 1.0 or q[:, 1].max() >= H - 1.0
                vis = 1.0
                if cut and ratio:
                    vis = float(min(1.0, w / max(ratio * h, 1e-6))) if q[:, 1].min() > 1.0 and q[:, 1].max() < H - 1.0 else 1.0
                fq = frames[f][qi]
                fw = float(ratio * h) if (cut and ratio and vis < 1.0) else 0.0
                obs = LineObs([[round(float(x), 2), round(float(y), 2)] for x, y in q], src, round(float(alpha), 3) if alpha == alpha else 0.0, round(vis, 3), round(fw, 2))
                fq.lines.append(obs)
        # states
        for f in pres:
            fq = frames[f][qi]
            if len(fq.lines) != len(s.lines):
                fq.state, fq.reason, fq.lines = "ign", "no-track", []
                stats["no-track"] = stats.get("no-track", 0) + 1
                continue
            h = min(quad_height(np.asarray(l.quad)) for l in fq.lines)
            alpha = min(l.alpha for l in fq.lines)
            vis = float(np.mean([l.visible for l in fq.lines]))
            if alpha < ABSENT_ALPHA:
                fq.state, fq.reason, fq.lines = "absent", "invisible", []
            elif h < MIN_HEIGHT:
                fq.state, fq.reason = "ign", "tiny"
            elif alpha < MIN_ALPHA:
                fq.state, fq.reason = "ign", "faded"
            elif vis < MIN_VISIBLE:
                fq.state, fq.reason = "ign", "partial"
            else:
                fq.state = "pos"
            stats[fq.state + ":" + fq.reason] = stats.get(fq.state + ":" + fq.reason, 0) + 1
    log.info("%s state counts: %s", clip, stats)
    return Labels(clip, qdefs, frames)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("clips", nargs="*", default=list(SPECS))
    ap.add_argument("--no-ocr", action="store_true")
    ap.add_argument("--auto", action="store_true", help="ignore hand keys (OCR + snapping only): the automatic baseline")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    for c in a.clips:
        lab = build_clip(c, use_ocr=not a.no_ocr, auto=a.auto)
        out = WORK / c / ("auto.json" if a.auto else "pre.json")
        lab.save(out)
        log.info("wrote %s", out)
        if not a.auto:
            log.info("wrote %s", lab.save())


if __name__ == "__main__":
    main()
