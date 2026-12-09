"""Per-frame detections of QTS and the OCR baseline on one KSP clip, each with its IoU against the hand label.

usage (yolo-ocr checkout): python promo/prep/ksp_iou.py OUT.json [clip=ksp_a]
For every frame of the clip and every subtitle query: detections with score >= 0.5 (the report's tau), each with the
best IoU against that query's labelled quads on the frame (0 when the query is not on screen). IoU of filled quads
at 720p, the eval set's resolution.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np

clip = sys.argv[2] if len(sys.argv) > 2 else "ksp_a"
idx = [json.loads(l) for l in open("data/eval/ksp_subs/index.jsonl")]
idx = [r for r in idx if r["clip"] == clip]


def load(p):
    d = {}
    for l in open(p):
        r = json.loads(l)
        if f"/{clip}/" in r["image"]: d[(r["image"], r["query"])] = [x for x in r["dets"] if x["score"] >= 0.5]
    return d


def iou(a, b):
    m1 = np.zeros((720, 1280), np.uint8); m2 = np.zeros_like(m1)
    cv2.fillPoly(m1, [np.round(np.asarray(a)).astype(np.int32)], 1); cv2.fillPoly(m2, [np.round(np.asarray(b)).astype(np.int32)], 1)
    u = (m1 | m2).sum()
    return float((m1 & m2).sum() / u) if u else 0.0


P = {"qts": load("runs/final/qts_final_180k/preds/ksp_subs.jsonl"), "ocr": load("runs/final/baselines/ksp_subs/ocr_orig_fuzzy.jsonl")}
rows = []
for r in idx:
    row = {"frame": r["frame"], "t": r["t"], "gt": [], "qts": [], "ocr": []}
    for q in r["queries"]:
        gts = [s["quad"] for s in q["spans"]]
        row["gt"] += [{"q": q["text"], "quad": g} for g in gts]
        for k in P:
            for d in P[k].get((r["image"], q["text"]), []):
                row[k].append({"q": q["text"], "quad": d["quad"], "score": d["score"],
                               "iou": round(max([iou(g, d["quad"]) for g in gts] or [0.0]), 3)})
    rows.append(row)
Path(sys.argv[1]).write_text(json.dumps(rows))
for k in P:
    ious = [d["iou"] for r in rows for d in r[k]]
    print(k, len(ious), "dets; >=0.7:", sum(i >= 0.7 for i in ious), "mean", round(float(np.mean(ious)), 3))
