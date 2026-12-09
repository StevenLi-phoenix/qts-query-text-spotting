"""Pick case-recording frames where the OCR baseline misses a hand-labelled target instance and QTS does not.

usage (yolo-ocr checkout): python promo/prep/case_compare.py OUT.json
Reads data/eval/case_p2_tneg (GT), runs/final/qts_final_180k/preds/case_p2_tneg.jsonl and
runs/final/baselines/case_p2_tneg/ocr_orig_fuzzy.jsonl; hit = axis-aligned IoU >= 0.5 at score >= 0.5 (the report's tau).
The target string itself is never printed or written: frames are identified by image path and time only.
"""
import json, sys
from pathlib import Path

ROOT = Path("data/eval/case_p2_tneg")
idx = [json.loads(l) for l in (ROOT / "index.jsonl").open()]
target = None
for r in idx:
    for q in r["queries"]:
        if q["spans"]: target = q["text"]; break
    if target: break


def load(p):
    out = {}
    for l in open(p):
        r = json.loads(l)
        if r["query"] == target: out[r["image"]] = [d for d in r["dets"] if d["score"] >= 0.5]
    return out


def bb(q):
    xs = [p[0] for p in q]; ys = [p[1] for p in q]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b):
    a, b = bb(a), bb(b)
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = iw * ih; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0


qts = load("runs/final/qts_final_180k/preds/case_p2_tneg.jsonl")
ocr = load("runs/final/baselines/case_p2_tneg/ocr_orig_fuzzy.jsonl")
rows = []
for r in idx:
    spans = [s for q in r["queries"] if q["text"] == target for s in q["spans"]]
    if not spans: continue
    img = r["image"]
    res = []
    for s in spans:
        res.append({"quad": s["quad"], "h": round(bb(s["quad"])[3] - bb(s["quad"])[1], 1),
                    "qts": any(iou(s["quad"], d["quad"]) >= 0.5 for d in qts.get(img, [])),
                    "ocr": any(iou(s["quad"], d["quad"]) >= 0.5 for d in ocr.get(img, []))})
    rows.append({"image": img, "t": r["t"], "frame": r["frame"], "spans": res,
                 "ocr_dets": [d["quad"] for d in ocr.get(img, [])], "qts_dets": [d["quad"] for d in qts.get(img, [])]})
good = [x for x in rows if all(s["qts"] for s in x["spans"]) and sum(not s["ocr"] for s in x["spans"]) >= 1 and len(x["spans"]) >= 2]
Path(sys.argv[1]).write_text(json.dumps({"frames": rows, "picked": good}))
print(len(rows), "frames with target;", len(good), "where OCR misses >=1 of >=2 instances and QTS hits all")
for g in good[:40]:
    print(g["image"], round(g["t"], 2), [(s["h"], s["ocr"]) for s in g["spans"]])
