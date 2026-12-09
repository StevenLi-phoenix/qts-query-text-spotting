"""Extract the training curves of the final run from its train.log -> JSON for the promo chart.

usage: python promo/prep/train_curve.py runs/qts_s3/train.log promo/work/train_curve.json
loss: (step, total loss) every logged step; evals: per eval set (step, AP@IoU0.5, AP@IoU0.7) of the in-loop
qts.eval report (EMA weights); plus the first / last timestamps of the run.
"""
import json, re, sys
from pathlib import Path

log_path, out = Path(sys.argv[1]), Path(sys.argv[2])
step_re = re.compile(r"^(\S+ \S+),\d+ INFO qts\.train: step (\d+)/\d+ lr \S+ loss ([\d.]+)")
rep_re = re.compile(r"qts\.eval report for (\S+):")
name_re = re.compile(r"^== \S+_step(\d+)")
ap_re = re.compile(r"^AP\s+iou50: ([\d.]+)\s+iou70: ([\d.]+)")
loss, evals, cur, cur_step, first, last = [], {}, None, None, None, None
for line in log_path.read_text(errors="replace").splitlines():
    m = step_re.match(line)
    if m:
        ts, st, lv = m.groups(); first = first or ts; last = ts
        loss.append((int(st), float(lv))); continue
    m = rep_re.search(line)
    if m: cur = Path(m.group(1)).name; continue
    m = name_re.match(line)
    if m and cur: cur_step = int(m.group(1)); continue
    m = ap_re.match(line)
    if m and cur and cur_step is not None:
        evals.setdefault(cur, []).append((cur_step, float(m.group(1)), float(m.group(2)))); cur = None
out.write_text(json.dumps({"loss": loss, "evals": evals, "first_step_time": first, "last_step_time": last}))
print(f"{len(loss)} loss points, evals: " + ", ".join(f"{k} {len(v)}" for k, v in evals.items()), first, last)
