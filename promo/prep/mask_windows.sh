#!/usr/bin/env bash
# Extra masking demos from the full-video detections of the final weights (runs/final/e2e/case/dets.jsonl): only the
# track + margin + render step (qts.apply mask, CPU), same defaults as tools/e2e_demo.sh. Run from the yolo-ocr checkout:
#   bash promo/prep/mask_windows.sh OUT_DIR
set -euo pipefail
OUT=${1:?out dir}
PY=${PY:-.venv/bin/python}
SRC=assets/kaorou-p2/p2_src.mp4
for w in "215 245" "541 571" "571 602"; do
  set -- $w
  d="$OUT/mask_$1"; mkdir -p "$d"
  "$PY" -m qts.apply mask --video "$SRC" --pred runs/final/e2e/case/dets.jsonl --out "$d/out.mp4" --style mosaic \
    --save-traces "$d/traces.jsonl" --start "$1" --end "$2" --audio none 2> "$d/apply.log"
  echo "done $1-$2"
done
