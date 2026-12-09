#!/usr/bin/env bash
# One-edit query variants of an on-screen subtitle, each run as its own single query (CPU), then the same
# track + margin post-processing as qts.apply (export only). Run from the yolo-ocr checkout on the eval machine:
#   bash promo/prep/fuzzy.sh OUT_DIR
set -euo pipefail
OUT=${1:?out dir}
PY=${PY:-.venv/bin/python}
SRC=data/eval_src/yt_J6ZHrNRN6UQ/src.mp4
mkdir -p "$OUT"
i=0
while IFS= read -r q; do
  [ -z "$q" ] && continue
  d="$OUT/v$i"; mkdir -p "$d"
  printf '%s\n' "$q" > "$d/query.txt"
  "$PY" -m qts.video --video "$SRC" --ckpt runs/qts_s3/final.pt --query "$q" --out "$d/dets.jsonl" --device cpu --threads 6 --start 143 --end 149.7 > "$d/video.log" 2>&1
  "$PY" -m qts.apply export --video "$SRC" --pred "$d/dets.jsonl" --save-traces "$d/traces.jsonl" > "$d/apply.log" 2>&1
  echo "done $i: $q"
  i=$((i+1))
done <<'Q'
Bill's Mun Rocket
Bill's Mun Rokcet
Bill's Mun Racket
Bill's Mn Rocket
Bill's Munn Rocket
Q
