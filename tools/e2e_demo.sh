#!/usr/bin/env bash
# Video in, masked / replaced video out: detect (qts.video) -> track + margin (inside qts.apply) -> render (qts.apply).
#
#   tools/e2e_demo.sh --video in.mp4 --out runs/final/e2e/demo --query "玩家名" [--query "另一个串"]            # mosaic every occurrence
#   tools/e2e_demo.sh --video in.mp4 --out DIR --mode replace --replace "Bill's Mun Rocket=比尔的 Mun 火箭" [--replace ...]
#
# Options: --ckpt runs/qts_s3/final.pt  --device cuda  --start S --end E (seconds, both steps)  --style mosaic|blur|fill
#          --min-score 0.3 (detector floor)  --set GROUP.FIELD=VALUE (tracker.* / post.* overrides, repeatable)
# Output in DIR: dets.jsonl (+ .timing.json), traces.jsonl (the final per-frame polygons the renderer used), out.mp4, video.log, apply.log.
# Defaults: mask starts tracks at score 0.4 (recall first); replace at 0.6 (a false hit pastes visible text on scenery).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
video="" out="" mode="mask" ckpt="runs/qts_s3/final.pt" device="cuda" start="" end="" style="mosaic" min_score="0.3"
queries=() replaces=() sets=()

die() { echo "e2e_demo: $*" >&2; exit 2; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --video) video="$2"; shift 2 ;;
    --out) out="$2"; shift 2 ;;
    --mode) mode="$2"; shift 2 ;;
    --query) queries+=("$2"); shift 2 ;;
    --replace) replaces+=("$2"); shift 2 ;;
    --ckpt) ckpt="$2"; shift 2 ;;
    --device) device="$2"; shift 2 ;;
    --start) start="$2"; shift 2 ;;
    --end) end="$2"; shift 2 ;;
    --style) style="$2"; shift 2 ;;
    --min-score) min_score="$2"; shift 2 ;;
    --set) sets+=("$2"); shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) die "unknown option $1" ;;
  esac
done
[[ -n "$video" && -n "$out" ]] || die "--video and --out are required"
[[ "$mode" == "mask" || "$mode" == "replace" ]] || die "--mode is mask or replace"
if [[ "$mode" == "replace" ]]; then
  [[ ${#replaces[@]} -gt 0 ]] || die "replace mode needs --replace QUERY=TEXT"
  for r in "${replaces[@]}"; do queries+=("${r%%=*}"); done  # the mapping keys are the queries
else
  [[ ${#queries[@]} -gt 0 ]] || die "mask mode needs --query STR"
fi

video="$(realpath -m "$video")" out="$(realpath -m "$out")"  # paths are relative to the caller, the python modules run from the repo root
[[ "$ckpt" = /* ]] || ckpt="$here/$ckpt"
cd "$here"
# shellcheck disable=SC1091
source .venv/bin/activate
mkdir -p "$out"

range=()
[[ -n "$start" ]] && range+=(--start "$start")
[[ -n "$end" ]] && range+=(--end "$end")

echo "[1/2] detect: ${#queries[@]} quer$([[ ${#queries[@]} -eq 1 ]] && echo y || echo ies) -> $out/dets.jsonl" >&2
qargs=()
for q in "${queries[@]}"; do qargs+=(--query "$q"); done
python -m qts.video --video "$video" --ckpt "$ckpt" "${qargs[@]}" --out "$out/dets.jsonl" \
  --device "$device" --min-score "$min_score" "${range[@]}" 2> "$out/video.log"
tail -n 1 "$out/video.log" | cut -c1-240 >&2

sargs=()
for s in "${sets[@]}"; do sargs+=(--set "$s"); done
echo "[2/2] track + $mode -> $out/out.mp4" >&2
if [[ "$mode" == "mask" ]]; then
  python -m qts.apply mask --video "$video" --pred "$out/dets.jsonl" --out "$out/out.mp4" --style "$style" \
    --save-traces "$out/traces.jsonl" "${range[@]}" "${sargs[@]}" 2> "$out/apply.log"
else
  rargs=()
  for r in "${replaces[@]}"; do rargs+=(--replace "$r"); done
  python -m qts.apply replace --video "$video" --pred "$out/dets.jsonl" --out "$out/out.mp4" "${rargs[@]}" \
    --save-traces "$out/traces.jsonl" "${range[@]}" "${sargs[@]}" 2> "$out/apply.log"
fi
tail -n 1 "$out/apply.log" | cut -c1-240 >&2
echo "done: $out/out.mp4" >&2
