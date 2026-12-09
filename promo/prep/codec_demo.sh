#!/usr/bin/env bash
# One synthetic frame before / after a real H.264 round trip (yuv420p, low bitrate), for the training-data shot.
# usage: bash promo/prep/codec_demo.sh WORK_DIR [clip]
set -euo pipefail
W=${1:?work dir}; CLIP=${2:-clip_00108}
src="$W/synth/clean/$CLIP/f0.png"
tmp=$(mktemp -d)
ffmpeg -v error -y -loop 1 -i "$src" -t 0.5 -r 30 -c:v libx264 -preset veryfast -crf 36 -pix_fmt yuv420p "$tmp/x.mp4"
ffmpeg -v error -y -ss 0.3 -i "$tmp/x.mp4" -frames:v 1 "$W/synth/codec_$CLIP.png"
rm -r "$tmp"
echo "$W/synth/codec_$CLIP.png"
