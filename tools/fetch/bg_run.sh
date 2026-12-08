#!/usr/bin/env bash
# Rerun entry for the whole background-clip library (resumable; finished games are skipped).
#   tools/fetch/bg_run.sh lumine [workers]   | youtube [workers] | build
set -euo pipefail
cd "$(dirname "$0")"
what="${1:?lumine|youtube|build}"; w="${2:-8}"
# own cgroup scope so the CPU share is per-unit instead of per-thread next to other jobs on this box
run() { systemd-run --user --scope -q -p CPUWeight=100 -- uv run --no-project --with requests --with numpy python "$@"; }
case "$what" in
  lumine)  run bg_lumine.py index; run bg_lumine.py run --workers "$w" ;;
  youtube) run bg_youtube.py run --workers "$w" "${@:3}" ;;
  build)   run bg_build.py ;;
esac
