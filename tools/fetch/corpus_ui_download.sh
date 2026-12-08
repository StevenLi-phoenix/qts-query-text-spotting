#!/usr/bin/env bash
# Download localisation files of open-source games (UI strings corpus).
# Each source -> data/_dl/ui/<name>/repo (blobless shallow clone, sparse checkout of
# translation dirs only). Idempotent: re-running skips existing clones.
# Downloaded content is untrusted data: never executed here.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DL="$ROOT/data/_dl/ui"
LOG_DIR="$ROOT/logs"
mkdir -p "$DL" "$LOG_DIR"
LOG="$LOG_DIR/corpus_ui_download_$(date +%Y%m%d%H%M%S).log"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG" >&2; }

# name|git url|sparse paths (space separated)
SOURCES=(
  "mindustry|https://github.com/Anuken/Mindustry|core/assets/bundles"
  "openttd|https://github.com/OpenTTD/OpenTTD|src/lang"
  "openrct2|https://github.com/OpenRCT2/OpenRCT2|data/language"
  "wesnoth|https://github.com/wesnoth/wesnoth|po data/languages"
  "luanti|https://github.com/luanti-org/luanti|po builtin/locale"
  "freeciv|https://github.com/freeciv/freeciv|translations/core"
  "unciv|https://github.com/yairm210/Unciv|android/assets/jsons/translations"
  "spd|https://github.com/00-Evan/shattered-pixel-dungeon|core/src/main/assets/messages"
  "stk|https://github.com/supertuxkart/stk-code|data/po"
  "0ad|https://github.com/0ad/0ad|binaries/data/l10n"
  "veloren|https://github.com/veloren/veloren|assets/voxygen/i18n"
  "wz2100|https://github.com/Warzone2100/warzone2100|po"
  "widelands|https://github.com/widelands/widelands|data/i18n/translations"
)

for entry in "${SOURCES[@]}"; do
  IFS='|' read -r name url paths <<<"$entry"
  dir="$DL/$name"
  repo="$dir/repo"
  mkdir -p "$dir"
  if [ ! -d "$repo/.git" ]; then
    log "clone $name ($url)"
    git clone --quiet --depth 1 --filter=blob:none --sparse --no-checkout "$url" "$repo" >>"$LOG" 2>&1
  fi
  # shellcheck disable=SC2086
  git -C "$repo" sparse-checkout set --no-cone $paths >>"$LOG" 2>&1 || {
    # --no-cone patterns need a leading "/" to anchor; retry with anchored patterns
    anchored=(); for p in $paths; do anchored+=("/$p/"); done
    git -C "$repo" sparse-checkout set --no-cone "${anchored[@]}" >>"$LOG" 2>&1
  }
  git -C "$repo" checkout --quiet >>"$LOG" 2>&1 || git -C "$repo" checkout >>"$LOG" 2>&1
  # license text (for the README section)
  for lic in LICENSE LICENSE.md LICENSE.txt COPYING COPYING.txt; do
    if git -C "$repo" cat-file -e "HEAD:$lic" 2>/dev/null; then
      git -C "$repo" show "HEAD:$lic" >"$dir/LICENSE_$lic" 2>/dev/null || true
      break
    fi
  done
  log "$name head=$(git -C "$repo" rev-parse --short HEAD) size=$(du -sh "$repo" | cut -f1)"
done
log "done; total size: $(du -sh "$DL" | cut -f1)"
