#!/usr/bin/env bash
# Install (or update in place) the QTS inference runtime on a Mac (Apple Silicon):
#   <prefix>/venv              Python 3.12 venv: deploy/mac/requirements.txt + the qts package of this checkout
#   <prefix>/weights/final.pt  final checkpoint, from Hugging Face at a pinned revision, sha256-checked
#   <prefix>/fonts/            the query-glyph font stack (same files as training), same revision, sha256-checked
#   <prefix>/bin/qts-spot      wrapper: python -m qts.spot with the weights, fonts and Core ML cache wired in
#   <prefix>/VERSION.json      what is installed
#
#   deploy/mac/install.sh [--prefix DIR] [--python-dir DIR] [--hf-revision SHA] [--skip-selftest]
#
# --python-dir: where uv keeps the Python 3.12 interpreter (UV_PYTHON_INSTALL_DIR). Use a directory every account that
# runs the wrapper can read (e.g. a directory under /Users/Shared for services that run as another user).
set -euo pipefail

PREFIX="$HOME/qts"
PYTHON_DIR="${UV_PYTHON_INSTALL_DIR:-}"
HF_REPO=Steven10429/qts-query-text-spotting
HF_REV=25a703b3ad94f396fadf50702f91650d589c4b4e
CKPT_SHA256=7627b71ca88112e5690460272d097abdb467b1fe8e003f812fe72bec13d4c313
SELFTEST=1
while [ $# -gt 0 ]; do
  case "$1" in
    --prefix) PREFIX="$2"; shift 2 ;;
    --python-dir) PYTHON_DIR="$2"; shift 2 ;;
    --hf-revision) HF_REV="$2"; shift 2 ;;
    --skip-selftest) SELFTEST=0; shift ;;
    -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

REPO="$(cd "$(dirname "$0")/../.." && pwd)"
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
[ -x "$UV" ] || { echo "uv not found" >&2; exit 1; }
[ "$(uname -s)" = Darwin ] || echo "warning: not macOS, the Core ML backend will not be available" >&2
log() { printf '[qts-install] %s\n' "$*" >&2; }
fetch() {  # fetch <path in the HF repo> <destination> <sha256>
  local url="https://huggingface.co/$HF_REPO/resolve/$HF_REV/$1" tmp="$2.partial" got
  mkdir -p "$(dirname "$2")"
  if [ -f "$2" ] && [ "$(shasum -a 256 "$2" | cut -d' ' -f1)" = "$3" ]; then return 0; fi
  curl -fsSL --retry 3 -o "$tmp" "$url"
  got="$(shasum -a 256 "$tmp" | cut -d' ' -f1)"
  [ "$got" = "$3" ] || { rm -f "$tmp"; echo "sha256 mismatch for $1: $got != $3" >&2; return 1; }
  mv -f "$tmp" "$2"
}

mkdir -p "$PREFIX/bin" "$PREFIX/weights" "$PREFIX/fonts"
log "prefix $PREFIX, repo $REPO ($(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo no-git)), HF $HF_REPO@$HF_REV"

log "venv (Python 3.12)"
if [ -n "$PYTHON_DIR" ]; then export UV_PYTHON_INSTALL_DIR="$PYTHON_DIR"; fi
[ -x "$PREFIX/venv/bin/python" ] || "$UV" venv -q --python 3.12 "$PREFIX/venv"
"$UV" pip install -q --python "$PREFIX/venv/bin/python" -r "$REPO/deploy/mac/requirements.txt"
"$UV" pip install -q --python "$PREFIX/venv/bin/python" --no-deps --reinstall "$REPO"

log "weights"
fetch final.pt "$PREFIX/weights/final.pt" "$CKPT_SHA256"

log "fonts"
sums="$(mktemp)"
trap 'rm -f "$sums"' EXIT
curl -fsSL --retry 3 -o "$sums" "https://huggingface.co/$HF_REPO/resolve/$HF_REV/fonts/SHA256SUMS"
n=0
while read -r sha path; do
  path="${path#./}"
  fetch "fonts/$path" "$PREFIX/fonts/$path" "$sha"
  n=$((n + 1))
done < "$sums"
log "fonts: $n files verified"

cat > "$PREFIX/bin/qts-spot" <<WRAP
#!/bin/sh
# QTS spotting (python -m qts.spot) with the installed weights, glyph fonts and Core ML graph cache.
export QTS_FONT_ROOT="$PREFIX/fonts"
export QTS_COREML_CACHE="\${QTS_COREML_CACHE:-\$HOME/.cache/qts-coreml}"
exec "$PREFIX/venv/bin/python" -m qts.spot --ckpt "$PREFIX/weights/final.pt" --ckpt-sha256 $CKPT_SHA256 "\$@"
WRAP
chmod 755 "$PREFIX/bin/qts-spot"

if [ "$SELFTEST" = 1 ]; then
  log "self-test: glyph fingerprint of the installed fonts vs the checkpoint"
  QTS_FONT_ROOT="$PREFIX/fonts" "$PREFIX/venv/bin/python" - "$PREFIX/weights/final.pt" <<'PY'
import sys, torch
from qts.data.glyphs import GlyphRenderer
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
want, got = ck.get("glyph_fingerprint"), GlyphRenderer().fingerprint()
print(f"glyph fingerprint {got} (checkpoint {want})")
sys.exit(0 if want in (None, got) else 1)
PY
fi

"$PREFIX/venv/bin/python" - "$PREFIX/VERSION.json" "$REPO" "$HF_REPO" "$HF_REV" "$CKPT_SHA256" <<'PY'
import json, subprocess, sys, time
from importlib.metadata import version
out, repo, hf_repo, hf_rev, sha = sys.argv[1:]
try:
    git = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
except Exception:
    git = None
info = {"qts_git": git, "hf_repo": hf_repo, "hf_revision": hf_rev, "ckpt_sha256": sha, "installed": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "packages": {p: version(p) for p in ("torch", "coremltools", "numpy", "opencv-python-headless", "av")}}
open(out, "w").write(json.dumps(info, indent=1) + "\n")
print(json.dumps(info))
PY
log "done: $PREFIX/bin/qts-spot"
