#!/usr/bin/env bash
# Pack dist/ + bench.py + README.md into /tmp/yolo-ocr-bench/qts_bench_mac.tar.gz
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out=/tmp/yolo-ocr-bench/qts_bench_mac.tar.gz
[ -f "$here/dist/manifest.json" ] || { echo "run export.py first" >&2; exit 1; }
mkdir -p "$(dirname "$out")"
tar --exclude='.DS_Store' --exclude='__pycache__' --transform 's,^,qts_bench_mac/,' \
    -C "$here" -czf "$out" dist bench.py README.md
ls -l "$out"
tar -tzf "$out" | grep -c . | sed 's/^/files in archive: /'
du -sh "$here/dist" | sed 's/^/dist (uncompressed): /'
