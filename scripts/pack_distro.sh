#!/usr/bin/env bash
# Build a Windows/Linux 配布セット layout under dist/asr-sherpa-lfm/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/asr-sherpa-lfm"
rm -rf "$OUT"
mkdir -p "$OUT"/{bin,include,configs,python,benchmark,docs,scripts,models}

cp -a "$ROOT/include/asr_sherpa_lfm" "$OUT/include/"
cp -a "$ROOT/configs/." "$OUT/configs/"
cp -a "$ROOT/python/." "$OUT/python/"
cp -a "$ROOT/benchmark/." "$OUT/benchmark/"
cp -a "$ROOT/docs/." "$OUT/docs/"
cp -a "$ROOT/scripts/." "$OUT/scripts/"
cp "$ROOT/README.md" "$OUT/"
cp "$ROOT/CMakeLists.txt" "$OUT/" 2>/dev/null || true
# models: keep README only; binaries via fetch
if [[ -f "$ROOT/models/README.md" ]]; then
  cp "$ROOT/models/README.md" "$OUT/models/"
fi
printf '%s\n' "Run scripts/fetch_models.sh (or windows/fetch_models.ps1) before benchmark." \
  > "$OUT/models/FETCH_ME.txt"

if [[ -d "$ROOT/build" ]]; then
  find "$ROOT/build" -name 'libasr_sherpa_lfm*' -o -name 'asr_sherpa_lfm.dll' \
    -o -name 'asr_demo_file*' 2>/dev/null | while read -r f; do
      cp -a "$f" "$OUT/bin/" || true
    done
fi

echo "Distro staged at $OUT"
find "$OUT" -maxdepth 2 -type f | head -60
