#!/usr/bin/env bash
# Build a Windows/Linux 配布セット layout under dist/asr-sherpa-lfm/
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/asr-sherpa-lfm"
rm -rf "$OUT"
mkdir -p "$OUT"/{bin,include,configs,python,benchmark,docs,scripts,models,licenses}

cp -a "$ROOT/include/asr_sherpa_lfm" "$OUT/include/"
cp -a "$ROOT/configs/." "$OUT/configs/"
cp -a "$ROOT/python/." "$OUT/python/"
cp -a "$ROOT/benchmark/." "$OUT/benchmark/"
cp -a "$ROOT/docs/." "$OUT/docs/"
cp -a "$ROOT/scripts/." "$OUT/scripts/"
cp "$ROOT/README.md" "$OUT/"
cp "$ROOT/CMakeLists.txt" "$OUT/" 2>/dev/null || true

# Suite UI licenses + Windows launchers at distro root
if [[ -d "$ROOT/benchmark/licenses" ]]; then
  cp -a "$ROOT/benchmark/licenses/." "$OUT/licenses/"
fi
if [[ -d "$ROOT/benchmark/launchers" ]]; then
  cp -a "$ROOT/benchmark/launchers/"*.cmd "$OUT/" 2>/dev/null || true
fi

if [[ -f "$ROOT/models/README.md" ]]; then
  cp "$ROOT/models/README.md" "$OUT/models/"
fi
printf '%s\n' "Run scripts/fetch_models.sh (or windows/fetch_models.ps1) before benchmark." \
  "Do NOT vendor CC BY-NC suite samples." \
  > "$OUT/models/FETCH_ME.txt"

if [[ -d "$ROOT/build" ]]; then
  find "$ROOT/build" -maxdepth 1 \( \
      -name 'libasr_sherpa_lfm.so*' -o -name 'asr_sherpa_lfm.dll' \
      -o -name 'asr_demo_file' -o -name 'asr_demo_file.exe' \
    \) 2>/dev/null | while read -r f; do
      cp -a "$f" "$OUT/bin/" || true
    done
fi

echo "Distro staged at $OUT"
echo "Launch (after fetch_models): python benchmark/asr_bench.py --console"
find "$OUT" -maxdepth 2 -type f | head -80
