#!/usr/bin/env bash
# Build a self-contained, offline distribution of the C ABI library.
#
#   SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/> ./scripts/pack_distro.sh [--no-models] [--out DIR]
#
# Layout (no network, no Python, no LD_LIBRARY_PATH needed at run time):
#   <out>/lib/        libsherpa_embed_asr + bundled sherpa-onnx C API + onnxruntime ($ORIGIN rpath)
#   <out>/bin/        asr_bundle_check, asr_events_jsonl, asr_demo_file
#   <out>/include/    asr_c_api.h (+ internal headers)
#   <out>/models/     only the files the default configuration loads
#   <out>/configs/    product configs + punctuation models (punct_ja_conv.bin, CC0 alt punct_ja_cv.tsv)
#   <out>/csharp/     P/Invoke bindings
#   <out>/lib/cmake/, lib/pkgconfig/   find_package(sherpa_embed_asr) / pkg-config
#   <out>/examples/c/ minimal C consumer (WAV → SRT / JSON / text)
#   <out>/python/     sherpa_embed_asr wheel (Python reference API, optional)
#   <out>/QUICKSTART.md
# and <dist>/sherpa-embed-asr-<version>-<os>-<arch>.tar.gz (+ .sha256)
#   <out>/licenses/   third-party notices
#   <out>/sherpa_embed_asr_manifest.json   version + sha256 of every file (install-root marker)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/sherpa-embed-asr"
WITH_MODELS=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-models) WITH_MODELS=0 ;;
    --out) OUT="$2"; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -z "${SHERPA_ONNX_ROOT:-}" ]]; then
  echo "SHERPA_ONNX_ROOT must point at sherpa-onnx (include/sherpa-onnx/c-api/c-api.h + lib/)" >&2
  exit 2
fi

BUILD="$ROOT/build-dist"
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release >/dev/null
grep -q "SHERPA_EMBED_ASR_HAS_SHERPA:INTERNAL=1\|sherpa-onnx found" "$BUILD/CMakeCache.txt" 2>/dev/null || true
cmake --build "$BUILD" --parallel >/dev/null
rm -rf "$OUT"
cmake --install "$BUILD" --prefix "$OUT" >/dev/null
rm -rf "$OUT/share"
cp "$ROOT/docs/QUICKSTART.md" "$OUT/QUICKSTART.md"
mkdir -p "$OUT/python"
python3 -m pip wheel --no-deps -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
  || python3 -m pip wheel --no-deps --no-build-isolation -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
  || echo "warning: python wheel not built (pip/setuptools missing)" >&2
rm -rf "$ROOT/python/build"

mkdir -p "$OUT/configs" "$OUT/licenses" "$OUT/csharp" "$OUT/docs" "$OUT/benchmark"
cp "$ROOT"/configs/*.json "$ROOT"/configs/*.config "$ROOT/configs/punct_ja_cv.tsv" "$ROOT/configs/punct_ja_conv.bin" "$OUT/configs/"
cp -a "$ROOT/benchmark/licenses/." "$OUT/licenses/"
cp -a "$ROOT/csharp/SherpaEmbedAsr" "$OUT/csharp/"
cp "$ROOT/README.md" "$OUT/"
cp "$ROOT"/docs/PHASE1[2-9]*.md "$OUT/docs/" 2>/dev/null || true
# Benchmark app sources (no Windows embed; no CC BY-NC samples/).
rsync -a --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'samples' \
  --exclude 'tests' "$ROOT/benchmark/" "$OUT/benchmark/"
mkdir -p "$OUT/testdata/fixtures"
for f in sample_16k.wav mic_clip_5s.wav; do
  [[ -f "$ROOT/testdata/fixtures/$f" ]] && cp "$ROOT/testdata/fixtures/$f" "$OUT/testdata/fixtures/"
done

if [[ "$WITH_MODELS" == 1 ]]; then
  M="$ROOT/models"
  ASR="sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
  SEG="sherpa-onnx-pyannote-segmentation-3-0"
  mkdir -p "$OUT/models/$ASR" "$OUT/models/$SEG"
  for f in silero_vad.int8.onnx 3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx; do
    cp "$M/$f" "$OUT/models/"
  done
  for f in encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.onnx joiner-epoch-99-avg-1.int8.onnx tokens.txt README.md; do
    cp "$M/$ASR/$f" "$OUT/models/$ASR/"
  done
  for f in model.onnx LICENSE README.md; do
    cp "$M/$SEG/$f" "$OUT/models/$SEG/"
  done
fi

# Manifest = install-root marker + integrity list.
PV="$(sed -n 's/^project(sherpa_embed_asr VERSION \([0-9.]*\).*/\1/p' "$ROOT/CMakeLists.txt")"
SUF="$(sed -n 's/.*SHERPA_EMBED_ASR_VERSION_STRING="${PROJECT_VERSION}\(-[a-z0-9]*\)".*/\1/p' "$ROOT/CMakeLists.txt")"
VERSION="$PV$SUF"
python3 - "$OUT" "$VERSION" "$WITH_MODELS" <<'PY'
import hashlib, json, os, sys
out, version, with_models = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
files = []
for dirpath, _, names in os.walk(out):
    for n in sorted(names):
        p = os.path.join(dirpath, n)
        rel = os.path.relpath(p, out)
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": h.hexdigest()})
manifest = {"name": "sherpa-embed-asr", "version": version, "models_included": with_models,
            "files": sorted(files, key=lambda f: f["path"])}
with open(os.path.join(out, "sherpa_embed_asr_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1)
print(f"manifest: {len(files)} files, {sum(f['bytes'] for f in files) / 1e6:.0f} MB")
PY

echo "Distro staged at $OUT"
"$OUT/bin/asr_bundle_check" || true

# Release archive (reproducible order, no owner info) + checksum.
ARCHIVE="$(dirname "$OUT")/sherpa-embed-asr-$VERSION-$(uname -s | tr A-Z a-z)-$(uname -m).tar.gz"
tar -C "$(dirname "$OUT")" --sort=name --owner=0 --group=0 --numeric-owner -czf "$ARCHIVE" "$(basename "$OUT")"
(cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "Archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
