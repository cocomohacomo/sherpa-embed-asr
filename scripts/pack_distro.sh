#!/usr/bin/env bash
# Build a self-contained, offline distribution of the C ABI library.
#
#   SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/, built without TTS> \
#     ./scripts/pack_distro.sh [--no-models] [--no-runtime] [--no-fetch] [--out DIR]
#
# Standalone by default: models (ASR, VAD, diarization, the kana-kanji table of 正文化) are collected
# (scripts/fetch_models.sh / fetch_text_assets.py when missing) and bundled. 正文化 itself scores with the character n-gram
# in configs/ (no llama.cpp needed, docs/SEIBUNKA_TINY.md),
# and a relocatable CPython (python-build-standalone) with the benchmark app's dependencies goes
# to runtime/ so ./asr-bench.sh starts the browser UI without a system Python.
# The package never contains llama.cpp / ggml or an LFM model (LFM Open License): 正文化 and the light
# correction use the n-gram / ranker in configs/ (docs/LIGHT_CORRECTION.md). Hosts that want LLM
# correction bring their own model through the LLM interfaces (docs/LLM_INTERFACE.md).
# SHERPA_ONNX_ROOT must be a build without TTS: sherpa-onnx's default release statically links
# espeak-ng (GPL-3.0). Use the official "-no-tts" archive (sherpa-onnx-v<ver>-linux-x64-shared-no-tts)
# or -DSHERPA_ONNX_ENABLE_TTS=OFF; scripts/check_distro_licenses.py rejects the package otherwise.
# PACK_CMAKE_ARGS: extra cmake configure arguments.
#
# Layout (no network, no Python, no LD_LIBRARY_PATH needed at run time):
#   <out>/lib/        libsherpa_embed_asr + bundled sherpa-onnx C API + onnxruntime ($ORIGIN rpath)
#   <out>/bin/        asr_bundle_check, asr_events_jsonl, asr_demo_file
#   <out>/include/    asr_c_api.h (+ internal headers)
#   <out>/models/     only the files the default configuration loads
#   <out>/configs/    product configs + punctuation models (punct_ja_conv.bin + punct_ja_gru.bin, CC0 alt
#                     punct_ja_cv.tsv) + 正文化 n-gram / kana list (seibunka_ngram.bin, seibunka_keep.tsv)
#   <out>/csharp/     P/Invoke bindings
#   <out>/lib/cmake/, lib/pkgconfig/   find_package(sherpa_embed_asr) / pkg-config
#   <out>/examples/c/ minimal C consumer (WAV → SRT / JSON / text)
#   <out>/python/     sherpa_embed_asr wheel (Python reference API, optional)
#   <out>/QUICKSTART.md, <out>/docs/ (scripts/dist_docs.txt), <out>/scripts/eval_user_recordings.py
# and <dist>/sherpa-embed-asr-<version>-<os>-<arch>.tar.gz (+ .sha256)
#   <out>/licenses/   third-party notices
#   <out>/sherpa_embed_asr_manifest.json   version + sha256 of every file (install-root marker)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/sherpa-embed-asr"
WITH_MODELS=1
WITH_RUNTIME=1
FETCH=1
PY_STANDALONE_URL="${ASR_PY_STANDALONE_URL:-https://github.com/astral-sh/python-build-standalone/releases/download/20260610/cpython-3.11.15+20260610-$(uname -m)-unknown-linux-gnu-install_only_stripped.tar.gz}"
# Licenses of that runtime (scripts/licenses/python-build-standalone/README.txt); bump both together.
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-models) WITH_MODELS=0 ;;
    --no-runtime) WITH_RUNTIME=0 ;;
    --no-fetch) FETCH=0 ;;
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
# Extra configure args (e.g. -DFETCHCONTENT_SOURCE_DIR_KISSFFT=<dir> for offline builds, docs/BUILD.md).
# shellcheck disable=SC2086
# env -u: CMakeLists.txt falls back to $LLAMA_CPP_ROOT when the cache value is empty.
env -u LLAMA_CPP_ROOT cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DLLAMA_CPP_ROOT= ${PACK_CMAKE_ARGS:-} >/dev/null
grep -q "SHERPA_EMBED_ASR_HAS_SHERPA:INTERNAL=1\|sherpa-onnx found" "$BUILD/CMakeCache.txt" 2>/dev/null || true
cmake --build "$BUILD" --parallel >/dev/null
rm -rf "$OUT"
cmake --install "$BUILD" --prefix "$OUT" >/dev/null
rm -rf "$OUT/share"
cp "$ROOT/docs/QUICKSTART.md" "$OUT/QUICKSTART.md"
mkdir -p "$OUT/python"
# Package source too, so `python3 benchmark/asr_bench.py` works with any Python (sys.path has python/).
tar -C "$ROOT/python" --exclude '__pycache__' -cf - sherpa_embed_asr | tar -C "$OUT/python" -xf -
python3 -m pip wheel --no-deps -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
  || python3 -m pip wheel --no-deps --no-build-isolation -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
  || echo "warning: python wheel not built (pip/setuptools missing)" >&2
rm -rf "$ROOT/python/build"

mkdir -p "$OUT/configs" "$OUT/licenses" "$OUT/csharp" "$OUT/docs" "$OUT/benchmark"
cp "$ROOT"/configs/*.json "$ROOT"/configs/*.config "$ROOT/configs/punct_ja_cv.tsv" "$ROOT/configs/punct_ja_conv.bin" \
  "$ROOT/configs/punct_ja_gru.bin" "$ROOT/configs/seibunka_ngram.bin" "$ROOT/configs/seibunka_keep.tsv" \
  "$ROOT/configs/seibunka_ranker.bin" "$OUT/configs/"
cp -a "$ROOT/benchmark/licenses/." "$OUT/licenses/"
cp -a "$ROOT/csharp/SherpaEmbedAsr" "$OUT/csharp/"
cp "$ROOT/README.md" "$OUT/"
cp "$ROOT"/docs/PHASE1[2-9]*.md "$OUT/docs/" 2>/dev/null || true
# user-facing documents (settings, realtime corrections, multichannel input, evaluation)
grep -v '^\s*#' "$ROOT/scripts/dist_docs.txt" | while read -r d; do
  [[ -n "$d" ]] && cp "$ROOT/docs/$d" "$OUT/docs/"
done
# measuring accuracy on one's own recordings (docs/USER_EVAL.md)
mkdir -p "$OUT/scripts"
cp "$ROOT/scripts/eval_user_recordings.py" "$OUT/scripts/"
# Benchmark app sources (no Windows embed; no CC BY-NC samples/).
tar -C "$ROOT/benchmark" --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'samples' \
  --exclude 'tests' -cf - . | tar -C "$OUT/benchmark" -xf -
mkdir -p "$OUT/testdata/fixtures"
for f in sample_16k.wav mic_clip_5s.wav; do
  [[ -f "$ROOT/testdata/fixtures/$f" ]] && cp "$ROOT/testdata/fixtures/$f" "$OUT/testdata/fixtures/"
done
# Launchers (Linux / macOS); Windows uses benchmark/launchers/*.cmd via pack_distro.ps1.
for f in asr-bench.sh asr-bench-console.sh; do
  install -m 755 "$ROOT/benchmark/launchers/$f" "$OUT/$f"
done

if [[ "$WITH_MODELS" == 1 ]]; then
  M="$ROOT/models"
  ASR="sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
  if [[ "$FETCH" == 1 ]]; then
    [[ -f "$M/$ASR/tokens.txt" && -f "$M/silero_vad.int8.onnx" ]] || "$ROOT/scripts/fetch_models.sh"
    python3 "$ROOT/scripts/fetch_text_assets.py" --models "$M" --only seibunka
  fi
  SEG="sherpa-onnx-pyannote-segmentation-3-0"
  mkdir -p "$OUT/models/$ASR" "$OUT/models/$SEG"
  cp "$M/silero_vad.int8.onnx" "$OUT/models/"
  # speaker embedding: the split CAM++ (product default); the whole model only when the split is missing
  if [[ ! -f "$M/campplus_split/campplus_trunk.onnx" ]]; then
    cp "$M/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$OUT/models/"
  fi
  # int8 decoder (default since 0.14: 3 MB instead of 12 MB, CER no worse, docs/DOWNSIZING.md)
  for f in encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.int8.onnx joiner-epoch-99-avg-1.int8.onnx tokens.txt README.md; do
    cp "$M/$ASR/$f" "$OUT/models/$ASR/"
  done
  for f in model.onnx LICENSE README.md; do
    cp "$M/$SEG/$f" "$OUT/models/$SEG/"
  done
  for f in campplus_trunk.onnx campplus_head.onnx; do
    if [[ -f "$M/campplus_split/$f" ]]; then mkdir -p "$OUT/models/campplus_split"; cp "$M/campplus_split/$f" "$OUT/models/campplus_split/"; fi
  done
  # 正文化 (default on): Mozc-derived kana-kanji table (the n-gram is in configs/).
  if [[ -f "$M/seibunka/kana_kanji.tsv" ]]; then
    mkdir -p "$OUT/models/seibunka"
    cp "$M/seibunka/kana_kanji.tsv" "$M/seibunka/NOTICE" "$OUT/models/seibunka/"
    cp "$M/seibunka/NOTICE" "$OUT/licenses/mozc_dictionary_oss.NOTICE.txt"
  else
    echo "warning: kana-kanji table missing (python3 scripts/fetch_text_assets.py --only seibunka) — 正文化 off in the package" >&2
  fi
fi

# Relocatable CPython + benchmark dependencies → runtime/ (asr-bench.sh prefers it).
if [[ "$WITH_RUNTIME" == 1 ]]; then
  CACHE="$ROOT/.cache/python-standalone"
  TGZ="$CACHE/$(basename "$PY_STANDALONE_URL")"
  mkdir -p "$CACHE"
  if [[ ! -f "$TGZ" ]]; then
    curl -fsSL --retry 3 -o "$TGZ.part" "$PY_STANDALONE_URL" \
      || { echo "python-build-standalone download failed: $PY_STANDALONE_URL" >&2; exit 1; }
    mv -f "$TGZ.part" "$TGZ"
  fi
  mkdir -p "$OUT/runtime"
  tar -C "$OUT/runtime" -xzf "$TGZ"       # → runtime/python/{bin,lib}
  RPY="$OUT/runtime/python/bin/python3"
  # numpy from source without BLAS: the manylinux wheels bundle OpenBLAS with libgfortran and
  # libquadmath (LGPL-2.1). The bench does no heavy linear algebra (the C++ engine does the work),
  # so numpy's own lapack_lite (BSD) is enough. Needs a C/C++ compiler (~2 min).
  "$RPY" -m pip install -q --no-warn-script-location --disable-pip-version-check \
    --no-binary numpy -Csetup-args=-Dallow-noblas=true -Csetup-args=-Dblas=none -Csetup-args=-Dlapack=none \
    -r "$ROOT/benchmark/requirements-dist.txt"
  rm -rf "$OUT/runtime/python/share" "$OUT/runtime/python/include"
  # Berkeley DB (Sleepycat license) lives only in the _dbm module; the bench never uses dbm.
  rm -f "$OUT"/runtime/python/lib/python3.*/lib-dynload/_dbm.*
  find "$OUT/runtime" -name '__pycache__' -type d -prune -exec rm -rf {} +
  find "$OUT/runtime/python/lib" -maxdepth 2 -type d -name test -path '*/python3.*/test' -prune -exec rm -rf {} +
  cp "$OUT/runtime/python/lib/python3."*/LICENSE.txt "$OUT/licenses/CPython_LICENSE.txt" 2>/dev/null || true
  mkdir -p "$OUT/licenses/python-runtime"
  cp "$ROOT"/scripts/licenses/python-build-standalone/* "$OUT/licenses/python-runtime/"
fi

# Smoke: the packed folder transcribes with the C++ engine (and 正文化 when bundled).
SMOKE_PY="python3"
[[ -x "$OUT/runtime/python/bin/python3" ]] && SMOKE_PY="$OUT/runtime/python/bin/python3"
if [[ "$WITH_MODELS" == 1 ]]; then
  EXPECT=()
  [[ -f "$OUT/models/seibunka/kana_kanji.tsv" ]] && EXPECT=(--expect-seibunka)
  PYTHONDONTWRITEBYTECODE=1 SHERPA_EMBED_ASR_LIB= "$SMOKE_PY" -I -B "$OUT/benchmark/smoke_engine.py" \
    --root "$OUT" --engine native "${EXPECT[@]}" || { echo "smoke_engine failed on $OUT" >&2; exit 1; }
fi

# Every bundled component must be notice-only (no GPL / LGPL / LFM / espeak-ng / Berkeley DB).
python3 -I "$ROOT/scripts/check_distro_licenses.py" "$OUT"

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
