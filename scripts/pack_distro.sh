#!/usr/bin/env bash
# Build a self-contained, offline distribution of the C ABI library.
#
#   SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/> \
#     ./scripts/pack_distro.sh [--no-models] [--no-runtime] [--no-fetch] [--no-llm] [--with-llm] [--with-lfm] [--out DIR]
#
# Standalone by default: models (ASR, VAD, diarization, the kana-kanji table of 正文化)
# are collected (scripts/fetch_models.sh / fetch_text_assets.py when missing) and bundled.
# 正文化 itself scores with the character n-gram
# in configs/ (no llama.cpp needed, docs/SEIBUNKA_TINY.md),
# and a relocatable CPython (python-build-standalone) with the benchmark app's dependencies goes
# to runtime/ so ./asr-bench.sh starts the browser UI without a system Python.
# Default: no LLM in the package (the context correction uses the character n-gram). --with-llm packs
# llama.cpp (LLAMA_CPP_ROOT, else .cache/llama_sdk) and llm-jp-3-150m (Apache-2.0, 164 MB) and their licenses.
# --no-llm still means "do not pack the LLM" (no-op unless --with-llm is also passed; --no-llm wins).
# --with-lfm adds LFM2.5-230M-ja (LFM Open License) and llama.cpp, which that model needs.
# PACK_CMAKE_ARGS: extra cmake configure arguments.
#
# System libraries the package uses: glibc / libstdc++ and OpenSSL 3 libcrypto (libcrypto.so.3,
# the encrypted voiceprint store: docs/VOICEPRINT_ENCRYPTION.md). Building needs the OpenSSL
# headers (libssl-dev); without them the pack stops (PACK_ALLOW_NO_CRYPTO=1 to pack anyway: the
# library then refuses to save voiceprints).
#
# Layout (no network, no Python, no LD_LIBRARY_PATH needed at run time):
#   <out>/lib/        libsherpa_embed_asr + bundled sherpa-onnx C API + onnxruntime ($ORIGIN rpath)
#   <out>/bin/        asr_bundle_check, asr_events_jsonl, asr_demo_file, asr_optimize_model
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
WITH_LFM=0
WITH_LLM=0
NO_LLM=0
PY_STANDALONE_URL="${ASR_PY_STANDALONE_URL:-https://github.com/astral-sh/python-build-standalone/releases/download/20241016/cpython-3.11.10+20241016-$(uname -m)-unknown-linux-gnu-install_only_stripped.tar.gz}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-models) WITH_MODELS=0 ;;
    --no-runtime) WITH_RUNTIME=0 ;;
    --no-fetch) FETCH=0 ;;
    --with-lfm) WITH_LFM=1 ;;
    --with-llm) WITH_LLM=1 ;;
    --no-llm) NO_LLM=1 ;;
    --out) OUT="$2"; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -z "${SHERPA_ONNX_ROOT:-}" ]]; then
  echo "SHERPA_ONNX_ROOT must point at sherpa-onnx (include/sherpa-onnx/c-api/c-api.h + lib/)" >&2
  exit 2
fi

if [[ "$NO_LLM" == 1 ]]; then WITH_LLM=0; fi  # --no-llm wins over --with-llm
if [[ "$WITH_LLM" == 1 || "$WITH_LFM" == 1 ]]; then
  if [[ -z "${LLAMA_CPP_ROOT:-}" && -f "$ROOT/.cache/llama_sdk/include/llama.h" ]]; then
    LLAMA_CPP_ROOT="$ROOT/.cache/llama_sdk"
  fi
else
  LLAMA_CPP_ROOT=""  # no llama.cpp / ggml libraries in the package
fi
BUILD="$ROOT/build-dist"
# Extra configure args (e.g. -DFETCHCONTENT_SOURCE_DIR_KISSFFT=<dir> for offline builds, docs/BUILD.md).
_WITH_LLAMA=OFF
[[ -n "${LLAMA_CPP_ROOT:-}" && -f "$LLAMA_CPP_ROOT/include/llama.h" ]] && _WITH_LLAMA=ON
# shellcheck disable=SC2086
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DSHERPA_EMBED_ASR_WITH_LLAMA="${_WITH_LLAMA}" \
  -DLLAMA_CPP_ROOT="${LLAMA_CPP_ROOT:-}" ${PACK_CMAKE_ARGS:-} >/dev/null
HAS_LLAMA=0
[[ "${_WITH_LLAMA}" == ON ]] && HAS_LLAMA=1
if [[ "$HAS_LLAMA" == 0 && ( "$WITH_LLM" == 1 || "$WITH_LFM" == 1 ) ]]; then
  echo "warning: no llama.cpp (LLAMA_CPP_ROOT) — no LLM in the package; the correction uses the n-gram" >&2
fi
# The encrypted voiceprint store needs OpenSSL libcrypto (Windows uses CNG / DPAPI).
if ! grep -q '^OPENSSL_CRYPTO_LIBRARY:FILEPATH=/' "$BUILD/CMakeCache.txt"; then
  if [[ "${PACK_ALLOW_NO_CRYPTO:-0}" == 1 ]]; then
    echo "warning: OpenSSL libcrypto not found: voiceprints cannot be saved in this package" >&2
  else
    echo "OpenSSL libcrypto (headers) not found: install libssl-dev, or PACK_ALLOW_NO_CRYPTO=1" >&2
    exit 1
  fi
fi
# asr_optimize_model (the encoder pre-optimization below) needs onnxruntime beside sherpa-onnx.
grep -q '^SHERPA_EMBED_ASR_ONNXRUNTIME_LIB:FILEPATH=/' "$BUILD/CMakeCache.txt" \
  || echo "warning: onnxruntime not found beside sherpa-onnx: the encoder is shipped unoptimized" >&2
cmake --build "$BUILD" --parallel >/dev/null
rm -rf "$OUT"
cmake --install "$BUILD" --prefix "$OUT" >/dev/null
rm -rf "$OUT/share"
# every shared library and tool must resolve (bundled ones by $ORIGIN, the rest from the system)
for f in "$OUT"/lib/*.so* "$OUT"/bin/*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  if ldd "$f" 2>/dev/null | grep -q "not found"; then
    echo "unresolved libraries in $f:" >&2; ldd "$f" | grep "not found" >&2; exit 1
  fi
done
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
    if [[ "$HAS_LLAMA" == 1 && "$WITH_LLM" == 1 ]]; then
      python3 "$ROOT/scripts/fetch_text_assets.py" --models "$M" --only llm
    fi
    if [[ "$HAS_LLAMA" == 1 && "$WITH_LFM" == 1 ]]; then
      python3 "$ROOT/scripts/fetch_text_assets.py" --models "$M" --only lfm
    fi
  fi
  SEG="sherpa-onnx-pyannote-segmentation-3-0"
  mkdir -p "$OUT/models/$ASR" "$OUT/models/$SEG"
  cp "$M/silero_vad.int8.onnx" "$OUT/models/"
  # speaker embedding: the split CAM++ (product default); the whole model only when the split is missing
  if [[ ! -f "$M/campplus_split/campplus_trunk.onnx" ]]; then
    cp "$M/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$OUT/models/"
  fi
  # int8 decoder (default since 0.14: 3 MB instead of 12 MB, CER no worse, docs/DOWNSIZING.md)
  for f in encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.onnx joiner-epoch-99-avg-1.int8.onnx tokens.txt README.md; do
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
    # only what the engine reads (10.5 → 7.1 MB), verified to load identically (docs/DOWNSIZING.md §6)
    python3 "$ROOT/scripts/prune_kana_kanji.py" "$M/seibunka/kana_kanji.tsv" "$OUT/models/seibunka/kana_kanji.tsv"
    "$BUILD/kana_kanji_check" "$M/seibunka/kana_kanji.tsv" "$OUT/models/seibunka/kana_kanji.tsv" "$ROOT/configs/seibunka_keep.tsv"
    cp "$M/seibunka/NOTICE" "$OUT/models/seibunka/"
    cp "$M/seibunka/NOTICE" "$OUT/licenses/mozc_dictionary_oss.NOTICE.txt"
  else
    echo "warning: kana-kanji table missing (python3 scripts/fetch_text_assets.py --only seibunka) — 正文化 off in the package" >&2
  fi
  # llm-jp-3-150m Q8_0 only with --with-llm (scripts/convert_llmjp_gguf.py).
  if [[ "$HAS_LLAMA" == 1 && "$WITH_LLM" == 1 ]]; then
    if [[ -f "$M/llm/llm-jp-3-150m-Q8_0.gguf" ]]; then
      mkdir -p "$OUT/models/llm"
      cp "$M/llm/llm-jp-3-150m-Q8_0.gguf" "$OUT/models/llm/"
    else
      echo "warning: llm-jp-3-150m missing (python3 scripts/fetch_text_assets.py --only llm) — the correction uses the n-gram" >&2
    fi
  fi
  [[ -f "$OUT/models/llm/llm-jp-3-150m-Q8_0.gguf" ]] || rm -f "$OUT/licenses/llm-jp-3-150m.NOTICE.txt" "$OUT/licenses/Apache-2.0.txt"
  # LFM2.5-230M (--with-lfm): correction_lm=llm;correction_model=models/lfm/LFM2.5-230M-ja-Q8_0.gguf
  if [[ "$HAS_LLAMA" == 1 && "$WITH_LFM" == 1 && -f "$M/lfm/LFM2.5-230M-ja-Q8_0.gguf" ]]; then
    mkdir -p "$OUT/models/lfm"
    cp "$M/lfm/LFM2.5-230M-ja-Q8_0.gguf" "$OUT/models/lfm/"
    if [[ -f "$M/lfm/LICENSE" ]]; then
      cp "$M/lfm/LICENSE" "$OUT/models/lfm/LICENSE"
      cp "$M/lfm/LICENSE" "$OUT/licenses/LFM_Open_License_v1.0.txt"
    fi
  fi
fi

# without llama.cpp: no llama.cpp / ggml / libgomp notices
if [[ "$HAS_LLAMA" == 0 ]]; then
  rm -f "$OUT/licenses/llama_cpp_ggml.LICENSE.txt" "$OUT/licenses/libgomp.NOTICE.txt" "$OUT/licenses/GPL-3.0.txt" \
        "$OUT/licenses/GCC_RUNTIME_LIBRARY_EXCEPTION-3.1.txt" "$OUT/licenses/llm-jp-3-150m.NOTICE.txt" "$OUT/licenses/Apache-2.0.txt"
fi
# GCC OpenMP runtime used by ggml (not on every minimal system); GPL with the runtime exception.
if [[ -f "$OUT/lib/libggml-base.so.0" ]]; then
  GOMP="$(ldd "$OUT/lib/libggml-base.so.0" 2>/dev/null | awk '/libgomp/ {print $3}')"
  [[ -n "$GOMP" && -f "$GOMP" ]] && cp -L "$GOMP" "$OUT/lib/"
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
  "$RPY" -m pip install -q --no-warn-script-location --disable-pip-version-check \
    -r "$ROOT/benchmark/requirements-dist.txt"
  rm -rf "$OUT/runtime/python/share" "$OUT/runtime/python/include"
  find "$OUT/runtime" -name '__pycache__' -type d -prune -exec rm -rf {} +
  find "$OUT/runtime/python/lib" -maxdepth 2 -type d -name test -path '*/python3.*/test' -prune -exec rm -rf {} +
  cp "$OUT/runtime/python/lib/python3."*/LICENSE.txt "$OUT/licenses/CPython_LICENSE.txt" 2>/dev/null || true
fi

# Encoder optimized once by the shipped onnxruntime (same outputs, engine start
# about 30 % shorter: docs/DOWNSIZING.md §5). The file replaces the original;
# on any failure the original stays. The smoke below loads what is shipped.
ENC="$OUT/models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/encoder-epoch-99-avg-1.int8.onnx"
if [[ "$WITH_MODELS" == 1 && -x "$OUT/bin/asr_optimize_model" && -f "$ENC" ]]; then
  if "$OUT/bin/asr_optimize_model" "$ENC" "$ENC.opt" && [[ -s "$ENC.opt" ]]; then
    mv "$ENC.opt" "$ENC"
  else
    rm -f "$ENC.opt"
    echo "warning: encoder not optimized (kept as it is)" >&2
  fi
fi

# Smoke: the packed folder transcribes with the C++ engine (and 正文化 when bundled).
SMOKE_PY="python3"
[[ -x "$OUT/runtime/python/bin/python3" ]] && SMOKE_PY="$OUT/runtime/python/bin/python3"
if [[ "$WITH_MODELS" == 1 ]]; then
  EXPECT=()
  [[ -f "$OUT/models/seibunka/kana_kanji.tsv" ]] && EXPECT=(--expect-seibunka --expect-textcore)
  PYTHONDONTWRITEBYTECODE=1 SHERPA_EMBED_ASR_LIB= "$SMOKE_PY" -I -B "$OUT/benchmark/smoke_engine.py" \
    --root "$OUT" --engine native "${EXPECT[@]}" || { echo "smoke_engine failed on $OUT" >&2; exit 1; }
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
