#!/usr/bin/env bash
# Build a self-contained, offline distribution of the C ABI library.
#
#   SHERPA_ONNX_ROOT=<sherpa-onnx with include/ + lib/> \
#     ./scripts/pack_distro.sh [--flavor bench|python|lib] [--no-models] [--no-runtime] [--no-fetch] [--out DIR]
#
# Three packages (docs/DISTRIBUTION.md):
#   lib     the C ABI library, its tools, headers, C# bindings, the C example, models and configs
#           (no Python at all)
#   python  lib + the sherpa_embed_asr Python package (source and wheel) for a Python of one's own
#   bench   python + the benchmark app and a relocatable CPython (runtime/) so ./asr-bench.sh starts
#           the browser UI without a system Python (the default, the package of earlier versions)
# Standalone: ASR, VAD and diarization models are collected by fetch_models.sh and bundled. Default packages include the punctuation models (CC BY-SA 4.0) and omit the 正文化 models and IPAdic-derived text assets.
# No in-process LLM: an external LLM reads llm_context (docs/LLM_INTERFACE.md).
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
#   <out>/configs/    product configs + the punctuation models (punct_ja_conv.bin, punct_ja_gru.bin)
#   <out>/csharp/     P/Invoke bindings
#   <out>/lib/cmake/, lib/pkgconfig/   find_package(sherpa_embed_asr) / pkg-config
#   <out>/examples/c/ minimal C consumer (WAV → SRT / JSON / text)
#   <out>/python/     sherpa_embed_asr package + wheel (python, bench)
#   <out>/benchmark/, <out>/runtime/, asr-bench*.sh   the benchmark app (bench)
#   <out>/QUICKSTART.md, <out>/docs/ (scripts/dist_docs.txt), <out>/scripts/eval_user_recordings.py
# and <dist>/sherpa-embed-asr[-lib|-python]-<version>-<os>-<arch>.tar.gz (+ .sha256)
#   <out>/licenses/   third-party notices
#   <out>/sherpa_embed_asr_manifest.json   version + sha256 of every file (install-root marker)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
python3 "$ROOT/scripts/check_licenses.py"
OUT=""
FLAVOR=bench
WITH_MODELS=1
WITH_RUNTIME=1
FETCH=1
# 20260610: _dbm (Berkeley DB) is its own module there and is removed below; older releases
# link Berkeley DB into libpython. Licenses of this runtime: scripts/licenses/python-build-standalone/
# (README.txt); bump both together.
PY_STANDALONE_URL="${ASR_PY_STANDALONE_URL:-https://github.com/astral-sh/python-build-standalone/releases/download/20260610/cpython-3.11.15+20260610-$(uname -m)-unknown-linux-gnu-install_only_stripped.tar.gz}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-models) WITH_MODELS=0 ;;
    --no-runtime) WITH_RUNTIME=0 ;;
    --no-fetch) FETCH=0 ;;
    --flavor) FLAVOR="$2"; shift ;;
    --no-llm) ;;  # accepted: there is no LLM to leave out any more
    --with-llm|--with-lfm) echo "$1: the in-process LLM is retired (docs/LLM_INTERFACE.md: llm_context)" >&2; exit 2 ;;
    --out) OUT="$2"; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done
if [[ -z "${SHERPA_ONNX_ROOT:-}" ]]; then
  echo "SHERPA_ONNX_ROOT must point at sherpa-onnx (include/sherpa-onnx/c-api/c-api.h + lib/)" >&2
  exit 2
fi

case "$FLAVOR" in
  lib) NAME="sherpa-embed-asr-lib"; WITH_PYTHON=0; WITH_BENCH=0; WITH_RUNTIME=0 ;;
  python) NAME="sherpa-embed-asr-python"; WITH_PYTHON=1; WITH_BENCH=0; WITH_RUNTIME=0 ;;
  bench) NAME="sherpa-embed-asr"; WITH_PYTHON=1; WITH_BENCH=1 ;;
  *) echo "--flavor must be bench, python or lib (got $FLAVOR)" >&2; exit 2 ;;
esac
[[ -n "$OUT" ]] || OUT="$ROOT/dist/$NAME"
BUILD="$ROOT/build-dist"
# Extra configure args (e.g. -DFETCHCONTENT_SOURCE_DIR_KISSFFT=<dir> for offline builds, docs/BUILD.md).
# shellcheck disable=SC2086
cmake -S "$ROOT" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release ${PACK_CMAKE_ARGS:-} >/dev/null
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
cmake --install "$BUILD" --prefix "$OUT" --strip >/dev/null  # our targets without symbol tables
rm -rf "$OUT/share"
# every shared library and tool must resolve (bundled ones by $ORIGIN, the rest from the system)
for f in "$OUT"/lib/*.so* "$OUT"/bin/*; do
  [[ -f "$f" && ! -L "$f" ]] || continue
  if ldd "$f" 2>/dev/null | grep -q "not found"; then
    echo "unresolved libraries in $f:" >&2; ldd "$f" | grep "not found" >&2; exit 1
  fi
done
# The oldest Linux the package runs on is the build machine's glibc / libstdc++ (docs/LIBRARY.md):
# measure it from the shipped binaries, record it in the manifest, warn past Ubuntu 22.04.
MIN_GLIBC="$(for f in "$OUT"/lib/*.so* "$OUT"/bin/*; do [[ -f "$f" && ! -L "$f" ]] && objdump -T "$f" 2>/dev/null; done \
  | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sed 's/GLIBC_//' | sort -V | tail -1)"
MIN_GLIBCXX="$(for f in "$OUT"/lib/*.so* "$OUT"/bin/*; do [[ -f "$f" && ! -L "$f" ]] && objdump -T "$f" 2>/dev/null; done \
  | grep -oE 'GLIBCXX_[0-9.]+[0-9]' | sed 's/GLIBCXX_//' | sort -V | tail -1)"
echo "runs on: glibc >= ${MIN_GLIBC:-?}, libstdc++ GLIBCXX >= ${MIN_GLIBCXX:-?}"
if [[ -n "$MIN_GLIBC" && "$(printf '%s\n2.35\n' "$MIN_GLIBC" | sort -V | tail -1)" != "2.35" ]]; then
  echo "warning: needs glibc $MIN_GLIBC (Ubuntu 22.04 has 2.35): build release packages on Ubuntu 22.04 to run there" >&2
fi
export MIN_GLIBC MIN_GLIBCXX
cp "$ROOT/docs/QUICKSTART.md" "$OUT/QUICKSTART.md"
if [[ "$WITH_PYTHON" == 1 ]]; then
  mkdir -p "$OUT/python"
  # Package source too, so `python3 benchmark/asr_bench.py` works with any Python (sys.path has python/).
  tar -C "$ROOT/python" --exclude '__pycache__' -cf - sherpa_embed_asr | tar -C "$OUT/python" -xf -
  python3 -m pip wheel --no-deps -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
    || python3 -m pip wheel --no-deps --no-build-isolation -q "$ROOT/python" -w "$OUT/python" >/dev/null 2>&1 \
    || echo "warning: python wheel not built (pip/setuptools missing)" >&2
  rm -rf "$ROOT/python/build"
fi

mkdir -p "$OUT/configs" "$OUT/licenses" "$OUT/csharp" "$OUT/docs"
cp "$ROOT"/configs/*.json "$ROOT/configs/punct_ja_conv.bin" "$ROOT/configs/punct_ja_gru.bin" "$OUT/configs/"
# CPU ONNX Runtime only: OpenVINO EP libraries of a sherpa-onnx install are not packed
rm -f "$OUT"/lib/libopenvino* "$OUT"/lib/onnxruntime_providers_openvino* "$OUT"/bin/openvino*.dll \
  "$OUT"/bin/onnxruntime_providers_openvino.dll "$OUT"/bin/tbb*.dll
cp -a "$ROOT/licenses/." "$OUT/licenses/"
# The punctuation models are CC BY-SA 4.0 (their notice stays); the 正文化 models and
# IPAdic/Mozc-derived data are not in this package.
rm -f "$OUT/licenses/seibunka_ngram.NOTICE.txt" "$OUT/licenses/mozc_dictionary_oss.NOTICE.txt" "$OUT/licenses/punct_ja_cv.NOTICE.txt"
cp "$ROOT/LICENSE" "$OUT/LICENSE"
cp -a "$ROOT/csharp/SherpaEmbedAsr" "$OUT/csharp/"
cp "$ROOT/README.md" "$OUT/"
cp "$ROOT"/docs/PHASE1[2-9]*.md "$OUT/docs/" 2>/dev/null || true
# user-facing documents (settings, realtime corrections, multichannel input, evaluation)
grep -v '^\s*#' "$ROOT/scripts/dist_docs.txt" | while read -r d; do
  [[ -n "$d" ]] && cp "$ROOT/docs/$d" "$OUT/docs/"
done
if [[ "$WITH_PYTHON" == 1 ]]; then
  # measuring accuracy on one's own recordings (docs/USER_EVAL.md); the engine check of the package
  mkdir -p "$OUT/scripts"
  cp "$ROOT/scripts/eval_user_recordings.py" "$OUT/scripts/"
  cp "$ROOT/benchmark/smoke_engine.py" "$OUT/scripts/"
fi
if [[ "$WITH_BENCH" == 1 ]]; then
  # Benchmark app sources (no Windows embed; no CC BY-NC samples/).
  mkdir -p "$OUT/benchmark"
  tar -C "$ROOT/benchmark" --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'samples' \
    --exclude 'tests' -cf - . | tar -C "$OUT/benchmark" -xf -
  # Launchers (Linux / macOS); Windows uses benchmark/launchers/*.cmd via pack_distro.ps1.
  for f in asr-bench.sh asr-bench-console.sh; do
    install -m 755 "$ROOT/benchmark/launchers/$f" "$OUT/$f"
  done
fi
mkdir -p "$OUT/testdata/fixtures"
for f in README.md sample_16k.wav ja_synth_5s.wav; do
  [[ -f "$ROOT/testdata/fixtures/$f" ]] && cp "$ROOT/testdata/fixtures/$f" "$OUT/testdata/fixtures/"
done

if [[ "$WITH_MODELS" == 1 ]]; then
  M="$ROOT/models"
  ASR="$(python3 "$ROOT/scripts/default_model.py" name)"
  mapfile -t ASR_FILES < <(python3 "$ROOT/scripts/default_model.py" files)
  [[ ${#ASR_FILES[@]} == 4 ]] || { echo "no default speech model" >&2; exit 1; }
  if [[ "$FETCH" == 1 ]]; then
    [[ -f "$M/$ASR/tokens.txt" && -f "$M/silero_vad.int8.onnx" ]] || "$ROOT/scripts/fetch_models.sh"
  fi
  SEG="sherpa-onnx-pyannote-segmentation-3-0"
  mkdir -p "$OUT/models/$ASR" "$OUT/models/$SEG"
  cp "$M/silero_vad.int8.onnx" "$OUT/models/"
  # speaker embedding: the split CAM++ (product default); the whole model only when the split is missing
  if [[ ! -f "$M/campplus_split/campplus_trunk.onnx" ]]; then
    cp "$M/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$OUT/models/"
  fi
  # FP32 decoder (default since 0.18: the int8 one caused the deletions, docs/COVERAGE.md §9)
  for f in "${ASR_FILES[@]}" README.md; do
    cp "$M/$ASR/$f" "$OUT/models/$ASR/"
  done
  for f in model.onnx LICENSE README.md; do
    cp "$M/$SEG/$f" "$OUT/models/$SEG/"
  done
  for f in campplus_trunk.onnx campplus_head.onnx; do
    if [[ -f "$M/campplus_split/$f" ]]; then mkdir -p "$OUT/models/campplus_split"; cp "$M/campplus_split/$f" "$OUT/models/campplus_split/"; fi
  done
  # Restricted IPAdic/Mozc-derived normalization dictionary is intentionally not bundled.
fi
python3 "$ROOT/scripts/check_licenses.py" --package "$OUT"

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
  # The license texts shipped below are for one runtime build: refuse another (ASR_PY_STANDALONE_URL).
  PY_BUILD="$(basename "$PY_STANDALONE_URL" | sed -E 's/^(cpython-[0-9.]+\+[0-9]+)-.*/\1/')"
  grep -qF "$PY_BUILD" "$ROOT/scripts/licenses/python-build-standalone/README.txt" || {
    echo "python runtime $PY_BUILD has no license set: update scripts/licenses/python-build-standalone/ with it" >&2
    exit 1
  }
  tar -C "$OUT/runtime" -xzf "$TGZ"       # → runtime/python/{bin,lib}
  RPY="$OUT/runtime/python/bin/python3"
  # numpy from source without BLAS: the manylinux wheels bundle OpenBLAS with libgfortran
  # (GPL-3.0 + exception) and libquadmath (LGPL-2.1). The bench does no heavy linear algebra
  # (the C++ engine does the work), so numpy's own lapack_lite (BSD) is enough. Needs a C/C++
  # compiler (a few minutes; the built wheel is cached by pip).
  "$RPY" -m pip install -q --no-warn-script-location --disable-pip-version-check \
    --no-binary numpy -Csetup-args=-Dallow-noblas=true -Csetup-args=-Dblas=none -Csetup-args=-Dlapack=none \
    -r "$ROOT/benchmark/requirements-dist.txt"
  rm -rf "$OUT/runtime/python/share" "$OUT/runtime/python/include"
  # Berkeley DB (Sleepycat / AGPL) lives only in the _dbm module; the bench never uses dbm.
  rm -f "$OUT"/runtime/python/lib/python3.*/lib-dynload/_dbm.*
  find "$OUT/runtime" -name '__pycache__' -type d -prune -exec rm -rf {} +
  find "$OUT/runtime/python/lib" -maxdepth 2 -type d -name test -path '*/python3.*/test' -prune -exec rm -rf {} +
  cp "$OUT/runtime/python/lib/python3."*/LICENSE.txt "$OUT/licenses/CPython_LICENSE.txt" 2>/dev/null || true
  # CPython's LICENSE.txt covers CPython only: the libraries linked into this build (OpenSSL,
  # SQLite, Tcl/Tk, libX11 ...) come from the matching full archive's licenses/ folder.
  mkdir -p "$OUT/licenses/python-runtime"
  cp "$ROOT"/scripts/licenses/python-build-standalone/* "$OUT/licenses/python-runtime/"
fi

# Encoder optimized once by the shipped onnxruntime (same outputs, engine start
# about 30 % shorter: docs/DOWNSIZING.md §5). The file replaces the original;
# on any failure the original stays. The smoke below loads what is shipped.
ENC="$OUT/$(python3 "$ROOT/scripts/default_model.py" dir)/$(python3 "$ROOT/scripts/default_model.py" files | head -1)"
if [[ "$WITH_MODELS" == 1 && -x "$OUT/bin/asr_optimize_model" && -f "$ENC" ]]; then
  if "$OUT/bin/asr_optimize_model" "$ENC" "$ENC.opt" && [[ -s "$ENC.opt" ]]; then
    mv "$ENC.opt" "$ENC"
  else
    rm -f "$ENC.opt"
    echo "warning: encoder not optimized (kept as it is)" >&2
  fi
fi

# Smoke: the packed folder transcribes with the C++ engine (and 正文化 when bundled).
if [[ "$WITH_MODELS" == 1 && "$WITH_PYTHON" == 1 ]]; then
  SMOKE_PY="python3"
  [[ -x "$OUT/runtime/python/bin/python3" ]] && SMOKE_PY="$OUT/runtime/python/bin/python3"
  EXPECT=()
  # scripts/smoke_engine.py puts <out>/python first on sys.path: the packed package, not the checkout's
  PYTHONDONTWRITEBYTECODE=1 SHERPA_EMBED_ASR_LIB= "$SMOKE_PY" -I -B "$OUT/scripts/smoke_engine.py" \
    --root "$OUT" --engine native "${EXPECT[@]}" || { echo "smoke_engine failed on $OUT" >&2; exit 1; }
elif [[ "$WITH_MODELS" == 1 ]]; then
  # lib: no Python in the package — the bundled tool transcribes a fixture from outside the tree
  SMOKE_OUT="$(cd / && env -u SHERPA_EMBED_ASR_LIB "$OUT/bin/asr_events_jsonl" "$OUT/testdata/fixtures/ja_synth_5s.wav" \
    --options "emit_partials=0" 2>/dev/null)" || { echo "asr_events_jsonl failed on $OUT" >&2; exit 1; }
  grep -q '"type":"final"' <<<"$SMOKE_OUT" || { echo "no final from asr_events_jsonl on $OUT" >&2; exit 1; }
  echo "engine smoke (lib): $(grep -c '"type":"final"' <<<"$SMOKE_OUT") final(s)"
fi

# What is actually in the folder: notice-only components only (no GPL / LGPL / AGPL / Sleepycat /
# LFM / espeak-ng); scripts/check_licenses.py above checks that the notices are there.
python3 -I "$ROOT/scripts/check_distro_licenses.py" "$OUT"

# Manifest = install-root marker + integrity list.
PV="$(sed -n 's/^project(sherpa_embed_asr VERSION \([0-9.]*\).*/\1/p' "$ROOT/CMakeLists.txt")"
SUF="$(sed -n 's/.*SHERPA_EMBED_ASR_VERSION_STRING="${PROJECT_VERSION}\(-[a-z0-9]*\)".*/\1/p' "$ROOT/CMakeLists.txt")"
VERSION="$PV$SUF"
python3 - "$OUT" "$VERSION" "$WITH_MODELS" "$FLAVOR" <<'PY'
import hashlib, json, os, sys
out, version, with_models, flavor = sys.argv[1], sys.argv[2], sys.argv[3] == "1", sys.argv[4]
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
manifest = {"name": "sherpa-embed-asr", "version": version, "flavor": flavor, "models_included": with_models,
            "license": "MIT",
            "requires": {"glibc": os.environ.get("MIN_GLIBC") or None, "glibcxx": os.environ.get("MIN_GLIBCXX") or None,
                         "libcrypto": "OpenSSL 3 (libcrypto.so.3)"},
            "files": sorted(files, key=lambda f: f["path"])}
with open(os.path.join(out, "sherpa_embed_asr_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1)
print(f"manifest: {len(files)} files, {sum(f['bytes'] for f in files) / 1e6:.0f} MB")
PY

echo "Distro staged at $OUT"
"$OUT/bin/asr_bundle_check" || true

# Release archive (reproducible order, no owner info) + checksum.
ARCHIVE="$(dirname "$OUT")/$NAME-$VERSION-$(uname -s | tr A-Z a-z)-$(uname -m).tar.gz"
tar -C "$(dirname "$OUT")" --sort=name --owner=0 --group=0 --numeric-owner -czf "$ARCHIVE" "$(basename "$OUT")"
(cd "$(dirname "$ARCHIVE")" && sha256sum "$(basename "$ARCHIVE")" > "$(basename "$ARCHIVE").sha256")
echo "Archive: $ARCHIVE ($(du -h "$ARCHIVE" | cut -f1))"
