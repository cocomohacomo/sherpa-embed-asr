#!/usr/bin/env bash
# Cross-build a Windows x64 offline distribution from Linux (MinGW-w64).
#
#   ./scripts/pack_distro_windows_cross.sh [--no-models] [--out DIR]
#
# Downloads sherpa-onnx win-x64 shared (if missing), builds sherpa_embed_asr.dll,
# stages the same layout as scripts/windows/pack_distro.ps1, and writes:
#   dist/sherpa-embed-asr-<version>-windows-x64.zip (+ .sha256)
#
# Requires: cmake, curl, g++-mingw-w64-x86-64, mingw-w64-tools (gendef/dlltool).
# Optional: cabextract / 7z to embed VC++ runtime DLLs beside bin\.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/dist/sherpa-embed-asr-windows"
WITH_MODELS=1
SHERPA_VER="${SHERPA_ONNX_WIN_VERSION:-1.12.23}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-models) WITH_MODELS=0 ;;
    --out) OUT="$2"; shift ;;
    *) echo "unknown arg $1" >&2; exit 2 ;;
  esac
  shift
done

need() { command -v "$1" >/dev/null || { echo "missing: $1" >&2; exit 2; }; }
need cmake
need curl
need x86_64-w64-mingw32-g++
need gendef
need x86_64-w64-mingw32-dlltool
need zip

TP="$ROOT/third_party"
mkdir -p "$TP"
# "-no-tts": the default 1.x release statically links espeak-ng (GPL-3.0) for TTS, which this
# library never uses (scripts/check_distro_licenses.py rejects it).
ARCHIVE="sherpa-onnx-v${SHERPA_VER}-win-x64-shared-no-tts.tar.bz2"
URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_VER}/${ARCHIVE}"
SROOT="$TP/sherpa-onnx-v${SHERPA_VER}-win-x64-shared-no-tts"

if [[ ! -f "$SROOT/include/sherpa-onnx/c-api/c-api.h" ]]; then
  if [[ ! -f "$TP/$ARCHIVE" ]]; then
    echo "Downloading $URL"
    curl -L --fail --retry 4 --retry-delay 4 -o "$TP/$ARCHIVE" "$URL"
  fi
  tar -xjf "$TP/$ARCHIVE" -C "$TP"
fi

# MinGW cannot link MSVC .lib; build an import library from the DLL.
if [[ ! -f "$SROOT/lib/libsherpa-onnx-c-api.dll.a" ]]; then
  (
    cd "$SROOT/lib"
    gendef sherpa-onnx-c-api.dll >/dev/null
    x86_64-w64-mingw32-dlltool -d sherpa-onnx-c-api.def \
      -l libsherpa-onnx-c-api.dll.a -D sherpa-onnx-c-api.dll
  )
fi

export SHERPA_ONNX_ROOT="$SROOT"
BUILD="$ROOT/build-dist-windows"
# Include SHERPA_ONNX_ROOT in the MinGW find root so find_library(NO_DEFAULT_PATH)
# can resolve libsherpa-onnx-c-api.dll.a under third_party/.
cmake -S "$ROOT" -B "$BUILD" \
  -DCMAKE_TOOLCHAIN_FILE="$ROOT/cmake/mingw-w64-x86_64.cmake" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_FIND_ROOT_PATH="$SROOT;/usr/x86_64-w64-mingw32" \
  -DSHERPA_ONNX_ROOT="$SROOT"
grep -q "SHERPA_ONNX_C_API_LIB:FILEPATH=.*sherpa" "$BUILD/CMakeCache.txt" \
  || { echo "sherpa-onnx not found for Windows cross build" >&2; exit 1; }
cmake --build "$BUILD" --parallel

rm -rf "$OUT"
cmake --install "$BUILD" --prefix "$OUT"
rm -rf "$OUT/share"

# Windows layout: runtime DLLs live in bin\ (see CMakeLists WIN32 install).
mkdir -p "$OUT/bin"
# Ensure ORT / sherpa C API / providers sit next to sherpa_embed_asr.dll.
for f in sherpa-onnx-c-api.dll onnxruntime.dll onnxruntime_providers_shared.dll; do
  if [[ -f "$SROOT/lib/$f" ]]; then
    cp -f "$SROOT/lib/$f" "$OUT/bin/"
  elif [[ -f "$SROOT/bin/$f" ]]; then
    cp -f "$SROOT/bin/$f" "$OUT/bin/"
  fi
done
# Drop MinGW/MSVC import scaffolding that cmake install may have copied.
rm -f "$OUT/bin"/*.a "$OUT/bin"/*.def "$OUT/bin"/*.lib \
  "$OUT/bin"/libsherpa-onnx-c-api.dll 2>/dev/null || true
# Canonical DLL name for C# P/Invoke (MinGW PREFIX "" emits sherpa_embed_asr.dll).
if [[ -f "$OUT/bin/libsherpa_embed_asr.dll" && ! -f "$OUT/bin/sherpa_embed_asr.dll" ]]; then
  mv "$OUT/bin/libsherpa_embed_asr.dll" "$OUT/bin/sherpa_embed_asr.dll"
fi
# MinGW pthread (posix threads toolchain). Prefer static link; always ship
# the DLL as a safety net so bin\ is self-contained on a stock Windows PC.
wp="/usr/x86_64-w64-mingw32/lib/libwinpthread-1.dll"
if [[ -f "$wp" ]]; then
  cp -f "$wp" "$OUT/bin/"
fi

# VC++ runtime: pack_distro.ps1 copies vcruntime140/msvcp140 from the Visual Studio
# redist folder when packing on Windows. Cross-packing cannot legally/ reliably extract those from
# the Burn bootstrapper here — require the PC to have
# "Microsoft Visual C++ 2015–2022 Redistributable (x64)" installed (onnxruntime
# already depends on it). Native Windows packs still embed the DLLs.
cat > "$OUT/bin/README_VC_REDIST.txt" <<'EOF'
onnxruntime.dll needs the Microsoft Visual C++ 2015–2022 Redistributable (x64).
Install from https://aka.ms/vs/17/release/vc_redist.x64.exe if missing.
The benchmark launchers check for it and offer to open that installer.
When packing on Windows with scripts/windows/pack_distro.ps1, those DLLs are
copied next to this folder automatically.
EOF

mkdir -p "$OUT/configs" "$OUT/licenses" "$OUT/csharp" "$OUT/docs" "$OUT/benchmark"
cp "$ROOT"/configs/*.json \
  "$ROOT/configs/punct_ja_cv.tsv" "$ROOT/configs/punct_ja_conv.bin" "$ROOT/configs/punct_ja_gru.bin" \
  "$ROOT/configs/seibunka_ngram.bin" "$ROOT/configs/seibunka_keep.tsv" "$ROOT/configs/seibunka_ranker.bin" "$OUT/configs/"
cp -a "$ROOT/licenses/." "$OUT/licenses/"
cp "$ROOT/LICENSE" "$OUT/LICENSE"
cp -a "$ROOT/csharp/SherpaEmbedAsr" "$OUT/csharp/"
cp "$ROOT/README.md" "$ROOT/docs/QUICKSTART.md" "$OUT/"
cp "$ROOT"/docs/PHASE1[2-9]*.md "$OUT/docs/" 2>/dev/null || true
grep -v '^\s*#' "$ROOT/scripts/dist_docs.txt" | while read -r d; do
  [[ -n "$d" ]] && cp "$ROOT/docs/$d" "$OUT/docs/"
done
mkdir -p "$OUT/scripts"
cp "$ROOT/scripts/eval_user_recordings.py" "$OUT/scripts/"
# Benchmark sources + launchers (embed CPython is Windows-native pack only).
rsync -a --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'samples' \
  --exclude 'tests' "$ROOT/benchmark/" "$OUT/benchmark/"
for cmd in asr-bench.cmd asr-bench-console.cmd asr-bench-web.cmd ベンチマーク起動.cmd; do
  [[ -f "$ROOT/$cmd" ]] && cp "$ROOT/$cmd" "$OUT/"
done
mkdir -p "$OUT/testdata/fixtures"
for f in README.md sample_16k.wav ja_synth_5s.wav; do
  [[ -f "$ROOT/testdata/fixtures/$f" ]] && cp "$ROOT/testdata/fixtures/$f" "$OUT/testdata/fixtures/"
done
cat > "$OUT/BENCH_README.md" <<'EOF'
# ベンチマークアプリ（クロス配布）

この zip は Linux 上の MinGW クロスパックです。埋め込み Python は
`scripts/windows/pack_distro.ps1`（Windows 実機）の成果物に同梱されます。

起動にはシステム Python 3.10+ と `pip install -r benchmark/requirements-dist.txt`
および `pip install --no-deps` で配布内の harness（またはリポジトリの `python/`）が必要です。

認識モデルのエンコーダは事前最適化していません（エンジンの起動が約 3 割長い）。Windows で
`bin\asr_optimize_model.exe models\...\encoder-epoch-99-avg-1.int8.onnx enc.opt` を実行し、
できたファイルで置き換えると短くなります（出力は同じ）。
EOF

if [[ "$WITH_MODELS" == 1 ]]; then
  M="$ROOT/models"
  ASR="sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
  SEG="sherpa-onnx-pyannote-segmentation-3-0"
  mkdir -p "$OUT/models/$ASR" "$OUT/models/$SEG"
  cp "$M/silero_vad.int8.onnx" "$OUT/models/"
  # speaker embedding: the split CAM++ (product default); the whole model only when the split is missing
  if [[ -f "$M/campplus_split/campplus_trunk.onnx" ]]; then
    mkdir -p "$OUT/models/campplus_split"
    cp "$M/campplus_split/campplus_trunk.onnx" "$M/campplus_split/campplus_head.onnx" "$OUT/models/campplus_split/"
  else
    cp "$M/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$OUT/models/"
  fi
  for f in encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.onnx \
           joiner-epoch-99-avg-1.int8.onnx tokens.txt README.md; do
    cp "$M/$ASR/$f" "$OUT/models/$ASR/"
  done
  for f in model.onnx LICENSE README.md; do
    cp "$M/$SEG/$f" "$OUT/models/$SEG/"
  done
  # 正文化 (default on): Mozc-derived kana-kanji table (the n-gram is in configs/)
  if [[ -f "$M/seibunka/kana_kanji.tsv" ]]; then
    mkdir -p "$OUT/models/seibunka"
    # only what the engine reads (10.5 -> 7.1 MB) as the native packs do, checked with a
    # Linux build of kana_kanji_check (the cross build's is a Windows .exe); without one,
    # the full table (same results, 3 MB larger)
    CHECK="$ROOT/build/kana_kanji_check"
    if [[ -x "$CHECK" ]] && python3 "$ROOT/scripts/prune_kana_kanji.py" "$M/seibunka/kana_kanji.tsv" "$OUT/models/seibunka/kana_kanji.tsv" \
        && "$CHECK" "$M/seibunka/kana_kanji.tsv" "$OUT/models/seibunka/kana_kanji.tsv" "$ROOT/configs/seibunka_keep.tsv"; then
      :
    else
      echo "note: kana-kanji table not pruned (no Linux build/kana_kanji_check, or the check failed): full table packed" >&2
      cp "$M/seibunka/kana_kanji.tsv" "$OUT/models/seibunka/"
    fi
    cp "$M/seibunka/NOTICE" "$OUT/models/seibunka/"
    cp "$M/seibunka/NOTICE" "$OUT/licenses/mozc_dictionary_oss.NOTICE.txt"
  else
    echo "warning: kana-kanji table missing (python3 scripts/fetch_text_assets.py --only seibunka) — 正文化 off in the package" >&2
  fi
  # The encoder is not pre-optimized here (bin\asr_optimize_model.exe runs on Windows only):
  # pack on Windows with scripts/windows/pack_distro.ps1 for the shorter engine start.
  echo "note: encoder not pre-optimized in a cross pack (docs/DOWNSIZING.md §5)" >&2
fi

# What is actually in the folder: notice-only components only (no GPL / LGPL / espeak-ng).
python3 -I "$ROOT/scripts/check_distro_licenses.py" "$OUT"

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
        rel = os.path.relpath(p, out).replace(os.sep, "/")
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                h.update(block)
        files.append({"path": rel, "bytes": os.path.getsize(p), "sha256": h.hexdigest()})
manifest = {
    "name": "sherpa-embed-asr",
    "version": version,
    "platform": "windows-x64",
    "models_included": with_models,
    "files": sorted(files, key=lambda f: f["path"]),
}
with open(os.path.join(out, "sherpa_embed_asr_manifest.json"), "w", encoding="utf-8") as fh:
    json.dump(manifest, fh, indent=1)
print(f"manifest: {len(files)} files, {sum(f['bytes'] for f in files) / 1e6:.0f} MB")
PY

# Zip uses a stable top-level folder name matching the native Windows packer.
STAGE_PARENT="$(dirname "$OUT")"
STAGE_NAME="sherpa-embed-asr"
STAGE_LINK="$STAGE_PARENT/$STAGE_NAME"
rm -rf "$STAGE_LINK"
# Prefer hardlink/copy tree under the canonical name for the archive root.
cp -a "$OUT" "$STAGE_LINK"
ZIP="$STAGE_PARENT/sherpa-embed-asr-$VERSION-windows-x64.zip"
rm -f "$ZIP"
(
  cd "$STAGE_PARENT"
  zip -qr "$(basename "$ZIP")" "$STAGE_NAME"
)
(cd "$STAGE_PARENT" && sha256sum "$(basename "$ZIP")" > "$(basename "$ZIP").sha256")
echo "Distro staged at $OUT"
echo "Archive: $ZIP ($(du -h "$ZIP" | cut -f1))"
ls -lah "$OUT/bin" | head -40
