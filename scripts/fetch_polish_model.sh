#!/usr/bin/env bash
# Download a GGUF model of your choice + llama.cpp (≥b11938) for Phase 4 LLM polish.
# Usage: ASR_POLISH_GGUF_REPO=<hf org/repo> ASR_POLISH_GGUF_FILE=<file.gguf> scripts/fetch_polish_model.sh
#        (or ASR_POLISH_GGUF_URL=<url>). Saved as models/polish/polish.gguf.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT/models/polish"
REPO="${ASR_POLISH_GGUF_REPO:-}"
FILE="${ASR_POLISH_GGUF_FILE:-}"
if [[ -z "${ASR_POLISH_GGUF_URL:-}" && ( -z "$REPO" || -z "$FILE" ) ]]; then
  echo "Set ASR_POLISH_GGUF_REPO and ASR_POLISH_GGUF_FILE (or ASR_POLISH_GGUF_URL); no model is preselected." >&2
  exit 2
fi
URL="${ASR_POLISH_GGUF_URL:-https://huggingface.co/${REPO}/resolve/main/${FILE}}"
LLAMA_TAG="${ASR_LLAMA_TAG:-b11998}"
SKIP_LLAMA="${ASR_SKIP_LLAMA:-0}"
mkdir -p "$OUT_DIR"
OUT="$OUT_DIR/polish.gguf"
if [[ -f "$OUT" && -s "$OUT" ]]; then
  echo "Present: $OUT ($(wc -c < "$OUT") bytes)"
else
  echo "Fetching $URL → $OUT"
  curl -L --fail --retry 3 -o "$OUT" "$URL"
  echo "OK: $OUT"
  ls -lh "$OUT"
fi

if [[ "$SKIP_LLAMA" == "1" ]]; then
  echo "Skip llama.cpp binary (ASR_SKIP_LLAMA=1)"
  exit 0
fi

TOOLS="$ROOT/tools/llama.cpp"
mkdir -p "$TOOLS"
case "$(uname -s)" in
  Linux*)
    ZIP="llama-${LLAMA_TAG}-bin-ubuntu-x64.zip"
    BIN="llama-server"
    ;;
  Darwin*)
    echo "macOS: install llama.cpp ≥${LLAMA_TAG} manually into tools/llama.cpp/"
    exit 0
    ;;
  MINGW*|MSYS*|CYGWIN*)
    ZIP="llama-${LLAMA_TAG}-bin-win-cpu-x64.zip"
    BIN="llama-server.exe"
    ;;
  *)
    echo "Unsupported OS for auto llama.cpp fetch; set ASR_LLAMA_SERVER"
    exit 0
    ;;
esac
if [[ -f "$TOOLS/$BIN" ]]; then
  echo "Present: $TOOLS/$BIN"
  exit 0
fi
ZIP_URL="${ASR_LLAMA_URL:-https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/${ZIP}}"
ZIP_PATH="$TOOLS/$ZIP"
echo "Fetching $ZIP_URL"
curl -L --fail --retry 3 -o "$ZIP_PATH" "$ZIP_URL"
python -c "import zipfile; zipfile.ZipFile(r'$ZIP_PATH').extractall(r'$TOOLS')"
rm -f "$ZIP_PATH"
test -f "$TOOLS/$BIN"
echo "OK: $TOOLS/$BIN"
