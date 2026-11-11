#!/usr/bin/env bash
# HF student -> Q8_0 GGUF -> Japanese-vocabulary GGUF the library loads
# (docs/COLAB_DISTILL.md). Usage:
#   distill/export_gguf.sh <hf_model_dir> <out_dir> [name]
# Writes <out_dir>/<name>-Q8_0.gguf and <out_dir>/<name>-ja-Q8_0.gguf.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="${1:?hf model dir}"
OUT="${2:?out dir}"
NAME="${3:-LFM2.5-230M-distill}"
LLAMA_SRC="${LLAMA_CPP_SRC:-$ROOT/tools/llama.cpp-src}"
LLAMA_TAG="${ASR_LLAMA_TAG:-b11998}"
if [[ ! -f "$LLAMA_SRC/convert_hf_to_gguf.py" ]]; then
  git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_SRC" \
    || git clone --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_SRC"
fi
python -m pip install -q "$LLAMA_SRC/gguf-py" sentencepiece
mkdir -p "$OUT"
python "$LLAMA_SRC/convert_hf_to_gguf.py" "$SRC" --outtype q8_0 --outfile "$OUT/$NAME-Q8_0.gguf"
python "$ROOT/scripts/prune_lfm_vocab.py" "$OUT/$NAME-Q8_0.gguf" "$OUT/$NAME-ja-Q8_0.gguf"
ls -lh "$OUT/$NAME-Q8_0.gguf" "$OUT/$NAME-ja-Q8_0.gguf"
