#!/usr/bin/env bash
# Download Silero VAD + JA ReazonSpeech Zipformer INT8 into ./models
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"
cd "$MODELS"

VAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx"
ASR_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01.tar.bz2"
ASR_DIR="sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"

if [[ ! -f silero_vad.int8.onnx ]]; then
  echo "Fetching Silero VAD int8..."
  curl -L -o silero_vad.int8.onnx "$VAD_URL"
else
  echo "silero_vad.int8.onnx present"
fi

if [[ ! -d "$ASR_DIR" ]]; then
  echo "Fetching JA Zipformer..."
  curl -L -o "${ASR_DIR}.tar.bz2" "$ASR_URL"
  tar xjf "${ASR_DIR}.tar.bz2"
  rm -f "${ASR_DIR}.tar.bz2"
else
  echo "$ASR_DIR present"
fi

# Optional speaker embedding (Phase 3). Band-energy fingerprint is the fallback.
EMB_URL="${ASR_EMB_URL:-}"
if [[ -n "$EMB_URL" ]]; then
  EMB_NAME="$(basename "$EMB_URL")"
  if [[ ! -f "$EMB_NAME" ]]; then
    echo "Fetching speaker embedding: $EMB_NAME"
    curl -L -o "$EMB_NAME" "$EMB_URL"
  fi
else
  echo "Speaker embedding skipped (set ASR_EMB_URL to fetch WeSpeaker/3D-Speaker ONNX)."
  echo "Online diarization still works with band-energy fingerprint fallback."
fi

echo "Models ready under $MODELS"
ls -la "$MODELS"
ls -la "$MODELS/$ASR_DIR" | head
