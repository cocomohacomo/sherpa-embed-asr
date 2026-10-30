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

# Phase 7: speaker embedding is opt-in (ASR_FETCH_EMBEDDING=1).
# Band-energy fingerprint remains the fallback when the file is missing.
EMB_DEFAULT_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
EMB_URL="${ASR_EMB_URL:-$EMB_DEFAULT_URL}"
EMB_NAME="$(basename "$EMB_URL")"
FETCH_EMB="${ASR_FETCH_EMBEDDING:-0}"
if [[ "$FETCH_EMB" == "1" || "$FETCH_EMB" == "true" || "$FETCH_EMB" == "yes" ]]; then
  if [[ ! -f "$EMB_NAME" ]]; then
    echo "Fetching speaker embedding (opt-in): $EMB_NAME"
    curl -L -o "$EMB_NAME" "$EMB_URL"
  else
    echo "$EMB_NAME present"
  fi
else
  if [[ -f "$EMB_NAME" ]]; then
    echo "$EMB_NAME present (opt-in; left as-is)"
  else
    echo "Skipping speaker embedding (set ASR_FETCH_EMBEDDING=1 to fetch $EMB_NAME)"
  fi
fi

echo "Models ready under $MODELS"
ls -la "$MODELS"
ls -la "$MODELS/$ASR_DIR" | head
