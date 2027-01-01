#!/usr/bin/env bash
# Download Silero VAD + JA ReazonSpeech Zipformer INT8 into ./models
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"
cd "$MODELS"

VAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.int8.onnx"
ASR_DIR="$(python3 "$ROOT/scripts/default_model.py" name)"
ASR_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${ASR_DIR}.tar.bz2"

if [[ ! -f silero_vad.int8.onnx ]]; then
  echo "Fetching Silero VAD int8..."
  curl -fL --retry 3 -o silero_vad.int8.onnx "$VAD_URL"
else
  echo "silero_vad.int8.onnx present"
fi

if [[ ! -d "$ASR_DIR" ]]; then
  echo "Fetching JA Zipformer..."
  curl -fL --retry 3 -o "${ASR_DIR}.tar.bz2" "$ASR_URL"
  tar xjf "${ASR_DIR}.tar.bz2"
  rm -f "${ASR_DIR}.tar.bz2"
else
  echo "$ASR_DIR present"
fi

# Phase 7: speaker embedding is opt-in (ASR_FETCH_EMBEDDING=1).
# Band-energy fingerprint remains the fallback when the file is missing.
# CAM++ trained further on Japanese speech (docs/MODEL_LICENSES.md). The thresholds and the
# calibration are chosen for this model: another one (ASR_EMB_URL) is for comparisons.
EMB_DEFAULT_URL="https://github.com/cocomohacomo/sherpa-embed-asr/releases/download/speaker-model-campplus-ja-k2/campplus_ja_k2.onnx"
EMB_DEFAULT_SHA256="7796f2a45a8987f58c49cad3f2278965cebb31c233f56a85535c01e1b22b1b7b"
EMB_URL="${ASR_EMB_URL:-$EMB_DEFAULT_URL}"
EMB_NAME="$(basename "$EMB_URL")"
FETCH_EMB="${ASR_FETCH_EMBEDDING:-0}"
if [[ "$FETCH_EMB" == "1" || "$FETCH_EMB" == "true" || "$FETCH_EMB" == "yes" ]]; then
  if [[ ! -f "$EMB_NAME" ]]; then
    echo "Fetching speaker embedding (opt-in): $EMB_NAME"
    curl -fL --retry 3 -o "$EMB_NAME.part" "$EMB_URL"
    if [[ "$EMB_URL" == "$EMB_DEFAULT_URL" ]]; then
      GOT="$(python3 -c 'import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],"rb").read()).hexdigest())' "$EMB_NAME.part")"
      [[ "$GOT" == "$EMB_DEFAULT_SHA256" ]] || { echo "$EMB_NAME: sha256 $GOT, expected $EMB_DEFAULT_SHA256" >&2; rm -f "$EMB_NAME.part"; exit 1; }
      rm -rf campplus_split # split from the model before this one
    fi
    mv "$EMB_NAME.part" "$EMB_NAME"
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

# Phase 12: pyannote segmentation-3.0 (MIT, ~7 MB) → overlap + aizuchi.
# Runs in pure NumPy (no pip onnxruntime). Fetched with the embedding.
SEG_DIR="sherpa-onnx-pyannote-segmentation-3-0"
SEG_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/${SEG_DIR}.tar.bz2"
FETCH_SEG="${ASR_FETCH_SEGMENTATION:-$FETCH_EMB}"
if [[ "$FETCH_SEG" == "1" || "$FETCH_SEG" == "true" || "$FETCH_SEG" == "yes" ]]; then
  if [[ ! -f "$SEG_DIR/model.onnx" ]]; then
    echo "Fetching pyannote segmentation-3.0 (overlap/aizuchi)..."
    curl -fL --retry 3 -o "${SEG_DIR}.tar.bz2" "$SEG_URL"
    tar xjf "${SEG_DIR}.tar.bz2" "$SEG_DIR/model.onnx" "$SEG_DIR/LICENSE" "$SEG_DIR/README.md"
    rm -f "${SEG_DIR}.tar.bz2"
  else
    echo "$SEG_DIR present"
  fi
else
  echo "Skipping segmentation (set ASR_FETCH_SEGMENTATION=1; overlap/aizuchi off without it)"
fi

echo "Models ready under $MODELS"
ls -la "$MODELS"
ls -la "$MODELS/$ASR_DIR" | head
