#!/usr/bin/env bash
# Phase 2 hook: fetch online JA CER corpora into .eval_cache (gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="${ROOT}/.eval_cache"
mkdir -p "$CACHE"
echo "CER corpora are fetched on demand (not vendored)."
echo "P0: japanese-asr/ja_asr.jsut_basic5000"
echo "P0: japanese-asr/ja_asr.common_voice_8_0"
echo "P1: laboroai/TEDxJP-10K (optional)"
echo "Cache: $CACHE"
echo "Implement huggingface datasets download in Phase 2 (python -m asr_sherpa_lfm.cer_eval)."
