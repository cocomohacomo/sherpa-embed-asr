#!/usr/bin/env bash
# Fetch online JA CER corpora into .eval_cache (gitignored). Not vendored.
# P0: JSUT basic5000, Common Voice JA. P1 TEDx is manual.
#
# Usage:
#   ./scripts/fetch_eval_data.sh [limit] [corpus]
#   ./scripts/fetch_eval_data.sh 50 jsut_basic5000
#   ./scripts/fetch_eval_data.sh 50 common_voice_ja
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CACHE="${ROOT}/.eval_cache"
LIMIT="${1:-50}"
CORPUS="${2:-jsut_basic5000}"

mkdir -p "$CACHE"
cd "$ROOT"

export PYTHONPATH="${ROOT}/python${PYTHONPATH:+:$PYTHONPATH}"

if ! python -c "import datasets" 2>/dev/null; then
  echo "Installing datasets (CER fetch deps; audio is decoded by the native library)…"
  python -m pip install -q 'datasets>=2.14' huggingface_hub
fi

echo "Fetching corpus=${CORPUS} limit=${LIMIT} → ${CACHE}"
python -m sherpa_embed_asr.cer_eval \
  --root "$ROOT" \
  --cache-dir "$CACHE" \
  --corpus "$CORPUS" \
  --limit "$LIMIT" \
  --fetch-only

echo "Done. Cache: $CACHE/$CORPUS"
ls -la "$CACHE/$CORPUS" | head
