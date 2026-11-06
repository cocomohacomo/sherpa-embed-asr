#!/usr/bin/env bash
# Phase 20: JVNV meetings + fair DER/RTF gate (CAM++ host).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
JVNV="${JVNV:-$ROOT/.cache/eval/jvnv}"
MEET="${MEET:-$ROOT/.cache/eval/ja_meet_gate}"
SEED="${SEED:-42}"
FILES="${FILES:-6}"

if [[ ! -f "$JVNV/manifest.json" ]]; then
  python scripts/fetch_jvnv_manifest.py --per-speaker 24 --out "$JVNV"
fi
python scripts/make_ja_meeting_jvnv.py --manifest "$JVNV/manifest.json" \
  --out-dir "$MEET" --files "$FILES" --seed "$SEED"

args=()
for wav in "$MEET"/meet*.wav; do
  stem="${wav%.wav}"
  args+=(--wav "$wav" --rttm "${stem}.rttm")
done
python scripts/eval_der_rtf_gate.py "${args[@]}" \
  --config configs/asr_diarization_der.json \
  --expected-from-rttm \
  --out-dir "$ROOT/.cache/eval_gate/latest"
