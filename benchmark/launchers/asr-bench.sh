#!/usr/bin/env bash
# sherpa-embed-asr ベンチマーク（ブラウザ版）。配布物のルート、または benchmark/launchers/ から起動。
#   ./asr-bench.sh [--port 8765] [--no-seibunka] [--correction] [--session-terms] [--deletion-guard] ...
# 同梱の runtime/python があればそれを、無ければ python3 を使う。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$HERE"
[[ -f "$ROOT/benchmark/asr_bench.py" ]] || ROOT="$(cd "$HERE/../.." && pwd)"
[[ -f "$ROOT/benchmark/asr_bench.py" ]] || { echo "benchmark/asr_bench.py not found from $HERE" >&2; exit 1; }
PY="python3"
[[ -x "$ROOT/runtime/python/bin/python3" ]] && PY="$ROOT/runtime/python/bin/python3"
export SHERPA_EMBED_ASR_ROOT="$ROOT" WDS_INSTALL_ROOT="$ROOT" OPENVINO_DISABLE_TELEMETRY=1
export ASR_ZIPFORMER_MODEL_DIR="$ROOT/models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
export ASR_VAD_MODEL="$ROOT/models/silero_vad.int8.onnx"
cd "$ROOT"
MODE="--web"
[[ "$(basename "$0")" == asr-bench-console.sh ]] && MODE="--console"
exec "$PY" "$ROOT/benchmark/asr_bench.py" "$MODE" "$@"
