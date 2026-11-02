# CI

| ワークフロー | いつ | 内容 |
|---|---|---|
| `smoke.yml` | push / PR | sherpa 無しの C ABI ビルド、Python の構文チェック、モデル不要の単体テスト |
| `nightly-models`（`nightly.yml`） | 毎晩 02:23 JST・手動・`main` への push | 下記 |

## nightly-models
1. pip で `sherpa-onnx==2.0.1` などを入れ、wheel に入っている C API（`sherpa_onnx/include`・`lib`）で C++ をビルド。
2. `scripts/fetch_models.sh`（`ASR_FETCH_EMBEDDING=1`）で Zipformer・Silero VAD・話者埋め込み・pyannote segmentation を取得（キャッシュ）。
3. `python/tests` 全件（実モデルでの Python / C++ の一致テストを含む: `test_native_abi`・`test_native_text_parity`・`test_config_parity`）。
4. `benchmark/tests` 全件（wxPython・PortAudio が無いテストはスキップ）。
5. ReazonSpeech テスト分割 60 発話（`corpus_eval fetch --count 60 --block 20`、キャッシュ）を雑音なし・SNR 10 dB で評価し、
   `configs/ci_quality_gate.json` の基準（CER 上限・「。」 F1 下限・発話外の確定の上限）を下回ったら失敗。結果は artifact `reazon-ci-report`。

## 基準の更新
改善で数値が良くなったら `configs/ci_quality_gate.json` の基準を上げる（コメントに日付と新しい基準値を書く）。
CI の CPU やパッケージの版で数値は 0.1 ポイント程度揺れるので、CER は +1 ポイント、F1 は −3 ポイントの余裕を取っている。

## 手元で同じことをする
```
ASR_FETCH_EMBEDDING=1 bash scripts/fetch_models.sh
SHERPA_ROOT="$(python -c 'import os, sherpa_onnx; print(os.path.dirname(sherpa_onnx.__file__))')"
cmake -S . -B build -DSHERPA_ONNX_ROOT="$SHERPA_ROOT" && cmake --build build --parallel
PYTHONPATH=python python -m unittest discover -s python/tests
(cd benchmark/tests && PYTHONPATH=. python -m pytest -q .)
PYTHONPATH=python python -m sherpa_embed_asr.corpus_eval fetch --count 60 --block 20 --cache .cache/reazon_ci
PYTHONPATH=python python -m sherpa_embed_asr.corpus_eval run --cache .cache/reazon_ci --snr none,10 --per-session 20 --set num_threads_asr=1 --out r.json
PYTHONPATH=python python -m sherpa_embed_asr.corpus_eval gate --report r.json
```
