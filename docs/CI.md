# CI

| ワークフロー | いつ | 内容 |
|---|---|---|
| `smoke.yml` | push / PR | sherpa 無しの C ABI ビルド、Python の構文チェック、モデル不要の単体テスト |
| `nightly-models`（`nightly.yml`） | 毎晩 02:23 JST・手動・`main` への push | 下記 |

## asr-eval（`asr-eval.yml`）
認識の誤り（CER）を C++ エンジンで測る。手動か、このファイルの変更で動く。放送（ReazonSpeech）・読み上げ（JSUT）・演技（JVNV）の
音声を実行時に取得し、そのまま・背景の話し声・雑音の 9 組で、オプションの組ごとに置換・挿入・脱落を出す。結果は [ASR_SEARCH.md](ASR_SEARCH.md)。

## model-compare（`model-compare.yml`）
日本語の認識モデルを同じ音声で比べる（認識器だけと、`model_dir` で読めるモデルはエンジン全体）。手動か、このファイルの変更で動く。結果は [MODELS.md](MODELS.md)。

## nightly-models
1. pip で `sherpa-onnx==2.0.1` などを入れ、wheel に入っている C API（`sherpa_onnx/include`・`lib`）で C++ をビルド。
2. `.github/actions/models`（3 つのジョブで共通、キャッシュ）で Zipformer・Silero VAD・話者埋め込み（分割した `campplus_split` も）・pyannote segmentation・かな漢字表を用意。
3. `python/tests` 全件（実モデルでの Python / C++ の一致テストを含む: `test_native_abi`・`test_native_text_parity`・`test_config_parity`）。
4. `benchmark/tests` 全件（wxPython・PortAudio が無いテストはスキップ）。
5. ReazonSpeech テスト分割 60 発話（`eval corpus fetch --count 60 --block 20`、キャッシュ）を、`asr_default.json`（句読点モデルあり）で雑音なし・SNR 10 dB で評価し、
   `configs/ci_quality_gate.json` の基準（CER 上限・「。」 F1 下限・発話外の確定の上限）を下回ったら失敗。結果は artifact `reazon-ci-report`。

## tsan（`nightly.yml` の 2 つ目のジョブ）
`-fsanitize=thread` でビルドした `asr_events_jsonl` に、モデル同梱の test_wavs と `multi_spk_synth_16k.wav` を 0.15 秒間隔で
つないだ約 3 分の音声を通す（話者分離 on、製品既定の `parallel_workers=3` = push スレッドと確定ワーカーが並行）。
間隔が VAD の無音閾値より短いので長い発話になり、push スレッドの話者交代探索（FindTurnCut）が確定と並行して走る。
同梱フィクスチャは間が長く、この経路を通らない。`WARNING: ThreadSanitizer: data race` が 1 件でも出たら失敗。
onnxruntime / sherpa-onnx は計装されていないので、その内部は `.github/tsan.supp` で除外している。
REFACTOR_PLAN の B1（埋め込みキャッシュの競合）は、この入力の 6 回繰り返し版でリファクタ前のビルドが 70 件検出し、修正後は 0 件。
続けて `campplus_trunk_smoke --threads 4` で、共有トランクの埋め込み器を 4 スレッドから同時に呼ぶ（B14。結果が 1 スレッドと同一で、競合 0 件が条件）。
最後に `asr_native_check --parallel 3` で、1 つの認識モデルを 3 スレッドから同時に使う（結果が 1 スレッドと同一で、競合 0 件が条件）。

## asan（`nightly.yml` の 3 つ目のジョブ）
`-fsanitize=address,undefined` で C++ 単体テストと、話者分離・途中経過・llm_context をすべて有効にした
`asr_events_jsonl` を実行する。範囲外アクセス・解放後の使用・未定義動作（UBSan）で失敗。リークは onnxruntime 側の
常駐確保が多いので見ない（`detect_leaks=0`）。

## smoke の C++ 単体テスト
`tests/cpp/unit_tests.cpp`（モデル不要）を `ctest` で実行する。区間の文字配分（`SplitByPieces`）と埋め込みキャッシュ。

## リファクタのゴールデン比較（手元）
挙動を変えないリファクタは `scripts/golden_events.py` で前後のイベント列をバイト単位で比べる
（`record <dir>` → 変更 → `compare <dir>`）。CI に固定のゴールデンを置かないのは、ランナーの CPU（AVX2 / AVX-512 / AMX）で
浮動小数の結果がわずかに変わり認識文字が揺れうるため。CI では `test_asr_pool`（直列と並列の一致）が同じ役目を持つ。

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
PYTHONPATH=python python -m sherpa_embed_asr.eval corpus fetch --count 60 --block 20 --cache .cache/reazon_ci
PYTHONPATH=python python -m sherpa_embed_asr.eval corpus run --cache .cache/reazon_ci --snr none,10 --per-session 20 --set num_threads_asr=1 --out r.json
PYTHONPATH=python python -m sherpa_embed_asr.eval corpus gate --report r.json
```
