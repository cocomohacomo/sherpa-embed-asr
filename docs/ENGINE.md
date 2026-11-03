# エンジンを C++ に一本化する計画（段階的）

いまは同じエンジンを 2 つ持っている。

| | 使っているところ | 規模 |
|---|---|---|
| C++（`src/`、C ABI `asr_c_api.h`） | C#、配布ライブラリ、`asr_events_jsonl` | 約 7,600 行 |
| Python（`sherpa_embed_asr.pipeline` ほか） | ベンチアプリ（4 つのランチャー）、評価コマンド | 約 7,900 行 |

新しい機能は両方に書き、一致テスト（`test_native_abi.py` ほか）で同じ結果を確かめてきた。
製品のエンジンを C++ 1 つにし、Python は研究用の参照実装として残す。

## 段階
1. **（実装済み）** `sherpa_embed_asr.native_engine.NativeStreamingAsr`: C ABI の上に、Python エンジン
   （`SimulateStreamingAsr`）と同じ使い方・同じイベントの層を置く。ベンチアプリは
   `ASR_ENGINE=native` または `--engine native` で C++ エンジンを使う（既定は python のまま）。
2. 目標機で両方を比べ、問題がなければベンチアプリの既定を native にする。
3. Python エンジンは参照実装として凍結する（新機能は C++ に入れる。一致テストは残す）。
   製品で必要な Python だけの機能は、先に C ABI へ移す。

## 段階 1 の内容
- 設定は同じ `AsrHarnessConfig`（`config_schema.json` の `native` / `struct` で C++ に渡す）。
  C++ に無い設定（`parallel_workers`、LLM 連携、community-1、埋め込みの混ざりによる重なり検出など）は無視し、
  既定と違うものは `engine_ready` イベントの `native_ignored` に出す。
- イベントは Python エンジンと同じ形（final / partial / speaker / turn / overlap / speaker_relabel）。
  C++ が区間ごとに出す振り直しは 1 つの `speaker_relabel` にまとめ、確定の `overlap_ranges` も埋める。
- C ABI に追加: `asr_engine_set_options`（実行中に変えられるのは途中経過の設定だけ。ベンチはライブ録音で
  途中経過を止め、ファイルで戻す）、`asr_engine_stats_json`（ASR・話者分離・句読点の処理時間）。
- Windows: native では、ベンチ起動時の `sherpa_onnx` wheel の onnxruntime の先読み（`dll_guard`）をしない。
  `sherpa_embed_asr.dll` が同じフォルダの sherpa-onnx / onnxruntime を読む（同名 DLL は先に読んだ方が勝つため）。
- ライブラリの場所: `SHERPA_EMBED_ASR_LIB`、無ければインストール先の `bin` / `lib`、開発中は `build/`。

## 確認
- Python エンジンとイベントが一致: 話者分離 ON / OFF、途中経過 ON / OFF、重なりのある 13 人の会議
  （`python/tests/test_native_engine.py`）。
- ベンチアプリのテスト 88 件が `ASR_ENGINE=native` でも通る。

## 未対応（段階 2 以降）
- C# の `AsrEngine` に `asr_engine_set_options` / `asr_engine_stats_json` を足す。
- Python だけの機能の移植（LLM 連携の出力 `llm_context` など）。
