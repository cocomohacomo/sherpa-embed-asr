# 設定（Python と C++ で 1 つのスキーマ）

エンジンの設定は `python/sherpa_embed_asr/config_schema.json` に一度だけ書く。
Python のハーネス（`AsrHarnessConfig.from_json` / `from_dict`）も C++ エンジン（`config=<json>`）も、
このスキーマで `configs/*.json` を読むので、同じファイルなら同じ設定で動く。

| 項目 | 意味 |
|------|------|
| `key` | 共通の名前（Python `AsrHarnessConfig` のフィールド名） |
| `json` | `configs/*.json` での場所（先に見つかったものを使う。例 `["enable_diarization", "diarization.enabled"]`） |
| `native` | C++ のオプション名（旧名）。無ければ C++ 未対応 |
| `struct` | C の `AsrConfig` のフィールド（モデルのパス・スレッド数など） |
| `python: false` | C++ にだけある項目 |

## 使い方
- Python: `AsrHarnessConfig.from_json("configs/asr_diarization.json")`
- C / C++: `asr_engine_create_ex(&cfg, "config=configs/asr_diarization.json;vad_threshold=0.4")`
  - 設定ファイルの値は `AsrConfig` の値より優先、オプション文字列はさらに優先。
  - オプション名は共通の名前（`vad_min_silence_duration`）でも旧名（`vad_min_silence`）でもよい。
  - モデルのファイル名だけ（`encoder-epoch-99-avg-1.int8.onnx`）は `asr.model_dir` の下として扱う（Python と同じ）。
- C#: `new AsrEngineOptions { ConfigPath = "configs/asr_diarization.json" }`
- 確認: `asr_options_dump(cfg, options, buf, len)` が C++ の解釈結果を JSON で返す。

## 設定を追加するとき
1. `AsrHarnessConfig` にフィールドを足す（型と既定値）。
2. `config_schema.json` に 1 行足す（`json` の場所、C++ でも使うなら `native`）。
3. C++ でも使うなら `EngineOptionsNative`・`ParseOptions`・`DumpOptions`（src/engine.cpp）に足す。

`python/tests/test_config_parity.py` が、スキーマの抜け・C++ だけのオプション・設定ファイルごとの値・既定値の食い違いを検出する。

## C++ が対応していない項目
`parallel_workers`, `partial_growth`, `diarization_backend`, `community1_*`, `diarization_overlap_*`, `polish_residency`
（Python ハーネス専用。テストの `PYTHON_ONLY` で管理）。
