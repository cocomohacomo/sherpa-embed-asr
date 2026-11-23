# Phase 4 — 非同期 LLM 整形（polish）

> **0.20.0 で削除**（C++ ライブラリも Python も）。`polish_level` は受け付けて無視し、警告 `polish_retired` を出す。
> `asr_polish_available` は常に 0、`asr_polish_request` は常に -1、`ASR_EVENT_POLISHED`（4）は番号だけ予約。
> 外部 LLM は `llm_context` を読む（[LLM_INTERFACE.md](LLM_INTERFACE.md)）。以下は記録として残す。

確定した文字起こしを、手元の小型 LLM で非同期に整形する任意機能。**既定は OFF**（`polish_level: off`）。
特定のモデルには依存しない。llama.cpp で動く GGUF モデルを利用者が用意して有効にする。

## 構成（ASR と完全に分離）

| 経路 | 役割 | 遅延 | イベント |
|------|------|------|----------|
| **ASR（Zipformer + VAD）** | 実時間の認識のみ | ホットパス | `partial`, `final`（＋ `speaker` / `turn`） |
| **LLM（非同期）** | ケバ取り → フィラー除去 → 正文化 → 要約 | ホットパス外（`lazy_unload`） | `polished` / `summary` |

- 画面は Zipformer の `partial` / `final` を即座に出す。整形は後から届く。
- LLM は `asr_engine_push_pcm` / デコードを止めない。失敗しても文字起こしはそのまま（fail-open）。
- 常駐: `polish_residency: lazy_unload`（使わないと `idle_unload_sec` 後にプロセスを止める）。

## 段

| Stage | 内容 |
|-------|------|
| `keba` | ケバ取り（言い直し・重複・途切れの除去） |
| `filler` | フィラー除去（「えー」「あのー」） |
| `normalize` | 正文化（話し言葉 → 書き言葉） |
| `summarize` | 要約（窓内のテキスト。final ごとではない） |

### プリセット（`polish_level`）

| 値 | final ごとの段 | 備考 |
|----|---------------|------|
| `off` | — | ASR のみ（既定） |
| `keba` / `a` | keba | |
| `filler` / `b` | filler | |
| `normalize` / `c` / `seibun` | normalize | |
| `clean` | keba → filler | ライブ向け |
| `formal` | keba → filler → normalize | 書き言葉 |
| `summarize` | — | 窓ごとの要約（`summarize_on_flush` / N final ごと） |

JSON の `polish.stages: ["keba","filler","normalize"]` で段を上書きできる。
要約: `polish.summarize_every_finals`（N final ごと、0 = OFF）、`polish.summarize_on_flush`。

## モデルの用意

- 置き場所: `models/polish/polish.gguf`（`polish.gguf_path` / 環境変数 `ASR_POLISH_GGUF` で変更可）。
- 取得スクリプト（モデルは指定必須。既定のモデルは無い）:
  - Linux / macOS: `ASR_POLISH_GGUF_REPO=<org/repo> ASR_POLISH_GGUF_FILE=<file.gguf> scripts/fetch_polish_model.sh`
  - Windows: `scripts/windows/fetch_polish_model.ps1 -Repo <org/repo> -File <file.gguf>`
  - どちらも llama.cpp の公式バイナリ（≥ b11938）を `tools/llama.cpp/` に置く。
- 日本語の指示に従える 1〜3B 程度の instruct モデル（4bit 量子化で約 1〜2 GB）を想定。

## 実行方式（Windows 優先）

1. **既定:** 公式 `llama-server`（`/v1/chat/completions`）。`lazy_unload` でプロセスを止める。
2. **代替:** `llama-cli` の一回実行、`llama_cpp`（Python wheel が対象モデルに対応している場合）。
3. **別案:** ONNX Runtime（`polish.runtime: onnx`、`polish.onnx_repo` に任意の ONNX 版を指定）。

## 設定（`polish`）

| キー | 既定 | 内容 |
|------|------|------|
| `family` | `llm` | 種別（`llm` のみ） |
| `runtime` | `gguf` | `gguf` / `onnx` |
| `model_id` / `gguf_repo` / `gguf_file` / `onnx_repo` | 空 | 参照用（取得スクリプト・ONNX で使う） |
| `gguf_path` | `models/polish/polish.gguf` | 読み込む GGUF |
| `n_threads` / `n_ctx` | 2 / 2048 | llama.cpp の設定 |
| `idle_unload_sec` | 45 | 使わないときに止めるまでの秒数 |

## 非目標

- 整形の完了を `partial` / `final` の表示条件にしない。
- Zipformer ASR を音声 LLM で置き換えない。
