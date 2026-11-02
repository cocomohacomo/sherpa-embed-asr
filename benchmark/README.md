# Benchmark app（配布セット同梱）

Suite UI（window / console / web）を **whisper-diarization-suite**（MIT）から移植し、
`pipeline_factory` で **sherpa-embed-asr Zipformer** を駆動します。

## 起動（Windows / 配布セット）

配布 zip（`pack_distro.ps1`）には **埋め込み CPython**（`python\python.exe`）と
依存（`requirements-dist.txt`）が入っています。展開したらそのまま:

```powershell
cd dist\sherpa-embed-asr
.\ベンチマーク起動.cmd          # ブラウザ版（推奨）
.\asr-bench-web.cmd
.\asr-bench-console.cmd
.\asr-bench.cmd                 # ウィンドウ（wx 無ければコンソール）
```

開発ツリーから動かす場合:

```powershell
cd D:\DX\sherpa-embed-asr
.\scripts\windows\fetch_models.ps1
C:\py311\python.exe -m pip install -e .\python
# マイク（リアルタイム）には sounddevice が必要。配布 zip の同梱 Python には入済み。
C:\py311\python.exe -m pip install sounddevice
# 任意: wxPython（ウィンドウ版）

.\ベンチマーク起動.cmd
```

| ランチャ | モード |
|----------|--------|
| `ベンチマーク起動.cmd` | → `asr-bench-web.cmd`（ルート用ショートカット） |
| `asr-bench.cmd` | ウィンドウ（wx 無ければコンソール） |
| `asr-bench-console.cmd` | コンソール |
| `asr-bench-web.cmd` | ブラウザ `127.0.0.1` |
| `benchmark\launchers\*.cmd` | 同上（配布セットへもコピー） |

## 構成

| パス | 役割 |
|------|------|
| `asr_bench.py` | 公式エントリ（Zipformer factory 注入。`wds bench` もここへ委譲） |
| `zipformer_pipeline.py` | `EngineHost` 向け RealtimePipeline（`SimulateStreamingAsr` を駆動） |
| `whisper_diarization_suite/benchmark/` | suite UI（engine/gui/console/server） |
| `whisper_diarization_suite/*.py` | suite 依存の薄いシム |
| `launchers/*.cmd` | 配布ルート用。共通の環境設定（モデルパス・同梱 Python）は `_resolve_root.cmd` |
| `run_benchmark.py` / `.ps1` | 軽量 RTF CLI（`compare.json` / `.csv` / `report.html`。既定 CPU） |
| `ui/static/index.html` | `compare.json` のオフラインビューア |
| `licenses/` | MIT / Silero / 第三者注意 |
| `tests/` | ベンチマークのテスト（`cd benchmark/tests && PYTHONPATH=. python -m pytest -q .`） |

精度・速度の評価（CER / DER / ReazonSpeech / 会議セット）はベンチマークアプリではなく
`python -m sherpa_embed_asr.eval`（[docs/EVAL.md](../docs/EVAL.md)）。

## ライセンス

- Suite UI / packaging 由来コード: **MIT**（`licenses/SUITE_LICENSE_MIT.txt`）
- Silero VAD: **MIT**
- 3D-Speaker embedding（任意・opt-in）: `licenses/3dspeaker.NOTICE.txt`（Apache-2.0 系）
- suite pyannote 系 ONNX は本製品に不要（使う場合のみ CC BY 4.0）
- **CC BY-NC の samples/ は同梱しない**

## ファイル文字起こし（入力音声）

- 対応例: **WAV / FLAC / OGG / MP3 / M4A / AAC / AIFF / CAF**（`soundfile` / libsndfile、M4A・AAC・MP4 は PyAV（`av`、FFmpeg 同梱）。無ければ PATH の `ffmpeg`）
- サンプリングレートは **任意**（内部で **16 kHz モノラル**へリサンプル・ダウンミックス）
- 旧実装の「16 kHz WAV のみ」制約は撤廃
- 処理中は **途中テキスト（partial）と確定区間（final）** を `/api/state`・Web/コンソール/ウィンドウへ逐次表示（完了後の最終結果は従来どおり）
  - partial は**音声時計 3 秒・前回の 2 倍の長さになるまで待つ**幾何スケジュールで更新します（確定デコードの約 1 倍以内に抑制）。
    以前は壁時計 0.2 秒ごとに発話全体を再デコードしており、ファイル入力（実時間より高速）では O(発話長²) になって
    遅い PC で RTF が数倍に悪化していました。工程表の「途中表示（partial）」に partial の所要時間と回数が出ます。
  - `ASR_BENCH_FILE_PARTIALS=0` で partial を止め、確定デコードのみの RTF を測れます。

## 用語辞書（Phase 18）

固有名詞・専門用語を CSV（1 行に 1 語）か suite 形式の JSON で渡すと、用語を認識時に優先し（ホットワード、
modified_beam_search）、読みがかなで出たとき・別名・カタカナの書き間違いを用語に直します。

```
用語,読み,別名,重み
クバネティス,くばねてぃす,クーバネティス|kube
高田馬場,たかだのばば
占星学
```

```json
[
  {"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["クーバネティス"]},
  {"term": "高田馬場", "reading": "たかだのばば"}
]
```

| 方法 | 指定 |
|------|------|
| ブラウザ版 | **用語辞書** パネルの入力欄に CSV / JSON を書くか貼り付けて「適用」（ファイルを読み込んで編集も可。エンジンを読み直す）・「解除」 |
| ウィンドウ版 | **用語辞書** タブ（入力欄・ファイルを開く・適用・解除） |
| コンソール版 | メニュー `8) 用語辞書を指定 / 解除`（.json / .csv / .tsv のパス、`+` で直接入力） |
| 起動オプション（全モード） | `python benchmark/asr_bench.py --web --dictionary terms.json --hotwords-score 4` |
| 環境変数 | `ASR_DICTIONARY=terms.json`、`ASR_HOTWORDS_SCORE=4` |
| 置くだけ | `configs/terms.json`（または `terms.csv` / `terms.tsv`）があれば自動で使う |
| RTF CLI | `python benchmark/run_benchmark.py --wav a.wav --dictionary terms.json`（`compare.json` に辞書と件数を記録） |

優先順位: 画面での指定 → 起動オプション → 環境変数 → `configs/terms.json`。ホットワードの強さは 0〜10
（既定 4。用語ごとの重みは長さで自動調整、CSV の 4 列目・JSON の `boost` で上書き。0 は置換・補正のみ）。書き方と評価は `docs/DICTIONARY.md`。辞書の形式が誤っていれば画面にエラーを出し、エンジンは辞書なしで動きます。

## 環境変数

| 変数 | 意味 |
|------|------|
| `SHERPA_EMBED_ASR_ROOT` / `WDS_INSTALL_ROOT` | 配布ルート |
| `ASR_ZIPFORMER_MODEL_DIR` | Zipformer モデル dir |
| `ASR_VAD_MODEL` | Silero VAD onnx |
| `ASR_CONFIG` | 明示 ASR JSON（例: `configs/asr_diarization.json`） |
| `ASR_ENABLE_DIARIZATION` | `1` で話者ラベル ON（`asr_diarization.json`）。**既定 OFF**（ライブラリ仕様） |
| `ASR_FETCH_EMBEDDING` | `1` で 3D-Speaker ONNX を fetch（opt-in） |
| `ASR_DICTIONARY` / `ASR_HOTWORDS_SCORE` | 用語辞書 JSON / ホットワードの強さ（上記） |
| `SHERPA_ONNX_OPENVINO` | `1` で OpenVINO EP（opt-in）。未設定時は CPU |
| `OPENVINO_DISABLE_TELEMETRY` | `1`（ランチャが設定） |

話者ラベルは**既定 OFF**（ライブラリ / CER ゲートと同じ）。有効化: `--diarization` または
`ASR_ENABLE_DIARIZATION=1`。詳細は [docs/PHASE7_DIARIZATION.md](../docs/PHASE7_DIARIZATION.md)。

UI の ASR 実行は **CPU 既定**。GPU/AUTO セレクタは `SHERPA_ONNX_OPENVINO=1` のときのみ表示。

