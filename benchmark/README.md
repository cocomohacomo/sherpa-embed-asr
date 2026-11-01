# Benchmark app（配布セット同梱）

Suite UI（window / console / web）を **whisper-diarization-suite**（MIT）から移植し、
`pipeline_factory` で **asr-sherpa-lfm Zipformer** を駆動します。

## 起動（Windows / 配布セット）

モデル取得後、**リポジトリ直下の起動ファイルをダブルクリック**するか:

```powershell
cd D:\DX\asr-sherpa-lfm   # または dist\asr-sherpa-lfm
.\scripts\windows\fetch_models.ps1
python -m pip install -e .\python
# 任意: wxPython（ウィンドウ版）, sounddevice（マイク）
python -m pip install sounddevice

.\ベンチマーク起動.cmd          # ブラウザ版（推奨ショートカット）
.\asr-bench-web.cmd
.\asr-bench-console.cmd
.\asr-bench.cmd                 # ウィンドウ（wx 無ければコンソール）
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
| `asr_bench.py` | 公式エントリ（Zipformer factory 注入） |
| `zipformer_pipeline.py` | `EngineHost` 向け RealtimePipeline |
| `whisper_diarization_suite/benchmark/` | suite UI（engine/gui/console/server） |
| `whisper_diarization_suite/*.py` | suite 依存の薄いシム |
| `launchers/*.cmd` | 配布ルート用 |
| `licenses/` | MIT / Silero / 第三者注意 |
| `run_benchmark.py` | 軽量 RTF CLI（比較 JSON） |

## ライセンス

- Suite UI / packaging 由来コード: **MIT**（`licenses/SUITE_LICENSE_MIT.txt`）
- Silero VAD: **MIT**
- 3D-Speaker embedding（任意・opt-in）: `licenses/3dspeaker.NOTICE.txt`（Apache-2.0 系）
- suite pyannote 系 ONNX は本製品に不要（使う場合のみ CC BY 4.0）
- **CC BY-NC の samples/ は同梱しない**

## ファイル文字起こし（入力音声）

- 対応例: **WAV / FLAC / OGG / MP3 / AIFF / CAF**（`soundfile` / libsndfile）
- サンプリングレートは **任意**（内部で **16 kHz モノラル**へリサンプル・ダウンミックス）
- 旧実装の「16 kHz WAV のみ」制約は撤廃

## 環境変数

| 変数 | 意味 |
|------|------|
| `ASR_SHERPA_LFM_ROOT` / `WDS_INSTALL_ROOT` | 配布ルート |
| `ASR_ZIPFORMER_MODEL_DIR` | Zipformer モデル dir |
| `ASR_VAD_MODEL` | Silero VAD onnx |
| `ASR_CONFIG` | 明示 ASR JSON（例: `configs/asr_diarization.json`） |
| `ASR_ENABLE_DIARIZATION` | ランチャ既定 `1`（`asr_diarization.json`）。`0` / `--no-diarization` で OFF |
| `ASR_FETCH_EMBEDDING` | `1` で 3D-Speaker ONNX を fetch（opt-in） |
| `OPENVINO_DISABLE_TELEMETRY` | `1`（ランチャが設定） |

Suite UI の話者ラベルは**既定 ON**（句読点モデルも `asr_diarization.json` / `asr_default.json` で ON）。
ASR のみ: `python benchmark/asr_bench.py --no-diarization`。詳細は [docs/PHASE7_DIARIZATION.md](../docs/PHASE7_DIARIZATION.md)。

