# sherpa-embed-asr

Realtime **Japanese** ASR **embedded library**: Silero VAD + sherpa-onnx Zipformer (simulate-streaming), CPU default (OpenVINO opt-in), native-first C ABI → Windows DX / C#.

| | |
|--|--|
| Product path | `D:\DX\sherpa-embed-asr` ↔ GitHub repo currently **`sherpa-embed-asr`** (product rename target still `sherpa-embed-asr`) |
| Targets | RTF ≤ 1.2 · CER < 0.1 · ~3.8 GB laptop (i5-10310U / UHD / OpenVINO) |
| Baseline compare | [whisper-diarization-suite](https://github.com/cocomohacomo/whisper-diarization-suite) |

## Phases (this tree)

- Phase 1–2: C ABI + VAD + JA Zipformer + CER gate + target-PC compare harness
- Phase 3: speaker embedding + DER (`python -m sherpa_embed_asr.der_eval`)
- Phase 4: optional async LLM polish (Python + C ABI `asr_polish_*`; [docs/PHASE4_LLM_POLISH.md](docs/PHASE4_LLM_POLISH.md))
- Phase 5: full C# sample (`csharp/SherpaEmbedAsr` + `AsrDemo`), `low_mem`, vs-suite ([docs/PHASE5_CSHARP_LOW_MEM.md](docs/PHASE5_CSHARP_LOW_MEM.md))
- Phase 6: Zipformer OpenVINO EP opt-in + static-T encoder spike ([docs/PHASE6_OPENVINO_EP.md](docs/PHASE6_OPENVINO_EP.md))
- **Phase 7**: Diarization 製品化 — bench 話者ラベル + 多話者 fixture + CPU DER ([docs/PHASE7_DIARIZATION.md](docs/PHASE7_DIARIZATION.md))
- **Phase 8**: 過分割抑制 + suite vs embedding 比較 / バッチ suite opt-in ([docs/PHASE8_DER_QUALITY.md](docs/PHASE8_DER_QUALITY.md))
- **Phase 9**: 実会議 JA DER — 合成ミーティング + ローカル suite 同式計測 ([docs/PHASE9_JA_MEETING_DER.md](docs/PHASE9_JA_MEETING_DER.md))
- **Phase 10**: community-1 移植 + 製品 diar 既定化（Suite checkout 不要）([docs/PHASE10_COMMUNITY1_DEFAULT.md](docs/PHASE10_COMMUNITY1_DEFAULT.md))
- **Phase 11**: 構成検証 + 話者分離パイプライン最適化 — VAD 区間内の話者変化分割・numpy リング・VAD ドリフト修正（実音声 DER 0.73→0.20）([docs/PHASE11_DIAR_PIPELINE_OPT.md](docs/PHASE11_DIAR_PIPELINE_OPT.md))
- **Phase 12**: Suite 上位互換の検証 — 重なり（相手話者付き, NumPy segmentation-3.0）・相槌・`StreamingSession`・単一ネイティブランタイム（DLL 衝突の事前拒否）([docs/PHASE12_SUITE_SUPERSET.md](docs/PHASE12_SUITE_SUPERSET.md))
- **Phase 13**: 捨てない並列ストリーミング — spill、区間間並列（逐次と出力一致）、録音・ジャーナル/復旧・再接続・一時停止・診断・辞書/句読点 ([docs/PHASE13_ZERO_LOSS_PARALLEL.md](docs/PHASE13_ZERO_LOSS_PARALLEL.md))
- **Phase 14**: 長区間の途中確定（遅延 p90 11.5→5.3 s）・C ABI 全移植（Python とイベント完全一致）・CAM++ 埋め込み（実音声 DER 0.128→0.089）・ポーズ考慮句読点モデル ([docs/PHASE14_NATIVE_LATENCY_MODELS.md](docs/PHASE14_NATIVE_LATENCY_MODELS.md))
- **Phase 15**: Reazon ストリーミング CER 改善 — VAD 無音判定 0.25→0.5 s（Reazon test CER 0.119→0.103、削除+置換 0.055→0.046、JSUT 0.083→0.076）([docs/PHASE15_REAZON_STREAMING_CER.md](docs/PHASE15_REAZON_STREAMING_CER.md))
- **Phase 16**: 配布向け — 外部依存なしの自己完結配布（`scripts/pack_distro.sh`、インストールルート自動解決）・話者分離 sticky 修正（実音声 DER 0.110→0.071）・話者交代での即時確定（会議の確定遅延 中央 3.53→1.97 s / p90 5.76→2.50 s）・用語辞書のデコーダバイアス（CER 0.078→0.071、用語再現率 9→39 %）([docs/PHASE16_DISTRIBUTION_LATENCY_TERMS.md](docs/PHASE16_DISTRIBUTION_LATENCY_TERMS.md))
- **Phase 17**: 話者分離オン時の CER 改善 — 区間一括デコード（話者分離オンの Reazon CER 0.156→0.105）・日本語会議評価セット（JVNV 4 話者）・セッション再ラベリング（日本語会議 DER 0.444→0.301、話者別 CER 0.667→0.356）([docs/PHASE17_DIARIZED_CER_JA_MEETING.md](docs/PHASE17_DIARIZED_CER_JA_MEETING.md))
- **Phase 18**: 会議・日常会話向け句読点（対数線形モデル・4 クラス、雑談の文末 F1 0.55→0.87・「？」0→0.74、日本語会議の「、」0.28→0.43）・ベンチマークアプリから用語辞書（ブラウザ/コンソール/CLI/環境変数）([docs/PHASE18_CONVERSATIONAL_PUNCT_BENCH_DICT.md](docs/PHASE18_CONVERSATIONAL_PUNCT_BENCH_DICT.md))
- **Phase 19**: 会議中の話者自動修正（17.6 分の日本語会議で会議中 DER 0.54→0.24）・書き起こしの JSON/SRT/VTT/テキスト書き出しと文字ごとの時刻（Python・C ABI・C#）・配布パッケージ（tar.gz+sha256、CMake/pkg-config、C 利用例、wheel）([docs/PHASE19_LIVE_RELABEL_EXPORT_PACKAGE.md](docs/PHASE19_LIVE_RELABEL_EXPORT_PACKAGE.md)、配布物の使い方は [docs/QUICKSTART.md](docs/QUICKSTART.md))

## Quick start

```bash
# Models (not in git)
./scripts/fetch_models.sh

# Python measurement
python -m pip install -e ./python
python -m pip install -e "./python[cer]"
python -m sherpa_embed_asr.eval rtf testdata/fixtures/sample_16k.wav --root . --provider cpu
# All evaluations: python -m sherpa_embed_asr.eval {rtf,cer,der,corpus,meeting,compare-suite} (docs/EVAL.md)

# Suite UI benchmark (Zipformer) — double-click on Windows:
#   ベンチマーク起動.cmd  /  asr-bench-web.cmd  /  asr-bench-console.cmd
python benchmark/asr_bench.py --console
# Lightweight RTF CLI
python benchmark/run_benchmark.py --wav testdata/fixtures/sample_16k.wav --root . --provider cpu

# Native ABI shell (full ASR needs sherpa-onnx C API / SHERPA_ONNX_ROOT)
cmake -S . -B build && cmake --build build --parallel

# Stage 配布セット
./scripts/pack_distro.sh
```

**Windows target PC** (`D:\DX\sherpa-embed-asr`) same-machine vs suite:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
.\scripts\windows\compare_vs_suite.ps1 -Wav .\testdata\fixtures\sample_16k.wav -CerEval
```

Windows: [docs/WINDOWS.md](docs/WINDOWS.md). Distro: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md).

Bench engine: Python (default) or the C++ library — `ASR_ENGINE=native` / `--engine native` ([docs/ENGINE.md](docs/ENGINE.md)).

## Layout

```text
include/sherpa_embed_asr/   C ABI
src/                      engine + Phase 3/4 stubs
apps/                     file demo
python/                   Python engine (sherpa_embed_asr/pipeline/) + eval commands (docs/EVAL.md)
benchmark/                bench app (suite UI + Zipformer pipeline), run_benchmark.py, offline viewer
configs/                  ASR JSON presets: overrides only; defaults in config_schema.json (docs/CONFIG.md)
scripts/                  fetch_models, pack_distro (+ windows/)
csharp/                   DX P/Invoke + AsrDemo (Phase 5)
```

### CER gate

```bash
./scripts/fetch_eval_data.sh 20 jsut_basic5000
python -m pip install -e "./python[cer]"
python -m sherpa_embed_asr.eval cer --corpus jsut_basic5000 --limit 20 --root . --provider cpu \
  --json-out benchmark_out/cer_jsut20.json
```

### Diarization + DER (Phase 7–10)

```bash
# Product diar default = embedding (Phase 8). community-1 is opt-in.
# Embedding + pyannote segmentation-3.0 (overlap/aizuchi; NumPy, no pip ORT)
ASR_FETCH_EMBEDDING=1 ./scripts/fetch_models.sh
# Optional vendored community-1 models (batch / experimental E2E):
# ASR_FETCH_COMMUNITY1=1 ./scripts/fetch_models.sh
# pip install -e "./python[diarization]"

python -m sherpa_embed_asr.eval rtf testdata/fixtures/multi_spk_synth_16k.wav \
  --root . --provider cpu --config configs/asr_diarization.json

# Bench UI (speaker labels + punctuation ON by default)
python benchmark/asr_bench.py --console
# ASR-only (no diarization): python benchmark/asr_bench.py --console --no-diarization

# Product E2E (embedding)
python -m sherpa_embed_asr.eval der --backend embedding \
  --wav testdata/fixtures/multi_spk_synth_16k.wav \
  --rttm testdata/fixtures/multi_spk_synth_16k.rttm \
  --root . --provider cpu --config configs/asr_diarization.json --regions \
  --json-out benchmark_out/der_multi_spk_synth_cpu.json

# Opt-in: vendored community-1 batch (no Suite checkout)
python -m sherpa_embed_asr.eval der --backend community1 \
  --wav testdata/fixtures/multi_spk_synth_16k.wav \
  --rttm testdata/fixtures/multi_spk_synth_16k.rttm \
  --root . --regions

# Legacy: external suite checkout
# WHISPER_DIARIZATION_SUITE_ROOT=D:/DX/whisper-suite
python -m sherpa_embed_asr.eval der --backend suite ...
```

Details: [docs/PHASE7_DIARIZATION.md](docs/PHASE7_DIARIZATION.md) ·
[docs/PHASE8_DER_QUALITY.md](docs/PHASE8_DER_QUALITY.md) ·
[docs/PHASE9_JA_MEETING_DER.md](docs/PHASE9_JA_MEETING_DER.md) ·
Phase 10 結論: [docs/PHASE10_COMMUNITY1_DEFAULT.md](docs/PHASE10_COMMUNITY1_DEFAULT.md).

## Known gaps (next phases)

- Phase 2 gate (target PC, JSUT n=20, int8-fp32 + VAD speech_pad): **CER 0.057 / RTF 0.25 — both gates pass**
- OpenVINO: CPU default; opt-in via `build_sherpa_openvino.ps1` +
  `switch_sherpa_ort.ps1 -Mode OpenVino` ([docs/SHERPA_OPENVINO.md](docs/SHERPA_OPENVINO.md),
  [docs/PHASE6_OPENVINO_EP.md](docs/PHASE6_OPENVINO_EP.md))
- Phase 10: community-1 **batch / diar_turns** は DER≈0.11 だが、製品
  **ASR 割当** E2E では embedding≈0.35 と同等〜悪化のため **既定は embedding**。
  残: ライブ割当の改善検討、**ユーザー実会議 WAV+RTTM**、UI フラグ
- Phase 4–6: landed（polish / C# low_mem / OV opt-in ADR）
- Further GitHub rename to product name `sherpa-embed-asr` (ops follow-up; repo is already `sherpa-embed-asr`)
