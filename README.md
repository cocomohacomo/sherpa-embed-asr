# asr-sherpa-lfm

Realtime **Japanese** ASR **embedded library**: Silero VAD + sherpa-onnx Zipformer (simulate-streaming), CPU default (OpenVINO opt-in), native-first C ABI → Windows DX / C#.

| | |
|--|--|
| Product path | `D:\DX\asr-sherpa-lfm` ↔ GitHub repo currently **`ASR-sherpa-onnx_LFM2.5`** (product rename target still `asr-sherpa-lfm`) |
| Targets | RTF ≤ 1.2 · CER < 0.1 · ~3.8 GB laptop (i5-10310U / UHD / OpenVINO) |
| Baseline compare | [whisper-diarization-suite](https://github.com/cocomohacomo/whisper-diarization-suite) |

## Phase 5 (this tree)

- Phase 1–2: C ABI + VAD + JA Zipformer + CER gate + target-PC compare harness
- Phase 3: speaker embedding + DER (`python -m asr_sherpa_lfm.der_eval`)
- Phase 4: LFM3 async polish (Python + C ABI `asr_polish_*`; [docs/PHASE4_LFM3_POLISH.md](docs/PHASE4_LFM3_POLISH.md))
- Phase 5: full C# sample (`csharp/AsrSherpaLfm` + `AsrDemo`), `low_mem`, vs-suite ([docs/PHASE5_CSHARP_LOW_MEM.md](docs/PHASE5_CSHARP_LOW_MEM.md))
- Phase 6: Zipformer OpenVINO EP opt-in + static-T encoder spike ([docs/PHASE6_OPENVINO_EP.md](docs/PHASE6_OPENVINO_EP.md))
- **Phase 7**: Diarization 製品化 — bench 話者ラベル + 多話者 fixture + CPU DER ([docs/PHASE7_DIARIZATION.md](docs/PHASE7_DIARIZATION.md))
- **Phase 8**: 過分割抑制 + suite vs embedding 比較 / バッチ suite opt-in ([docs/PHASE8_DER_QUALITY.md](docs/PHASE8_DER_QUALITY.md))
- **Phase 9**: 実会議 JA DER — 合成ミーティング + ローカル suite 同式計測 ([docs/PHASE9_JA_MEETING_DER.md](docs/PHASE9_JA_MEETING_DER.md))

## Quick start

```bash
# Models (not in git)
./scripts/fetch_models.sh

# Python measurement
python -m pip install -e ./python
python -m pip install -e "./python[cer]"
python -m asr_sherpa_lfm.harness testdata/fixtures/sample_16k.wav --root . --provider cpu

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

**Windows target PC** (`D:\DX\asr-sherpa-lfm`) same-machine vs suite:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
.\scripts\windows\compare_vs_suite.ps1 -Wav .\testdata\fixtures\sample_16k.wav -CerEval
```

Windows: [docs/WINDOWS.md](docs/WINDOWS.md). Distro: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md).

## Layout

```text
include/asr_sherpa_lfm/   C ABI
src/                      engine + Phase 3/4 stubs
apps/                     file demo
python/                   RTF / CER / suite harness
benchmark/                suite UI + Zipformer factory + offline viewer
configs/                  ASR JSON (cpu default; OpenVINO opt-in)
scripts/                  fetch_models, pack_distro (+ windows/)
csharp/                   DX P/Invoke + AsrDemo (Phase 5)
```

### CER gate

```bash
./scripts/fetch_eval_data.sh 20 jsut_basic5000
python -m pip install -e "./python[cer]"
python -m asr_sherpa_lfm.cer_eval --corpus jsut_basic5000 --limit 20 --root . --provider cpu \
  --json-out benchmark_out/cer_jsut20.json
```

### Diarization + DER (Phase 7)

```bash
# Embedding ONNX is opt-in (fingerprint fallback if missing)
ASR_FETCH_EMBEDDING=1 ./scripts/fetch_models.sh   # or Windows fetch_models.ps1

python -m asr_sherpa_lfm.harness testdata/fixtures/multi_spk_synth_16k.wav \
  --root . --provider cpu --config configs/asr_diarization.json

# Bench UI with speaker labels
python benchmark/asr_bench.py --console --diarization

# Score online hyp vs RTTM (CPU) + 合算 RTF (ASR+diarization)
python -m asr_sherpa_lfm.der_eval \
  --wav testdata/fixtures/multi_spk_synth_16k.wav \
  --rttm testdata/fixtures/multi_spk_synth_16k.rttm \
  --root . --provider cpu --config configs/asr_diarization.json --regions \
  --json-out benchmark_out/der_multi_spk_synth_cpu.json

# Optional: suite batch diarization only (needs local whisper-suite checkout)
# WHISPER_DIARIZATION_SUITE_ROOT=D:/DX/whisper-suite
python -m asr_sherpa_lfm.der_eval --backend suite \
  --wav "$WHISPER_DIARIZATION_SUITE_ROOT/samples/multispk/dialogue01_180s.wav" \
  --reference-json "$WHISPER_DIARIZATION_SUITE_ROOT/samples/multispk/reference.json" \
  --root . --regions --json-out benchmark_out/cmp_suite_diar_full.json
```

Details / suite DER 定義 / RTF≥1 別案: [docs/PHASE7_DIARIZATION.md](docs/PHASE7_DIARIZATION.md).
品質・suite 比較: [docs/PHASE8_DER_QUALITY.md](docs/PHASE8_DER_QUALITY.md).
実会議 JA DER: [docs/PHASE9_JA_MEETING_DER.md](docs/PHASE9_JA_MEETING_DER.md).

## Known gaps (next phases)

- Phase 2 gate (target PC, JSUT n=20, int8-fp32 + VAD speech_pad): **CER 0.057 / RTF 0.25 — both gates pass**
- OpenVINO: CPU default; opt-in via `build_sherpa_openvino.ps1` +
  `switch_sherpa_ort.ps1 -Mode OpenVino` ([docs/SHERPA_OPENVINO.md](docs/SHERPA_OPENVINO.md),
  [docs/PHASE6_OPENVINO_EP.md](docs/PHASE6_OPENVINO_EP.md))
- Phase 7–9: 話者ラベル + suite 同式 DER + 過分割抑制 + **合算 RTF&lt;1** + JA 多話者
  （合成ミーティング + ローカル dialogue01）で embedding 妥当性を文書化済み。
  残: **ユーザー実会議 WAV+RTTM の本番記録**、suite UI 製品フラグ、配布締め
- Phase 4–6: landed（polish / C# low_mem / OV opt-in ADR）
- Further GitHub rename to product name `asr-sherpa-lfm` (ops follow-up; repo is already `ASR-sherpa-onnx_LFM2.5`)
