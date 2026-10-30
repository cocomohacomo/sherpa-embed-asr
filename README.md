# asr-sherpa-lfm

Realtime **Japanese** ASR **embedded library**: Silero VAD + sherpa-onnx Zipformer (simulate-streaming), OpenVINO default-on, native-first C ABI → Windows DX / C#.

| | |
|--|--|
| Product path | `D:\DX\asr-sherpa-lfm` ↔ GitHub repo currently **`ASR-sherpa-onnx_LFM2.5`** (product rename target still `asr-sherpa-lfm`) |
| Targets | RTF ≤ 1.2 · CER < 0.1 · ~3.8 GB laptop (i5-10310U / UHD / OpenVINO) |
| Baseline compare | [whisper-diarization-suite](https://github.com/cocomohacomo/whisper-diarization-suite) |

## Phase 3 (this tree)

- Phase 1 MVP: C ABI + VAD + JA Zipformer simulate-streaming, OpenVINO → CPU fallback
- Phase 2: online CER gate + unbounded diarization + target-PC compare harness
- **Speaker embedding fetch**: 3D-Speaker eres2net ONNX via `fetch_models` (fingerprint fallback remains)
- **DER metrics**: suite-mirrored frame DER + region scores; `python -m asr_sherpa_lfm.der_eval`
- Realtime: Zipformer `partial`/`final`. LFM3 async: ケバ取り / フィラー除去 / 正文化 / 要約 (`llama-server` ≥b11938; [docs/PHASE4_LFM3_POLISH.md](docs/PHASE4_LFM3_POLISH.md))

## Quick start

```bash
# Models (not in git)
./scripts/fetch_models.sh

# Python measurement
python -m pip install -e ./python
python -m pip install -e "./python[cer]"
python -m asr_sherpa_lfm.harness testdata/fixtures/sample_16k.wav --root . --provider cpu

# Suite UI benchmark (Zipformer) — window/console/web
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
configs/                  OpenVINO default JSON/config
scripts/                  fetch_models, pack_distro (+ windows/)
csharp/                   DX P/Invoke stub
```

### CER gate

```bash
./scripts/fetch_eval_data.sh 20 jsut_basic5000
python -m pip install -e "./python[cer]"
python -m asr_sherpa_lfm.cer_eval --corpus jsut_basic5000 --limit 20 --root . --provider cpu \
  --json-out benchmark_out/cer_jsut20.json
```

### Diarization + DER (Phase 3)

```bash
# Embedding ONNX is fetched by scripts/fetch_models.sh|.ps1
python -m asr_sherpa_lfm.harness testdata/fixtures/sample_16k.wav \
  --root . --provider cpu --config configs/asr_diarization.json

# Score online hyp turns vs reference RTTM
python -m asr_sherpa_lfm.der_eval \
  --wav path.wav --rttm path.rttm --root . \
  --config configs/asr_diarization.json --regions \
  --json-out benchmark_out/der_sample.json
```

## Known gaps (next phases)

- Phase 2 gate (target PC, JSUT n=20, int8-fp32 + VAD speech_pad): **CER 0.057 / RTF 0.25 — both gates pass**
- OpenVINO: Python `onnxruntime-openvino` EP is installable (`setup_openvino_ort.ps1`);
  **pip sherpa-onnx remains CPU** until rebuilt with OV-enabled ORT (`SHERPA_ONNX_OPENVINO=1`)
- Phase 3: embedding + DER landed; still need multi-speaker JA fixture + official vs-suite DER on laptop
- Phase 4: ASR realtime + LFM3 async (Python + C ABI `asr_polish_*` / llama-server) — not LFM2.5; `docs/PHASE4_LFM3_POLISH.md`
- Phase 5: full C# sample + low_mem + **official** vs-suite numbers from `compare_vs_suite.ps1` on the laptop (cloud/VM figures do not count)
- Further GitHub rename to product name `asr-sherpa-lfm` (ops follow-up; repo is already `ASR-sherpa-onnx_LFM2.5`)
