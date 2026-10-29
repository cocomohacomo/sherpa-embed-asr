# asr-sherpa-lfm

Realtime **Japanese** ASR **embedded library**: Silero VAD + sherpa-onnx Zipformer (simulate-streaming), OpenVINO default-on, native-first C ABI → Windows DX / C#.

| | |
|--|--|
| Product path | `D:\DX\asr-sherpa-lfm` ↔ GitHub (**rename target** `asr-sherpa-lfm`; current remote may still be `ASR-sherpa-onnx_zipformer`) |
| Targets | RTF ≤ 1.2 · CER < 0.1 · ~3.8 GB laptop (i5-10310U / UHD / OpenVINO) |
| Baseline compare | [whisper-diarization-suite](https://github.com/cocomohacomo/whisper-diarization-suite) |

## Phase 1 MVP (this tree)

- C ABI + C++ engine (VAD + JA Zipformer simulate-streaming, OpenVINO → CPU fallback)
- Python RTF harness
- **配布セット** pack scripts + **benchmark app** (Zipformer driver + suite comparison adapter)
- Diarization / LFM polish: stubs only (Phases 3–4)

## Quick start

```bash
# Models (not in git)
./scripts/fetch_models.sh

# Python measurement
python -m pip install -e ./python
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

Windows: see [docs/WINDOWS.md](docs/WINDOWS.md). Distro contents: [docs/DISTRIBUTION.md](docs/DISTRIBUTION.md).

## Layout

```text
include/asr_sherpa_lfm/   C ABI
src/                      engine + Phase 3/4 stubs
apps/                     file demo
python/                   RTF / CER / suite harness
benchmark/                配布セット benchmark app + offline viewer
configs/                  OpenVINO default JSON/config
scripts/                  fetch_models, pack_distro (+ windows/)
csharp/                   DX P/Invoke stub
```

## Known gaps (next phases)

- Phase 2: online CER (JSUT / CV-JA) gate < 0.1
- Phase 3: unbounded online diarization (`spk_N`)
- Phase 4: LFM2.5 polish a→b→c (async)
- Phase 5: full C# sample + low_mem + official vs-suite report on target PC
- GitHub repo rename to `asr-sherpa-lfm` (ops follow-up)
- Drop-in port of suite UI once `whisper-diarization-suite` is cloneable with CI credentials
