# Build guide — asr-sherpa-lfm

## Product vs harness

| Layer | Role |
|-------|------|
| C++ + C ABI (`include/asr_sherpa_lfm/asr_c_api.h`) | **Product** embed API |
| C# (`csharp/AsrSherpaLfm` + `AsrDemo`) | Windows DX consumer (Phase 5) |
| Python (`python/asr_sherpa_lfm`) | RTF / CER / suite 比較のみ |
| `benchmark/` | 配布セット同梱ベンチアプリ |

## Native (Linux / Windows)

```bash
# Prerequisite: sherpa-onnx C API installed, or set SHERPA_ONNX_ROOT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/asr_demo_file /path/to/16k_mono.wav --provider cpu
```

Without sherpa-onnx, CMake still builds an ABI shell; `asr_engine_create` returns errors directing you to install sherpa or use the Python harness.

### OpenVINO (product default)

1. Install OpenVINO + ONNX Runtime **with OpenVINO EP**.
2. Build sherpa-onnx against that ORT (see upstream `OPENVINO.md`).
3. Default provider: `openvino:configs/openvino-cpu.config` (`device_type=CPU`).
4. On init failure the engine falls back to `cpu` and emits `ASR_EVENT_METRICS` with `fell_back_to_cpu=1`.

Target laptop: Intel i5-10310U / UHD / ~3.8 GB — keep `num_threads_asr` at 1–2.
Use `configs/asr_low_mem.json` / `asr_config_init_low_mem` / C# `--low-mem` for the
1-thread profile (see [PHASE5_CSHARP_LOW_MEM.md](PHASE5_CSHARP_LOW_MEM.md)).

### C# (Windows)

```powershell
dotnet build csharp/AsrSherpaLfm.sln -c Release
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

Native `asr_sherpa_lfm.dll` must be discoverable (same folder as the exe or PATH).

## Python harness

```bash
./scripts/fetch_models.sh
python -m pip install -e ./python
python -m asr_sherpa_lfm.harness testdata/fixtures/sample_16k.wav \
  --config configs/asr_default.json --provider cpu
```

## 配布セット

```bash
./scripts/pack_distro.sh
# → dist/asr-sherpa-lfm/{bin,include,configs,python,benchmark,docs,scripts,models}
```

Windows: `scripts/windows/pack_distro.ps1` from `D:\DX\asr-sherpa-lfm`.
