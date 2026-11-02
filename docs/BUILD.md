# Build guide — sherpa-embed-asr

## Product vs harness

| Layer | Role |
|-------|------|
| C++ + C ABI (`include/sherpa_embed_asr/asr_c_api.h`) | **Product** embed API |
| C# (`csharp/SherpaEmbedAsr` + `AsrDemo`) | Windows DX consumer (Phase 5) |
| Python (`python/sherpa_embed_asr`) | RTF / CER / suite 比較のみ |
| `benchmark/` | 配布セット同梱ベンチアプリ |

## Native (Linux / Windows)

```bash
# Prerequisite: sherpa-onnx C API installed, or set SHERPA_ONNX_ROOT
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/asr_demo_file /path/to/16k_mono.wav --provider cpu
```

Without sherpa-onnx, CMake still builds an ABI shell; `asr_engine_create` returns errors directing you to install sherpa or use the Python harness.

### OpenVINO (opt-in; CPU is product default)

1. Default provider: **`cpu`** (`configs/asr_default.json`).
2. For OpenVINO EP: rebuild sherpa against Intel OV ORT NuGet, then opt in
   (`SHERPA_ONNX_OPENVINO=1`, `switch_sherpa_ort.ps1 -Mode OpenVino`).
   See [SHERPA_OPENVINO.md](SHERPA_OPENVINO.md) and
   [PHASE6_OPENVINO_EP.md](PHASE6_OPENVINO_EP.md).
3. Zipformer may need a **static-T encoder** to avoid dynamic-rank compile
   failures; provider string must keep the `openvino:config` suffix.
4. On init failure the harness falls back to `cpu` and sets `fell_back_to_cpu`.

Target laptop: Intel i5-10310U / UHD / ~3.8 GB — keep `num_threads_asr` at 1–2.
Use `configs/asr_low_mem.json` / `asr_config_init_low_mem` / C# `--low-mem` for the
1-thread profile (see [PHASE5_CSHARP_LOW_MEM.md](PHASE5_CSHARP_LOW_MEM.md)).

### C# (Windows)

```powershell
dotnet build csharp/SherpaEmbedAsr.sln -c Release
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

Native `sherpa_embed_asr.dll` must be discoverable (same folder as the exe or PATH).

## Python harness

```bash
./scripts/fetch_models.sh
python -m pip install -e ./python
python -m sherpa_embed_asr.harness testdata/fixtures/sample_16k.wav \
  --config configs/asr_default.json --provider cpu
```

## 配布セット

```bash
./scripts/pack_distro.sh
# → dist/sherpa-embed-asr/{bin,include,configs,python,benchmark,docs,scripts,models}
```

Windows: `scripts/windows/pack_distro.ps1` from `D:\DX\sherpa-embed-asr`.
