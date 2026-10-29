# 配布セット（Distribution package）

## What ships

`scripts/pack_distro.sh` / `scripts/windows/pack_distro.ps1` stage:

```text
dist/asr-sherpa-lfm/
  bin/                 native library + demos (if built)
  include/asr_sherpa_lfm/   C ABI headers
  configs/             OpenVINO default + asr_default.json
  models/              README + FETCH_ME (weights via fetch scripts)
  python/              measurement harness
  benchmark/           ★ suite-comparable benchmark app (UI + CLI)
  docs/
  scripts/
  README.md
```

## Benchmark app in the distro

See [../benchmark/README.md](../benchmark/README.md).

- **Always included** in the 配布セット (not optional research tooling only).
- Drives **this** library’s Zipformer + Silero VAD path first.
- Optional second row vs `whisper-diarization-suite` when
  `WHISPER_DIARIZATION_SUITE_ROOT` points at a local clone.
- Emits `benchmark_out/compare.json|csv` and `report.html`.

## Models / eval audio

Not vendored. Operators run `fetch_models` / `fetch_eval_data` on the target PC (`D:\DX\...`).
