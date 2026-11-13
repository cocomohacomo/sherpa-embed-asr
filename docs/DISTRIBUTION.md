# 配布セット（Distribution package）

## What ships

`scripts/pack_distro.sh` / `scripts/windows/pack_distro.ps1` /
`scripts/pack_distro_windows_cross.sh` (Linux → Windows x64 MinGW) stage:

```text
dist/sherpa-embed-asr/
  ベンチマーク起動.cmd       ★ ブラウザ版へのショートカット（Windows）
  asr-bench.cmd              suite UI ウィンドウ（→ console fallback）
  asr-bench-console.cmd
  asr-bench-web.cmd
  BENCH_README.md            エンドユーザー向け起動手順
  bin/                       native library + demos (if built)
  include/sherpa_embed_asr/    C ABI headers
  configs/                   asr_default.json（CPU・diarization OFF）+ OV opt-in configs
  models/                    default weights (no CC BY-NC suite samples)
  python/                    Windows: embeddable CPython + bench deps
                             Linux pack: harness wheel (optional)
  benchmark/                 suite UI + Zipformer factory + licenses
  testdata/fixtures/         short redistributable WAV (smoke / first run)
  licenses/                  MIT / Silero / third-party notes
  docs/
  csharp/
  README.md
  QUICKSTART.md
```

Windows `pack_distro.ps1` calls `scripts/windows/pack_bench_runtime.ps1` to
stage the bench app and embed runtime. Pass `-SkipEmbed` to that helper only
when debugging pack layout without downloading CPython.

## Benchmark app

See [../benchmark/README.md](../benchmark/README.md) and `BENCH_README.md`
in the zip.

- Suite UI (console / wx / web) adapted from whisper-diarization-suite (**MIT**)
- ASR backend: **Zipformer** via `pipeline_factory` (`benchmark/zipformer_pipeline.py`)
- Runtime: embeddable **CPython 3.11** under `python\` (double-click; no system
  Python). Deps: `numpy` / `sounddevice` (mic) only — no soundfile / PyAV
  (LGPL / GPL codecs; audio is decoded by `benchmark/audio_decoders.py`). See
  `benchmark/requirements-dist.txt` and `benchmark/licenses/THIRD_PARTY_AND_SECRETS.md`.
  OpenVINO is **not** bundled (CPU default; opt-in separately).
- Do **not** redistribute suite `samples/` (**CC BY-NC**)
- Diarization / speaker embedding ONNX ships with the default model set when
  packing with models; product ASR path remains **CPU**. Do not turn on
  OpenVINO EP (`SHERPA_ONNX_OPENVINO`) in the default launchers.
- See `benchmark/licenses/3dspeaker.NOTICE.txt` (3D-Speaker / Apache-2.0 family).
  Suite pyannote assets (CC BY 4.0) are not required for the default path.

## Models / eval audio

Default Windows/Linux pack includes the models the product configs load.
Operators can also run `fetch_models` on a target PC when rebuilding.
Do **not** vendor suite `samples/` (CC BY-NC).
Phase 7: [PHASE7_DIARIZATION.md](PHASE7_DIARIZATION.md).
Phase 8 DER: [PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md).
