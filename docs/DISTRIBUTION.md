# 配布セット（Distribution package）

## What ships

`scripts/pack_distro.sh` / `scripts/windows/pack_distro.ps1` /
`scripts/pack_distro_windows_cross.sh` (Linux → Windows x64 MinGW) stage:

```text
dist/asr-sherpa-lfm/
  asr-bench.cmd              ★ suite UI ウィンドウ（→ console fallback）
  asr-bench-console.cmd
  asr-bench-web.cmd
  bin/                       native library + demos (if built)
  include/asr_sherpa_lfm/    C ABI headers
  configs/                   OpenVINO default + asr_default.json
  models/                    README + FETCH_ME（weights via fetch; no CC BY-NC samples）
  python/                    measurement harness
  benchmark/                 suite UI + Zipformer factory + licenses
  licenses/                  MIT / Silero / third-party notes
  docs/
  scripts/
  README.md
```

## Benchmark app

See [../benchmark/README.md](../benchmark/README.md).

- Suite UI (console / wx / web) adapted from whisper-diarization-suite (**MIT**)
- ASR backend: **Zipformer** via `pipeline_factory` (`benchmark/zipformer_pipeline.py`)
- Do **not** redistribute suite `samples/` (**CC BY-NC**)
- Diarization / speaker embedding ONNX is **opt-in** (`ASR_FETCH_EMBEDDING=1`);
  MVP remains ASR-only. See `benchmark/licenses/3dspeaker.NOTICE.txt`
  (3D-Speaker / Apache-2.0 family). Suite pyannote assets (CC BY 4.0) are not required.

## Models / eval audio

Not vendored. Operators run `fetch_models` on the target PC (`D:\DX\...`).
Product default fetch skips embedding unless `ASR_FETCH_EMBEDDING=1`.
Phase 7: [PHASE7_DIARIZATION.md](PHASE7_DIARIZATION.md).
Phase 8 DER: [PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md).
Phase 8 DER: [PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md).
