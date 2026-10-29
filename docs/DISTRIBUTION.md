# 配布セット（Distribution package）

## What ships

`scripts/pack_distro.sh` / `scripts/windows/pack_distro.ps1` stage:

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
- Diarization ONNX not required for MVP; if added later → **CC BY 4.0** attribution

## Models / eval audio

Not vendored. Operators run `fetch_models` on the target PC (`D:\DX\...`).
