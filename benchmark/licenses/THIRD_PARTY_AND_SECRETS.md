# Licenses, model notices, secrets

## Code in this export

| Item | License | Notes |
| --- | --- | --- |
| whisper-diarization-suite (benchmark + packaging scripts) | MIT | `SUITE_LICENSE_MIT.txt` — keep copyright notice when redistributing |
| Silero VAD (referenced by suite runtime, not copied as ONNX here) | MIT | `silero_vad.LICENSE.txt` — ONNX lives in suite `data/`, not in this export |

## Optional sherpa-embed-asr speaker embedding (Phase 7)

| Asset | Provenance | License / policy |
| --- | --- | --- |
| `models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` | 3D-Speaker / sherpa-onnx speaker-recognition release | Apache-2.0 family — **opt-in fetch** (`ASR_FETCH_EMBEDDING=1`); see `3dspeaker.NOTICE.txt`. Not required for ASR-only MVP |

## Models used by the *suite* distro (not copied into this export)

Do **not** silently rebundle these without notices. Suite `pack_embed.py` writes `THIRD_PARTY_NOTICES.md` into the embed folder:

| Asset | Provenance | License |
| --- | --- | --- |
| `models/whisper-large-v3-turbo-ov-int8/` | OpenAI Whisper large-v3-turbo → OpenVINO IR | MIT (Whisper) — **replace with Zipformer/sherpa-onnx assets for sherpa-embed-asr** |
| Silero VAD ONNX in package `data/` | snakers4/silero-vad (+ faster-whisper vad.py ancestry) | MIT |

## Do not redistribute from suite tree

| Path | Why |
| --- | --- |
| `samples/` (IngCrowd dialogue, etc.) | **CC BY-NC 4.0** — suite pack intentionally excludes these from embed zips |
| HF conversion-time weights / CT2 trees | Not part of offline embed; export scripts may need Hub access on a *dev* machine only |

## Secrets / telemetry / credentials

| Item | Status |
| --- | --- |
| API keys / HF tokens in benchmark app | **None** in benchmark sources. Hub is only for optional `wds export-asr` / wheel fetch on a networked *build* machine |
| `OPENVINO_DISABLE_TELEMETRY=1` | Set by suite launchers / package init — preserve in sherpa-embed-asr launchers |
| Telemetry / cloud endpoints in bench UI | Browser UI is local-only (`127.0.0.1`); no third-party CDN |
| Git remotes | Use public `https://github.com/cocomohacomo/whisper-diarization-suite` — never paste CI `x-access-token` URLs into docs |

## Optional GUI dep

| Package | Notes |
| --- | --- |
| `wxPython>=4.2.1` | `pyproject` extra `gui` — not required for console/web; wheel fetched by `scripts/fetch_wheels.py` for Windows embed |

## Phase 12–14 additions

| Asset | License | Notes |
|-------|---------|-------|
| `models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx` | Apache-2.0 (3D-Speaker) | Default speaker embedding (Phase 14); fetched, not committed |
| `models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | MIT (© CNRS) | Overlap / aizuchi; see `pyannote_segmentation3.LICENSE.txt` |
| `configs/punct_ja_cv.tsv` | CC0-1.0 | Count table derived from Common Voice ja sentences (CC0), evaluation rows excluded |


## 0.19.0: the LLM of the context correction

| Asset | License | Notes |
|-------|---------|-------|
| `models/llm/llm-jp-3-150m-Q8_0.gguf` | Apache-2.0 (LLM-jp, NII) | GGUF Q8_0 built by `scripts/convert_llmjp_gguf.py` from llm-jp/llm-jp-3-150m; `llm-jp-3-150m.NOTICE.txt`, `Apache-2.0.txt` |
| llama.cpp / ggml (`libllama`, `libggml*`) | MIT | `llama_cpp_ggml.LICENSE.txt` |
| libgomp (`lib/libgomp.so.1`, Linux, with ggml) | GPL-3.0 + GCC Runtime Library Exception 3.1 | `libgomp.NOTICE.txt`, `GCC_RUNTIME_LIBRARY_EXCEPTION-3.1.txt` |
