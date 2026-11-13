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


## Distribution policy: notice-only components (2026-11-13)

Everything the pack scripts ship must need no more than a license / copyright notice (MIT, BSD,
Apache-2.0, zlib, PSF, CC0, MPL-2.0 for unmodified Eigen with a source link). The last step of
`scripts/pack_distro.sh`, `scripts/pack_distro_windows_cross.sh` and `scripts/windows/pack_distro.ps1`
runs `scripts/check_distro_licenses.py`, which rejects the folder when it finds a known copyleft or
restricted piece (list in that script). Exception: the CC BY-SA model files below (share-alike).

### Shipped

| Component | Shipped as | License | File(s) |
|---|---|---|---|
| sherpa-onnx v1.12.23 **no-TTS build** | `sherpa-onnx-c-api` .so/.dll | Apache-2.0 | `sherpa_onnx.LICENSE.txt` |
| — statically linked into it | kaldi-native-fbank, kissfft, kaldi-decoder, kaldifst/OpenFst, simple-sentencepiece, fastcluster, Eigen 3.4 (Dense) | Apache-2.0 / BSD-3 / BSD-2 / MPL-2.0 | `sherpa_onnx_bundled.NOTICE.txt`, `kissfft.LICENSE.txt`, `MPL-2.0.txt` |
| ONNX Runtime | `onnxruntime*` .so/.dll, `third_party/ort_c_api` headers | MIT (+ third-party notices) | `onnxruntime.LICENSE.txt`, `onnxruntime.ThirdPartyNotices.txt` |
| kaldi-native-fbank v1.23.0 (+ kissfft) | statically linked (CAM++ trunk) | Apache-2.0, BSD-3 | `kaldi_native_fbank.LICENSE.txt`, `kissfft.LICENSE.txt` |
| OpenVINO | only an OpenVINO-enabled sherpa / Python `openvino` (opt-in) | Apache-2.0 | `openvino.LICENSE.txt` |
| mingw-w64 winpthreads | `bin/libwinpthread-1.dll` (cross build) | MIT-style | `libwinpthread.LICENSE.txt` |
| VC++ runtime | `bin\`, `python\` (Windows) — copied from the Visual Studio `redist` folder only | Microsoft Distributable Code | — |
| Zipformer ja ReazonSpeech | `models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/` | Apache-2.0 | `reazonspeech_zipformer.NOTICE.txt` |
| Silero VAD (int8) | `models/silero_vad.int8.onnx` | MIT | `silero_vad.LICENSE.txt` |
| CAM++ (3D-Speaker), split by us | `models/campplus_split/` (or the whole model) | Apache-2.0 (modified: graph split) | `3dspeaker.NOTICE.txt` |
| pyannote segmentation-3.0 | `models/sherpa-onnx-pyannote-segmentation-3-0/` | MIT | `pyannote_segmentation3.LICENSE.txt` |
| Mozc dictionary_oss (IPAdic, ICOT, Okinawa) | `models/seibunka/kana_kanji.tsv` | notice-only (+ public domain) | `mozc_dictionary_oss.NOTICE.txt` |
| Punctuation table (CC0) | `configs/punct_ja_cv.tsv` | CC0-1.0 | `punct_ja_cv.NOTICE.txt` |
| **Punctuation / 正文化 models** | `configs/punct_ja_conv.bin`, `punct_ja_gru.bin`, `seibunka_ngram.bin`, `seibunka_keep.tsv`, `seibunka_ranker.bin` | **CC BY-SA 4.0** (share-alike on these files) | `punct_ja_conv.NOTICE.txt`, `seibunka_ngram.NOTICE.txt` |
| CPython (Windows: python.org embeddable 3.11) | `python\` | PSF (+ libraries listed in it) | `CPython_LICENSE.txt` |
| CPython (Linux: python-build-standalone 3.11.15+20260610) | `runtime/python/` without `_dbm` | PSF + notice-only libraries | `python-runtime/` |
| NumPy | Windows wheel (OpenBLAS, BSD); Linux built from source **without BLAS** | BSD-3-Clause | `numpy.LICENSE.txt` |
| python-sounddevice + PortAudio | x64 non-ASIO DLL only (Windows); system PortAudio (Linux) | MIT | `python_sounddevice.LICENSE.txt`, `portaudio.LICENSE.txt` |
| cffi / pycparser | bench runtime | MIT / BSD-3 | their `dist-info` |

### Not shipped (and why)

| Component | Reason | Replacement |
|---|---|---|
| sherpa-onnx default (TTS) build | statically links espeak-ng / piper-phonemize (GPL-3.0) | the `-no-tts` release archives |
| LFM2.5, llama.cpp / ggml, libgomp | LFM Open License commercial conditions; libgomp GPL | hosts bring their own model (docs/LLM_INTERFACE.md) |
| PyAV (FFmpeg) | LGPL FFmpeg plus GPL x264 / x265 in the wheel | WAV parser + Windows Media Foundation / macOS afconvert (`benchmark/audio_decoders.py`); ffmpeg on PATH if the user has it |
| python-soundfile (libsndfile) | LGPL-2.1 | same as above |
| PortAudio ASIO builds | Steinberg ASIO SDK terms | WASAPI / MME / DirectSound build |
| numpy manylinux wheel | bundles libquadmath (LGPL-2.1) | numpy built without BLAS (`pack_distro.sh`) |
| python-build-standalone `_dbm` | Berkeley DB (Sleepycat) | removed; the bench does not use dbm |

### Open items

| Item | Status |
|---|---|
| CC BY-SA punctuation / 正文化 models | Commercial use is allowed; attribution and share-alike apply to those files (and models retrained from them). Notice-only needs retraining on CC0 / CC BY / public-domain text |
| `third_party/oed` (onnx-embed-diarization) | Upstream repository has no license file — its owner should add one (or state the terms in `third_party/oed/NOTICE`) |
