# Library review: robustness and generality as an embedded library (2026-11)

This review checks the C ABI (`asr_c_api.h`), the C++ engine and the Python wrapper from the point of view of a host application that embeds them. Fixes are covered by tests.

## Fixed

| # | Problem | Impact | Fix | Test |
|---|---|---|---|---|
| R1 | A single NaN / Inf sample made the finalization fail with "mel energy is nan", and every later final of the stream was lost. Out-of-range samples went into the features unchecked | A broken driver made the whole stream fail | `PushChannel` repairs input at its entry: NaN/Inf become 0 and other values are clipped to ±1. Only chunks that need it are copied, so normal input is unaffected (golden byte-for-byte identical). Repaired chunks are counted in `stats_json.input_repaired`. A wrong scale (int16 values passed as float, ×32768) no longer fails, but the clipped audio is too distorted to give text reliably; the counter shows the mistake. The Python API scales integer arrays by their dtype, so it does not make this mistake | `test_python_api.py::test_broken_input_is_repaired` |
| R2 | `asr_engine_transcript_clear` and `asr_diarization_set_soft_cap` did not check whether they were called from inside the event callback, unlike the other mutating calls | Calling them from the callback raced with the worker's transcript and diarizer | Added `RejectInCallback` to both, and to the header's list | `test_refactor_r1.py::test_callback_reentry_is_rejected` |
| R3 | The sherpa-onnx C API opens model files through narrow, ANSI-code-page paths on Windows. Our own files already used `FsPath` (u8path), but the model paths handed to sherpa-onnx did not | Models under a Japanese user name or a folder such as `C:\会議\` could not be loaded on Japanese Windows | `NativeModelPath()` converts non-ASCII paths to their 8.3 short names (`GetShortPathNameW`, which is ASCII). It is used for every model path given to sherpa-onnx: ASR ×2, language profiles, VAD, embedding. It is a no-op on other OSes, for ASCII paths, and on volumes without 8.3 names (where the original error still appears) | Linux: no-op (golden). Needs a check on a real Windows machine |
| R4 | The Python reader only accepted 16-bit WAV | 24-bit or 32-bit recordings gave a `ValueError` | `read_wav` reads 8/16/24/32-bit integer PCM. `read_audio` reads FLAC / OGG / float WAV / MP3 through the native library (`asr_audio_decode_file`) | `test_eval_cli.py::test_8_24_32_bit_pcm_are_read` |
| R5 | `__version__` was 0.9.0 (stale) | Wrong version reports | Now the same as the library (0.17.0) | – |

## Checked and fine

- **Exception boundary**: every C ABI entry point goes through `Guarded()`. C++ exceptions do not escape into C; they become -1 plus `last_error`. `asr_engine_last_error` returns a thread_local copy, so another thread updating the error cannot invalidate the pointer.
- **Re-entrancy**: `WorkLock` is a recursive mutex. Read-only calls (stats, export, …) are allowed from inside the callback; mutating calls are rejected, with R2 completing this.
- **Destruction**: destroy from inside the callback is rejected (the engine leaks instead of freeing the stack under the caller). Destroy with finals still queued (no flush) returns without crashing or hanging. Flushing an empty stream twice, and reset in the middle of a stream, are both fine.
- **Chunk-size independence**: pushing in chunks of 1, 7, 160 or 1600 samples gives the same finals.
- **Python callback exceptions** do not unwind into C. They are raised from the next call, and the engine stays usable.
- **ctypes**: every C function the wrapper calls has argtypes/restype (static check in `test_ctypes_signatures.py`; `transcript_clear` was added this time).

## Generality: the Python API

Before this change, using the library from Python took several steps: `AsrHarnessConfig.from_json(...).resolve(root)`, then `NativeStreamingAsr(...)`, `init()`, `push_pcm()`, `flush()`, reading `export()`, and finally `close()`. You also had to know about the time axis (the session offset), the delayed `final` events and how to match `normalized` events to their final.
These are now handled inside `Transcriber` ([PYTHON_API.md](PYTHON_API.md)):

- Install root, library and configs are found automatically. `diarization=` / `num_speakers=` / `language=` / `hotwords=` / `options=` cover the settings, with type conversion.
- Input: int16 / int32 / uint8 / float, raw bytes, several channels, any sample rate (stateful resampling with anti-aliasing; any chunking gives the same output).
- `transcribe(path or array)` returns a `Transcript` with times from 0, final speakers, and SRT / VTT / txt / JSON.
- Streaming with `feed()` (returns events) / `poll()` / `on_event` / `stream()` (iterator). `update` and `suggestion` events carry the `segment` number of their final, matched by the final's unix times.
- `python -m sherpa_embed_asr` (and the `sherpa-embed-asr` command) transcribe files from the command line.

## Not changed (known constraints)

- **One engine per stream**: one engine handles one stream at a time. Several engines do not share their models (about 250 MB or more each). Model sharing would need sherpa-onnx's recognizer to be thread-safe, which is not done here.
- **The time axis is the session time**: `export()` uses times on the session axis, which keeps growing across resets. `Transcriber` rebases them to the stream start using `stats_json.stream_offset_sec`. A C host needs to do the same, or use `continuous_time`.
- **R3 on volumes without 8.3 short names**: there, the original error still appears. Supporting this fully would need sherpa-onnx to accept wide paths (an upstream change).
