# Python API (`Transcriber`)

`sherpa_embed_asr.Transcriber` is the simple Python entry point to the C++ engine. It covers file transcription, streaming, speakers and output formats in a few lines.
The lower-level `NativeStreamingAsr` and the evaluation tools still exist. Use them only when you need detailed control (see [ENGINE.md](ENGINE.md)).

## Installation and setup

```bash
python -m pip install -e ./python            # numpy + sherpa-onnx
python -m pip install -e "./python[audio]"   # optional: FLAC / OGG / float WAV
```

`Transcriber` finds the library, models and configs automatically, in this order:

1. The `root=` argument.
2. `$SHERPA_EMBED_ASR_ROOT`.
3. The nearest parent folder of the package that contains `models/`.
4. The current folder.

For the library: `library=` → `$SHERPA_EMBED_ASR_LIB` → the root's `bin/` (package), `lib/` or `build/`.

## Files

```python
from sherpa_embed_asr import Transcriber

with Transcriber(diarization=True) as asr:        # models load here (~1.5 s)
    result = asr.transcribe("meeting.wav")       # a path or a numpy array
    print(result.to_text())                      # "spk_0: 今日は…"
    for seg in result.segments:
        print(f"{seg.start:7.2f} {seg.end:7.2f} {seg.label}: {seg.text}")
    open("meeting.srt", "w", encoding="utf-8").write(result.to_srt())

    result2 = asr.transcribe("next.wav")         # reuse the models; times start at 0 again
```

For a single call, use `sherpa_embed_asr.transcribe("a.wav", diarization=True)`. It loads the models every time, so keep a `Transcriber` when you process several files.

From the command line:

```bash
python -m sherpa_embed_asr meeting.wav --diarization --format srt -o meeting.srt
python -m sherpa_embed_asr *.wav -f txt -o out/ --hotwords 進捗,鈴木 --set parallel_workers=1
```

(The `sherpa-embed-asr` command is installed by pip.)

`Transcript` holds:

- `segments`: a list of `Segment`. Each has:
  - `start` / `end` in seconds;
  - `text` (after 正文化);
  - `asr_text` (before it);
  - `speaker` / `speaker_name` / `label`;
  - `overlapped`, `backchannel` and `language`.
- `speakers` and `duration`.
- Output methods: `text`, `to_text()`, `to_srt()`, `to_vtt()`, `to_json()` and `to_dict()`.

Speakers in the transcript are final: they already include the re-clustering at the end of the stream.

## Streaming (microphone, network)

```python
with Transcriber(diarization=True) as asr:
    for chunk in source:                                   # any chunk size
        for ev in asr.feed(chunk, sample_rate=48000):      # int16 / float / bytes
            if ev.kind == "partial":
                show_interim(ev.text)
            elif ev.kind == "final":
                add_line(ev.segment, ev.speaker, ev.text)
            elif ev.kind == "update":                      # 正文化 / correction of a final
                replace_line(ev.segment, ev.text)
    result = asr.finish()      # decode what is left; the transcript; next feed() = new stream
```

- **Callback style**: `Transcriber(on_event=fn)` also delivers every event to `fn`. With the default `parallel_workers=3`, `fn` may run on the engine's worker thread. Keep it short and thread-safe, for example by putting the event on a queue. The lists from `feed()` / `poll()` are safe to use from any thread.
- **Iterator style**: `for ev in asr.stream(chunks, sample_rate=16000): ...`. The last event has `kind == "end"` and carries the `Transcript` in `ev.transcript`.
- **Input formats**:
  - Arrays: int16, int32, uint8 or float.
  - Raw little-endian int16 `bytes` (for example from PyAudio). `Transcriber.feed()` carries an incomplete trailing byte across calls; `finish()` rejects a stream that ends with half an int16 sample. One-shot conversion rejects odd-length byte buffers.
  - Multi-channel 2-D arrays, either `(frames, channels)` or `(channels, frames)`: the channels are averaged.
  - A C / C# host sets `AsrConfig.sample_rate` instead: the engine converts by itself (`docs/MULTICHANNEL_PLAN.md` §5).
  - Resampling to 16 kHz is stateful. Chunk boundaries give no seams, and any chunking produces the same samples. An anti-alias low-pass filter is included. `Transcriber.finish()` flushes the filter tail automatically. Direct users of the public `Resampler` must append `resampler.flush()` to the output of the final chunk to recover the complete time interval; after flush, the resampler cannot accept more input.
- **Times**: `finish()` and `transcribe()` start a new stream, so times start from 0 for each stream.

### Event types

| `kind` | Meaning | Fields |
|---|---|---|
| `partial` | Interim text of the current utterance (replaced by the next one) | `text`, `start`, `end`, `speaker`* |
| `final` | A finished utterance. `segment` numbers it from 0 within the stream | `text`, `start`, `end`, `speaker`, `segment`, `language` |
| `update` | A later text for final `segment`: 正文化, or a correction that was applied | `text`, `segment` |
| `suggestion` | A correction candidate that was not applied (`【】` marks the uncertain part) | `text`, `segment`, `raw["options"]` |
| `speakers` | Speakers were re-assigned during the stream (`raw["segments"]`). The final result is in `finish()` | `raw` |
| `warning` | Something the host should know about (missing model, CPU fallback, …) | `text` = the code, `raw["warning"]` |
| `end` | Only from `stream()` | `transcript` |

\* Only with multi-channel input (`input_mode=separate`).

`Transcriber(raw_events=True)` also delivers the engine's other events (turn / overlap / metrics …) with `kind` = the engine's event type.

## Settings

| Argument | Default | Purpose |
|---|---|---|
| `diarization` | `False` | Speaker diarization (base config is `configs/asr_diarization.json`) |
| `num_speakers` | `0` | Expected number of speakers, if known |
| `language` | `ja` | Language profile ([MULTILINGUAL.md](MULTILINGUAL.md)) |
| `hotwords` | – | Terms to favour (people's names, jargon). Can be changed later with `set_hotwords()` |
| `partials` | `False` | Interim text while streaming (costs CPU: the open utterance is decoded again and again). `transcribe()` always turns it off |
| `config` | – | A `configs/*.json` path or a dict to use instead of the default |
| `options` | – | Other settings as a dict. Config keys are converted to the right type (`"0"` → False). Any other key is passed to the engine as an option ([CONFIG.md](CONFIG.md)) |
| `root` / `library` | auto | Install root / library path |

Example: `Transcriber(options={"parallel_workers": 1, "seibunka": False})`.

Other methods:

- `rename_speaker(id, name)`
- `stats()`: engine counters, including `input_repaired` (see below).
- `engine`: the underlying `NativeStreamingAsr`, for voiceprints, homophone choices, user edits and so on.

Voiceprints without an engine: `sherpa_embed_asr.VoiceprintDb` (enroll / rename / delete one person,
each written at once, encrypted, in the user folder; docs/VOICEPRINT_DB.md).

## Errors and robustness

- If the models or the library are missing, `ModelNotReadyError` is raised with the cause.
- An exception raised by `on_event` does not unwind into C++. It is raised from the next `feed()` / `finish()` call, and the engine stays usable afterwards.
- NaN / Inf / samples outside ±1 are repaired in the engine: NaN/Inf become 0 and other values are clipped. Before this fix, a single NaN made the whole stream fail with "mel energy is nan". The count shows in `stats()["input_repaired"]`. A float array that holds int16 values (a wrong scale) no longer fails, but it is clipped so hard that it usually gives no text; `input_repaired` growing all the time shows this. Pass integer arrays as their integer dtype and they are scaled correctly.
- One `Transcriber` should be driven by one thread at a time. To run streams in parallel, create one `Transcriber` per stream. The models are not shared between them, so memory grows accordingly.

Tests: `python/tests/test_python_api.py`.
