"""Simple Python API: speech → text (and speakers) in a few lines.

    from sherpa_embed_asr import Transcriber

    with Transcriber(diarization=True) as asr:
        result = asr.transcribe("meeting.wav")
    for seg in result.segments:
        print(seg.start, seg.speaker, seg.text)

Streaming (a microphone, a network stream …)::

    with Transcriber(on_event=print) as asr:   # or poll the events
        for chunk in chunks:                    # any size, int16 or float
            for ev in asr.feed(chunk, sample_rate=48000):
                if ev.kind == "final":
                    print(ev.speaker, ev.text)
        result = asr.finish()                   # the whole transcript

What this layer does for you (the lower-level :class:`NativeStreamingAsr`
stays available as :attr:`Transcriber.engine`):

* finds the library, the models and the default configuration (install
  root: ``$SHERPA_EMBED_ASR_ROOT`` or the package's bundle, docs/PYTHON_API.md);
* takes int16 / int32 / float arrays, raw int16 ``bytes``, several channels
  (averaged) and any sample rate (resampled to 16 kHz, also chunk by chunk);
* numbers the finals of a stream (``segment``) and turns the later
  正文化 / correction of a final into an ``update`` event for that number;
* returns a :class:`Transcript` with times from the start of the stream,
  the speakers after the end-of-stream re-clustering, and SRT / VTT / text.

Thread safety: one ``Transcriber`` is driven from one thread at a time.
``on_event`` may be called on the engine's worker thread (the default
``parallel_workers`` decodes off the caller's thread); :meth:`Transcriber.poll`
and the lists returned by :meth:`Transcriber.feed` are safe to read anywhere.
"""

from __future__ import annotations

import json
import threading
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, Union

import numpy as np

from .audio_io import Resampler  # noqa: F401  (public: sherpa_embed_asr.api.Resampler)

SAMPLE_RATE = 16000

AudioLike = Union[np.ndarray, bytes, bytearray, memoryview, "list[float]"]
Source = Union[str, Path, np.ndarray, bytes, bytearray, memoryview]


# ----------------------------------------------------------------------
# results
@dataclass(frozen=True)
class Segment:
    """One final (utterance) of a transcript; times in seconds from the start."""

    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    speaker_name: Optional[str] = None  # a voiceprint name or one given with rename_speaker
    asr_text: str = ""  # before 正文化 (the decoder's text with punctuation)
    overlapped: bool = False
    backchannel: bool = False  # あいづち (diarization)
    language: Optional[str] = None  # set when another language's model decoded it
    lost_head_sec: float = 0.0  # its start was no longer held: the text misses it (0 = complete)

    @property
    def label(self) -> str:
        """The name to show: the speaker's name, else its id ("" without speakers)."""
        return self.speaker_name or self.speaker or ""


@dataclass
class Transcript:
    segments: list[Segment] = field(default_factory=list)
    speakers: list[str] = field(default_factory=list)
    duration: float = 0.0  # seconds of audio in the stream
    # what may be missing from the text, for a whole stream (docs/LIBRARY.md
    # "Audio integrity"): complete is False when any of it is not zero
    integrity: dict = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(s.text for s in self.segments if s.text)

    def to_dict(self) -> dict[str, Any]:
        return {"duration": self.duration, "speakers": list(self.speakers),
                "segments": [asdict(s) for s in self.segments], "integrity": dict(self.integrity)}

    def to_json(self, **kw: Any) -> str:
        kw.setdefault("ensure_ascii", False)
        return json.dumps(self.to_dict(), **kw)

    def to_text(self, speakers: bool = True) -> str:
        lines = []
        for s in self.segments:
            if not s.text:
                continue
            lines.append(f"{s.label}: {s.text}" if speakers and s.label else s.text)
        return "\n".join(lines) + ("\n" if lines else "")

    def to_srt(self) -> str:
        return self._cues(lambda t: _clock(t, ","), header="", numbered=True)

    def to_vtt(self) -> str:
        return self._cues(lambda t: _clock(t, "."), header="WEBVTT\n\n", numbered=False)

    def _cues(self, fmt: Callable[[float], str], header: str, numbered: bool) -> str:
        out = [header]
        n = 0
        for s in self.segments:
            if not s.text:
                continue
            n += 1
            if numbered:
                out.append(f"{n}\n")
            text = f"{s.label}: {s.text}" if s.label else s.text
            out.append(f"{fmt(s.start)} --> {fmt(max(s.end, s.start))}\n{text}\n\n")
        return "".join(out)


def _clock(t: float, sep: str) -> str:
    ms = int(round(max(0.0, t) * 1000.0))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@dataclass(frozen=True)
class Event:
    """What the engine reports while audio streams in.

    kind:
      ``partial``    interim text of the utterance being spoken (replaced by the next)
      ``final``      a finished utterance; ``segment`` numbers it from 0 per stream
      ``update``     a later, better text for final ``segment`` (正文化 / correction)
      ``suggestion`` a possible correction of final ``segment`` the engine did not
                     apply (【】 marks the uncertain part); ``raw["options"]`` lists them
      ``speakers``   speakers were re-assigned (``raw["segments"]``); the
                     transcript from :meth:`Transcriber.finish` has the result
      ``warning``    something the host should know (``text`` = code, ``raw["warning"]``)
      ``end``        the stream ended (:meth:`Transcriber.stream` only; ``transcript`` set)
      anything else  the engine's own event type (``raw_events=True``)
    """

    kind: str
    text: str = ""
    start: float = 0.0
    end: float = 0.0
    speaker: Optional[str] = None
    segment: Optional[int] = None
    language: Optional[str] = None
    raw: dict = field(default_factory=dict, compare=False, repr=False)
    transcript: Optional[Transcript] = field(default=None, compare=False, repr=False)


# ----------------------------------------------------------------------
# audio
def to_float32(samples: AudioLike) -> np.ndarray:
    """Audio → float32 in [-1, 1]: int16 / int32 / uint8 / float arrays, raw
    little-endian int16 ``bytes``; 2-D (frames, channels) is averaged."""
    if isinstance(samples, (bytes, bytearray, memoryview)):
        raw = bytes(samples)
        if len(raw) % 2:
            raise ValueError("raw PCM bytes must contain whole int16 samples")
        x = np.frombuffer(raw, dtype="<i2")
    else:
        x = np.asarray(samples)
    if x.ndim == 2:
        if x.shape[0] < x.shape[1] and x.shape[0] <= 8:  # (channels, frames)
            x = x.T
        scaled = to_float32(x.reshape(-1)).reshape(x.shape)
        return np.ascontiguousarray(scaled.mean(axis=1), dtype=np.float32)
    if x.ndim != 1:
        x = x.reshape(-1)
    if np.issubdtype(x.dtype, np.integer):
        return _scale_int(x, x.dtype)
    return np.ascontiguousarray(x, dtype=np.float32)


def _scale_int(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    dt = np.dtype(dtype)
    if dt == np.uint8:
        return ((np.asarray(x, dtype=np.float32) - 128.0) / 128.0).astype(np.float32)
    if not np.issubdtype(dt, np.integer):
        return np.asarray(x, dtype=np.float32)
    full = float(1 << (8 * dt.itemsize - 1))
    return (np.asarray(x, dtype=np.float64) / full).astype(np.float32)


def load_audio(source: Source, sample_rate: Optional[int] = None) -> np.ndarray:
    """A file path (WAV, FLAC, MP3, Ogg Vorbis … through the native library) or samples → mono
    float32 at 16 kHz. ``sample_rate`` is the rate of samples given directly
    (16 kHz when omitted)."""
    if isinstance(source, (str, Path)):
        from .audio_io import read_audio

        pcm, sr = read_audio(source)
    else:
        pcm = to_float32(source)
        if sample_rate is None:
            sr = SAMPLE_RATE
        else:
            if isinstance(sample_rate, bool):
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer")
            try:
                sr = int(sample_rate)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer") from exc
            if sr != sample_rate or sr <= 0:
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer")
    if sr == SAMPLE_RATE:
        return pcm
    resampler = Resampler(sr)
    head = resampler(pcm)
    tail = resampler.flush()
    return np.concatenate((head, tail))


def _file_blocks(source: Source):  # noqa: ANN202
    """A file path as 10 s blocks of mono 16 kHz audio, read block by block
    (audio_io.AudioReader), or None when the native reader is not there or
    the source is not a path. The file is opened here, so a missing or
    unreadable file fails before any stream starts; a cut-off file fails at
    its end, after the audio that was there."""
    if not isinstance(source, (str, Path)):
        return None
    from . import audio_io

    lib = audio_io._decoder()  # noqa: SLF001
    if lib is None or not hasattr(lib, "asr_audio_reader_open"):
        return None
    reader = audio_io.AudioReader(source)
    # 10 s blocks, at most 4 MB of samples each (many channels / a high rate)
    frames = min(10 * reader.sample_rate, max(1024, (4 << 20) // (4 * reader.channels)))

    def gen():  # noqa: ANN202
        with reader:
            rs = None if reader.sample_rate == SAMPLE_RATE else Resampler(reader.sample_rate)
            for b in reader.blocks(frames):
                mono = np.ascontiguousarray(b.mean(axis=1) if b.shape[1] > 1 else b[:, 0], dtype=np.float32)
                out = mono if rs is None else rs(mono)
                if out.size:
                    yield out
            if rs is not None:
                tail = rs.flush()
                if tail.size:
                    yield tail
            st = reader.status()
            info.update(output_frames=st["frames_read"], source_frames=st["frames_read"] - st["silence_frames"],
                        inserted_silence_sec=st["silence_frames"] / reader.sample_rate)

    info: dict = {}
    return _Blocks(gen(), info)


class _Blocks:
    """A file's blocks and, once they are all read, what the decoder reported."""

    def __init__(self, it, info: dict) -> None:  # noqa: ANN001
        self._it, self.info = it, info

    def __iter__(self):  # noqa: ANN204
        return self._it


# ----------------------------------------------------------------------
class _TextTimeout(TimeoutError):
    """finish(): text post-processing still running; the stream stays open."""


class Transcriber:
    """Speech recognition (+ optional speaker diarization) for files and streams.

    Parameters (all optional):
      diarization  who spoke when (speaker ids spk_0, spk_1 …). Default off.
      num_speakers expected number of speakers when known (0 = find out).
      language     "ja" (default) or a configured language profile (docs/MULTILINGUAL.md).
      hotwords     terms to favour (names, jargon); see :meth:`set_hotwords`.
      partials     interim ``partial`` events while streaming (files never decode them).
      on_event     callable(Event) for every event (may run on a worker thread).
      config       a configs/*.json path or dict to start from instead of the default.
      options      more settings: config keys (docs/CONFIG.md) or engine options,
                   e.g. ``{"parallel_workers": 1, "seibunka": False}``.
      root         install root (models, configs); found automatically otherwise.
      library      path of the native library; found automatically otherwise.
      raw_events   also deliver the engine's other events (turn, overlap, metrics …).
    """

    def __init__(
        self,
        *,
        diarization: bool = False,
        num_speakers: int = 0,
        language: Optional[str] = None,
        hotwords: Optional[Iterable[str]] = None,
        partials: bool = True,
        on_event: Optional[Callable[[Event], None]] = None,
        config: Optional[Union[str, Path, dict]] = None,
        options: Optional[dict[str, Any]] = None,
        root: Optional[Union[str, Path]] = None,
        library: Optional[Union[str, Path]] = None,
        raw_events: bool = False,
    ) -> None:
        from .install_root import discover_install_root
        from .native_engine import NativeStreamingAsr

        self.root = discover_install_root(root)
        cfg, native = self._build_config(config, diarization, num_speakers, language, partials, options or {})
        self.on_event = on_event
        self.raw_events = bool(raw_events)
        self._lock = threading.RLock()  # stream state (the engine may call back on its worker)
        self._queue: deque[Event] = deque()
        self._finals: dict[tuple[float, float], int] = {}  # (t0_unix, t1_unix) → segment
        self._final_text: list[str] = []
        self._resampler: Optional[Resampler] = None
        self._active = False
        self._queueing = True  # off inside transcribe(): its events go to on_event only
        self._base = 0.0  # session time of this stream's start
        self._samples = 0  # 16 kHz samples in this stream
        self._pcm_byte_remainder = b""
        self._closed = False
        self.engine = NativeStreamingAsr(cfg, on_event=self._on_raw, root=self.root, library=library,
                                         native_options=native)
        self.engine.init()
        if hotwords:
            self.set_hotwords(list(hotwords))

    def _build_config(self, config, diarization, num_speakers, language, partials, options):  # noqa: ANN001, ANN202
        from .pipeline import AsrHarnessConfig

        if isinstance(config, dict):
            data = dict(config)
        elif config is not None:
            data = json.loads(Path(config).read_text(encoding="utf-8"))
        else:
            name = "asr_diarization.json" if diarization else "asr_default.json"
            path = self.root / "configs" / name
            data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        if diarization or config is None:
            data["enable_diarization"] = bool(diarization)
        cfg = AsrHarnessConfig.from_dict(data)
        cfg.emit_partials = bool(partials)
        if num_speakers:
            cfg.diarization_expected_speakers = int(num_speakers)
        native: list[str] = []
        if language:
            native.append(f"language={language}")
        import dataclasses
        import typing

        from .eval_common import parse_value
        from .pipeline import _coerce

        fields = {f.name for f in dataclasses.fields(cfg) if f.init}
        hints = typing.get_type_hints(type(cfg))
        for key, value in options.items():
            if key in fields:  # a config field: typed ("0" -> False, "2" -> 2.0)
                hint = hints[key]
                if isinstance(value, str) and hint is not str:
                    value = parse_value(value)
                setattr(cfg, key, value if hint is str else _coerce(value, hint, key))
            else:  # an engine option (docs/CONFIG.md: C++ only)
                v = ("1" if value else "0") if isinstance(value, bool) else str(value)
                native.append(f"{key}={v}")
        return cfg.resolve(self.root), ";".join(native)

    # -- lifecycle -------------------------------------------------------
    def __enter__(self) -> "Transcriber":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Release the engine (models) and discard any incomplete stream state.

        Safe to call twice. A closed Transcriber cannot be reused.
        """
        # nothing changes until the engine is closed: close() from inside
        # on_event is refused by the engine (it is still running this
        # callback), and the Transcriber then stays open with its stream intact
        self.engine.close()
        with self._lock:
            self._active = False
            self._resampler = None
            self._samples = 0
            self._pcm_byte_remainder = b""
            self._queue.clear()
            self._finals.clear()
            self._final_text.clear()
        self._closed = True

    @property
    def closed(self) -> bool:
        return bool(getattr(self, "_closed", False) or self.engine._handle is None)  # noqa: SLF001

    @property
    def diarization(self) -> bool:
        return self.engine.diarizer is not None

    # -- one call --------------------------------------------------------
    def transcribe(self, source: Source, sample_rate: Optional[int] = None) -> Transcript:
        """A whole file or array → :class:`Transcript`. Events still go to
        ``on_event`` (not to :meth:`poll`; no partials). Each call is a new stream:
        times start at 0 and speakers are found afresh."""
        if self.closed:
            raise RuntimeError("transcriber is closed")
        if self._active:
            raise RuntimeError("a stream is in progress: call finish() first")
        blocks = _file_blocks(source)  # a file block by block: never whole in memory
        self._decode_info = blocks.info if blocks is not None else {}
        if blocks is None:
            pcm = load_audio(source, sample_rate)
            blocks = (pcm[i: i + 10 * SAMPLE_RATE] for i in range(0, pcm.size, 10 * SAMPLE_RATE))
        cfg = self.engine.config
        keep = cfg.emit_partials
        cfg.emit_partials = False  # nobody watches interim text of a file
        self._queueing = False
        try:
            self._begin()
            try:
                for block in blocks:
                    self._push(block)
            except BaseException:
                self._fail_stream(self.engine)  # not left half-open
                raise
            return self.finish()
        finally:
            cfg.emit_partials = keep
            self._queueing = True

    # -- streaming -------------------------------------------------------
    def feed(self, samples: AudioLike, sample_rate: Optional[int] = None) -> list[Event]:
        """Push audio (any chunk size); returns the events produced so far
        (the same events also go to ``on_event``). The rate may not change
        within a stream."""
        if self.closed:
            raise RuntimeError("transcriber is closed")
        if sample_rate is None:
            rate = SAMPLE_RATE
        else:
            if isinstance(sample_rate, bool):
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer")
            try:
                rate = int(sample_rate)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer") from exc
            if rate != sample_rate or rate <= 0:
                raise ValueError(f"invalid sample_rate {sample_rate!r}; expected a positive integer")
        if (self._active and self._resampler is not None
                and (self._samples or self._pcm_byte_remainder)
                and self._resampler.src_rate != rate):
            raise ValueError(f"sample_rate changed within a stream ({self._resampler.src_rate} -> {rate})")
        checked = None
        if not self._active and not isinstance(samples, (bytes, bytearray, memoryview)):
            checked = to_float32(samples)  # bad input raises before a stream begins
        if not self._active:
            self._begin()
        if self._resampler is None or self._resampler.src_rate != rate:
            self._resampler = Resampler(rate)
        if isinstance(samples, (bytes, bytearray, memoryview)):
            raw = self._pcm_byte_remainder + bytes(samples)
            aligned = len(raw) & ~1
            self._pcm_byte_remainder = raw[aligned:]
            if aligned == 0:
                return self.poll()
            pcm = to_float32(raw[:aligned])
        else:
            if self._pcm_byte_remainder:
                raise ValueError("cannot mix array PCM while an incomplete int16 byte is pending")
            pcm = checked if checked is not None else to_float32(samples)
        if pcm.size:
            try:
                self._push(self._resampler(pcm))
            except BaseException:
                self._fail_stream(self.engine)  # as transcribe(): no half-open stream
                raise
        return self.poll()

    def poll(self) -> list[Event]:
        """Events produced since the last poll / feed (oldest first)."""
        out: list[Event] = []
        with self._lock:
            while self._queue:
                out.append(self._queue.popleft())
        return out

    def finish(self, timeout: float = 60.0) -> Transcript:
        """End the stream and return its transcript.

        A native finalization failure makes the engine unusable: close it and
        clear wrapper state rather than leaving a half-finished stream active.
        """
        if self.closed:
            raise RuntimeError("transcriber is closed")
        if not self._active:
            self._begin()
        eng = self.engine
        try:
            if self._pcm_byte_remainder:
                raise ValueError("stream ended with an incomplete int16 PCM sample")
            if self._resampler is not None:
                tail = self._resampler.flush()
                if tail.size:
                    self._push(tail)
            eng.flush()
            if eng.wait_text(timeout) is False:  # None: an engine with no text worker
                # the text worker is still busy: no partial transcript; the
                # stream stays open and finish() may be called again
                raise _TextTimeout(f"text post-processing did not finish within {timeout} s")
            eng.drain()
            doc = json.loads(eng.export("json"))
            transcript = self._transcript(doc)
            transcript.integrity = self._integrity(transcript.segments)
            self._decode_info = {}
            eng.reset()
            if self.diarization:
                eng.reset_diarization()
            else:
                eng.clear_transcript()
            self._active = False
            self._resampler = None
            self._samples = 0
            return transcript
        except _TextTimeout:
            raise
        except BaseException:
            self._fail_stream(eng)
            raise

    def _fail_stream(self, eng) -> None:  # noqa: ANN001
        """A native failure makes the engine unusable: close it and clear the
        stream state so the wrapper is not left with a half-open stream."""
        try:
            eng.close()
        except BaseException:  # noqa: BLE001
            pass
        with self._lock:
            self._active = False
            self._resampler = None
            self._samples = 0
            self._pcm_byte_remainder = b""
            self._queue.clear()
            self._finals.clear()
            self._final_text.clear()

    def stream(self, chunks: Iterable[AudioLike], sample_rate: Optional[int] = None) -> Iterator[Event]:
        """Iterate over the events of a stream of chunks; the last event is
        ``end`` with the :class:`Transcript`."""
        for chunk in chunks:
            yield from self.feed(chunk, sample_rate)
        transcript = self.finish()
        yield from self.poll()
        yield Event("end", text=transcript.text, end=transcript.duration, transcript=transcript)

    # -- session settings --------------------------------------------------
    def set_hotwords(self, terms: Union[Iterable[str], str]) -> int:
        """Terms to favour from now on (replaces the list); returns how many the model can spell."""
        return self.engine.set_hotwords(terms if isinstance(terms, str) else list(terms))

    def rename_speaker(self, speaker: str, name: str) -> None:
        self.engine.rename_speaker(speaker, name)

    def stats(self) -> dict[str, Any]:
        """The engine's counters (docs/ENGINE.md): RTF, queue, input_repaired …"""
        text = self.engine._read_text(self.engine._lib.asr_engine_stats_json)  # noqa: SLF001
        return json.loads(text) if text else {}

    # -- internals --------------------------------------------------------
    def _begin(self) -> None:
        if self.closed:
            raise RuntimeError("transcriber is closed")
        with self._lock:
            self._finals.clear()
            self._final_text.clear()
        self._samples = 0
        self._pcm_byte_remainder = b""
        self._resampler = None
        self._base = 0.0
        self._active = True
        self._stats0 = self._loss_stats()

    _LOSS_KEYS = ("span_head_lost_sec", "mix_cancelled_sec", "input_repaired", "session_audio_dropped")

    def _loss_stats(self) -> dict:
        try:
            text = self.engine._read_text(self.engine._lib.asr_engine_stats_json)  # noqa: SLF001
            st = json.loads(text) if text else {}
        except Exception:  # noqa: BLE001 — an engine without the stats (tests' fakes)
            st = {}
        return {k: float(st.get(k, 0) or 0) for k in self._LOSS_KEYS}

    def _integrity(self, segments: list) -> dict:
        """What may be missing from this stream's text: the decoder's inserted
        silence (gaps the OS decoder reported), utterance starts the engine no
        longer held, channels that cancelled in the mix, repaired input."""
        now, before = self._loss_stats(), getattr(self, "_stats0", {}) or {}
        raw: dict = {}
        for k in self._LOSS_KEYS:
            d = now[k] - before.get(k, 0.0)
            raw[k] = now[k] if d < 0 else d  # a reset in between: the count since it
        raw["lost_head_sec"] = sum(s.lost_head_sec for s in segments)
        info = getattr(self, "_decode_info", None) or {}
        raw.update(info)
        raw.setdefault("inserted_silence_sec", 0.0)
        counts = ("output_frames", "source_frames")
        # judged on the raw values: a loss that rounds to 0.000 s is still a loss
        complete = not any(v for k, v in raw.items() if k not in counts)
        out = {k: (v if k in counts or isinstance(v, (bool, int)) else round(v, 3)) for k, v in raw.items()}
        out["complete"] = complete
        return out

    def _push(self, pcm: np.ndarray) -> None:
        if not pcm.size:
            return
        first = self._samples == 0
        self._samples += int(pcm.size)
        self.engine.push_pcm(pcm)
        if first:  # the engine opens the stream's time axis on its first audio
            self._base = float(self.stats().get("stream_offset_sec", 0.0))

    def _transcript(self, doc: dict) -> Transcript:
        segs = []
        for s in doc.get("segments", []):
            text = s.get("normalized") or s.get("text", "")
            segs.append(Segment(
                start=round(float(s.get("start", 0.0)) - self._base, 3),
                end=round(float(s.get("end", 0.0)) - self._base, 3),
                text=text,
                speaker=s.get("speaker") or None,
                speaker_name=s.get("speaker_name") or None,
                asr_text=s.get("text", ""),
                overlapped=bool(s.get("overlapped", False)),
                backchannel=bool(s.get("backchannel", False)),
                language=s.get("language") or None,
                lost_head_sec=float(s.get("lost_head_sec") or 0.0),
            ))
        speakers = [x for x in doc.get("speakers", []) if x]
        return Transcript(segs, speakers, round(self._samples / SAMPLE_RATE, 3))

    def _deliver(self, ev: Event) -> None:
        if self._queueing:
            with self._lock:
                self._queue.append(ev)
        if self.on_event is not None:
            self.on_event(ev)

    def _segment_of(self, raw: dict) -> Optional[int]:
        return self._finals.get((round(float(raw.get("t0_unix", 0.0)), 3), round(float(raw.get("t1_unix", 0.0)), 3)))

    def _on_raw(self, raw: dict) -> None:
        kind = raw.get("type")
        ev: Optional[Event] = None
        if kind == "partial":
            ev = Event("partial", raw.get("text", ""), raw.get("t0", 0.0), raw.get("t1", 0.0),
                       raw.get("speaker"), language=raw.get("language"), raw=raw)
        elif kind == "final":
            with self._lock:
                seg = len(self._final_text)
                self._final_text.append(raw.get("text", ""))
                self._finals[(round(float(raw.get("t0_unix", 0.0)), 3), round(float(raw.get("t1_unix", 0.0)), 3))] = seg
            ev = Event("final", raw.get("text", ""), raw.get("speech_t0", raw.get("t0", 0.0)),
                       raw.get("speech_t1", raw.get("t1", 0.0)), raw.get("speaker"), seg,
                       raw.get("language"), raw=raw)
        elif kind in ("normalized", "correction"):
            with self._lock:
                seg = self._segment_of(raw)
            if kind == "normalized" or raw.get("applied"):
                ev = Event("update", raw.get("text", ""), segment=seg, raw=raw)
            else:
                ev = Event("suggestion", raw.get("text", ""), segment=seg, raw=raw)
        elif kind == "speaker_relabel":
            ev = Event("speakers", raw=raw)
        elif kind == "metrics" and raw.get("warning"):
            ev = Event("warning", raw.get("text", ""), raw=raw)
        elif self.raw_events:
            ev = Event(str(kind), str(raw.get("text", "")), float(raw.get("t0", 0.0) or 0.0),
                       float(raw.get("t1", 0.0) or 0.0), raw.get("speaker"), raw=raw)
        if ev is not None:
            self._deliver(ev)


def transcribe(source: Source, *, sample_rate: Optional[int] = None, **kwargs: Any) -> Transcript:
    """One call: ``transcribe("a.wav", diarization=True)``. Loads the models
    each time; keep a :class:`Transcriber` for several files."""
    with Transcriber(partials=False, **kwargs) as asr:
        return asr.transcribe(source, sample_rate)
