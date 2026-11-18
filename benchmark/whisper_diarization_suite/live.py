"""LiveTranscriber shim over ZipformerRealtimePipeline + microphone."""

from __future__ import annotations

import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from whisper_diarization_suite.audio.capture import MicrophoneStream
from whisper_diarization_suite.audio.level import LevelMeter
from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment


@dataclass
class LiveStatus:
    backlog_seconds: float = 0.0
    dropped_seconds: float = 0.0
    asr_device: str = "CPU"
    capturing: bool = True


class LiveTranscriber:
    def __init__(
        self,
        pipeline: Any,
        *,
        device: int | str | None = None,
        record_path: Path | None = None,
        journal_path: Path | None = None,
        on_segment: Callable[[TranscriptSegment], None] | None = None,
        on_capture_lost: Callable[[str], None] | None = None,
        on_capture_restored: Callable[[str], None] | None = None,
        on_capture_end: Callable[[], None] | None = None,
        stream: Any | None = None,
        channels: int = 1,
        on_record_failed: Callable[[str], None] | None = None,
        record_min_free_mb: float = 0.0,
    ) -> None:
        """The recording is best effort: when it cannot be written (disk full,
        folder gone) or the disk has less than ``record_min_free_mb`` left, it
        stops (``on_record_failed``) and the transcription goes on."""
        self._on_record_failed = on_record_failed
        self._record_min_free_mb = float(record_min_free_mb)
        self._record_checked = 0.0
        self._pipeline = pipeline
        self._channels = max(1, int(channels))
        self._ch_meters: list[LevelMeter] = []
        self._device = device
        self._record_path = record_path
        self._journal_path = journal_path
        self._on_segment = on_segment
        self._on_capture_lost = on_capture_lost
        self._on_capture_restored = on_capture_restored
        self._on_capture_end = on_capture_end
        self._external_stream = stream
        self._active_stream: Any | None = stream
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._thread: threading.Thread | None = None
        self._meter = LevelMeter(16000)
        self._heard = 0.0
        self._paused_seconds = 0.0
        self._pause_started: float | None = None
        self._asr_wall = 0.0
        self._segments: list[TranscriptSegment] = []
        self._capturing = False
        self._wav: wave.Wave_write | None = None

    def _record(self, frame: np.ndarray) -> None:
        try:
            if self._record_min_free_mb > 0 and self._heard - self._record_checked >= 10.0:
                self._record_checked = self._heard
                import shutil

                free = shutil.disk_usage(str(self._record_path.parent)).free / 1e6
                if free < self._record_min_free_mb:
                    self._record_stop(f"ディスクの空きが少ないため録音を止めました（残り {free:.0f} MB）")
                    return
            self._wav.writeframes((np.clip(frame, -1, 1) * 32767).astype(np.int16).tobytes())
        except OSError as exc:
            self._record_stop(f"録音を続けられませんでした: {exc}")

    def _record_stop(self, reason: str) -> None:
        wav, self._wav = self._wav, None
        if wav is not None:
            try:
                wav.close()
            except OSError:
                pass
        if self._on_record_failed:
            try:
                self._on_record_failed(reason)
            except Exception:  # noqa: BLE001
                pass

    def start(self) -> None:
        self._stop.clear()
        self._paused.clear()
        self._pause_started = None
        self._thread = threading.Thread(target=self._run, name="zipformer-live", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        if not self._paused.is_set():
            self._pause_started = time.monotonic()
        self._paused.set()

    def resume(self) -> None:
        self._fold_pause()
        self._paused.clear()

    def stop(self) -> None:
        self._stop.set()
        self._fold_pause()
        if self._thread is not None:
            self._thread.join(15.0)
        if self._on_capture_end:
            self._on_capture_end()

    def _fold_pause(self) -> None:
        """Accumulate wall time spent paused (safe while still paused)."""
        started = self._pause_started
        if started is None:
            return
        self._paused_seconds += max(0.0, time.monotonic() - started)
        self._pause_started = None

    @property
    def paused(self) -> bool:
        return self._paused.is_set()

    @property
    def capturing(self) -> bool:
        return self._capturing

    @property
    def heard_seconds(self) -> float:
        return self._heard

    @property
    def paused_seconds(self) -> float:
        # Include an in-progress pause so callers see growth before resume.
        started = self._pause_started
        extra = (
            max(0.0, time.monotonic() - started)
            if self._paused.is_set() and started is not None
            else 0.0
        )
        return self._paused_seconds + extra

    @property
    def input_level(self):
        return self._meter.level()

    @property
    def channel_levels(self) -> list:
        """Per-channel input level (multichannel capture); [] for one channel."""
        return [m.level() for m in self._ch_meters]

    def describe(self) -> str:
        return f"device={self._device!r}"

    def status(self) -> LiveStatus:
        stream = self._active_stream
        dropped = 0.0
        if stream is not None:
            dropped = float(getattr(stream, "dropped_seconds", 0.0) or 0.0)
        return LiveStatus(
            backlog_seconds=float(
                getattr(self._pipeline, "realtime_lag_seconds", 0.0)
            ),
            dropped_seconds=dropped
            + float(
                getattr(self._pipeline, "dropped_audio_seconds", 0.0) or 0.0
            ),
            asr_device=str(getattr(self._pipeline, "asr_device", "CPU")),
            capturing=self._capturing,
        )

    @property
    def asr_wall_seconds(self) -> float:
        """Capture-thread time spent in ``push_pcm`` / ``flush``."""
        return self._asr_wall

    def result(self) -> TranscriptResult:
        text = "".join(s.text for s in self._segments)
        processing = self._asr_wall
        if processing <= 0:
            processing = float(
                getattr(self._pipeline.stats, "total", 0.0) or 0.0
            )
        return TranscriptResult(
            segments=list(self._segments),
            audio_seconds=self._heard,
            processing_seconds=processing,
            text=text,
        )

    def _run(self) -> None:
        stream = self._external_stream
        owns = stream is None
        prepared = False
        engine: Any = None
        note: Any = None
        try:
            if owns:
                stream = MicrophoneStream(device=self._device, channels=self._channels)
                stream.__enter__()
            self._active_stream = stream
            self._capturing = True
            if self._record_path is not None:
                try:
                    self._wav = wave.open(str(self._record_path), "wb")
                    self._wav.setnchannels(self._channels)
                    self._wav.setsampwidth(2)
                    self._wav.setframerate(16000)
                except OSError as exc:
                    self._record_stop(f"録音を始められませんでした: {exc}")
            if self._journal_path is not None:
                try:
                    self._journal_path.parent.mkdir(parents=True, exist_ok=True)
                    self._journal_path.write_text("", encoding="utf-8")
                except OSError:
                    self._journal_path = None
            # EngineHost may already have called prepare_live; call again so a
            # direct LiveTranscriber.start() path still resets file-job state.
            prepare = getattr(self._pipeline, "prepare_live", None)
            if callable(prepare):
                prepare()
                prepared = True
            engine = getattr(self._pipeline, "streaming_engine", None)
            note = getattr(self._pipeline, "note_live_audio", None)
            stop = self._stop
            for frame in stream.frames(stop):
                multi = getattr(frame, "ndim", 1) == 2
                if multi:
                    # one microphone per speaker: a meter per channel, the
                    # overall meter on the loudest
                    while len(self._ch_meters) < frame.shape[1]:
                        self._ch_meters.append(LevelMeter(16000))
                    for k in range(frame.shape[1]):
                        self._ch_meters[k].update(frame[:, k])
                    level_frame = frame[:, int(np.argmax(np.mean(frame ** 2, axis=0)))]
                else:
                    level_frame = frame
                # Level updates even while paused. Pause duration is wall-clock
                # via pause()/paused_seconds (not only after resume).
                self._meter.update(level_frame)
                if self._paused.is_set():
                    while self._paused.is_set() and not stop.is_set():
                        time.sleep(0.05)
                    if stop.is_set():
                        break
                    self._meter.update(level_frame)
                if stop.is_set():
                    break
                self._heard += len(frame) / 16000.0
                if self._wav is not None:
                    self._record(frame)
                if engine is not None:
                    t_asr = time.perf_counter()
                    if multi and hasattr(engine, "push_pcm_channels"):
                        engine.push_pcm_channels(frame)
                    else:
                        engine.push_pcm(frame.mean(axis=1) if multi else frame)
                    asr_wall = time.perf_counter() - t_asr
                    self._asr_wall += asr_wall
                    if callable(note):
                        note(len(frame), asr_wall)
                    # Collect new finals via pipeline helper if present
                    finals = getattr(
                        self._pipeline, "drain_live_finals", lambda: []
                    )()
                    for seg in finals:
                        self._segments.append(seg)
                        if self._on_segment:
                            self._on_segment(seg)
        except Exception as exc:  # noqa: BLE001 — surface to UI; still finalize
            if self._on_capture_lost:
                try:
                    self._on_capture_lost(f"{type(exc).__name__}: {exc}")
                except Exception:  # noqa: BLE001
                    pass
        finally:
            # Always flush/drain/finalize so file→live emit_partials and
            # on_event stay consistent even when capture errors mid-run.
            try:
                if engine is not None:
                    t_asr = time.perf_counter()
                    try:
                        engine.flush()
                    except Exception:  # noqa: BLE001 — still finalize below
                        pass
                    asr_wall = time.perf_counter() - t_asr
                    self._asr_wall += asr_wall
                    if callable(note):
                        try:
                            note(0, asr_wall)
                        except Exception:  # noqa: BLE001
                            pass
                    for seg in _drain_all(self._pipeline):
                        self._segments.append(seg)
                        if self._on_segment:
                            try:
                                self._on_segment(seg)
                            except Exception:  # noqa: BLE001
                                pass
            finally:
                if prepared:
                    finalize = getattr(
                        self._pipeline, "finalize_live_stats", None
                    )
                    if callable(finalize):
                        try:
                            finalize()
                        except Exception:  # noqa: BLE001
                            pass
            self._capturing = False
            if self._wav is not None:
                try:
                    self._wav.close()
                except OSError:
                    pass
                self._wav = None
            if owns and stream is not None:
                try:
                    stream.__exit__(None, None, None)
                except Exception:
                    pass


def _drain_all(pipeline: Any) -> list:
    """Every final left (the end of a run: none may wait for its 正文 any more)."""
    fn = getattr(pipeline, "drain_live_finals", None)
    if not callable(fn):
        return []
    try:
        return list(fn(everything=True))
    except TypeError:  # a pipeline without the hold
        return list(fn())
