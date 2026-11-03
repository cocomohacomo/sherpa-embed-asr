"""Silero VAD + JA Zipformer simulate-streaming engine."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

from ..community1 import Community1OnlineLabeler
from ..diarization import OnlineSpeakerClusterer
from ..errors import (
    DIAGNOSTIC_CODES,
    Diagnostic,
    ModelLoadError,
    ModelNotReadyError,
)
from ..events import SpeakerTurnMerger
from ..metrics import RtfAccumulator, rss_bytes
from ..polish import (
    STAGE_SUMMARIZE,
    LlmPolishWorker,
    build_polish_worker,
    polish_wants_worker,
    resolve_stages,
)
from .commit import CommitMixin
from .config import AsrHarnessConfig, build_diarizer, provider_base
from .decode import DecodeMixin
from .jobs import _ParallelFinalizer, _UtteranceJob
from .ring import PcmRing
from .stages import JobStagesMixin
from .text import TextMixin, _new_transcript

if TYPE_CHECKING:
    from ..transcript import TranscriptStore

EventCallback = Callable[[dict], None]


@dataclass
class SimulateStreamingAsr(TextMixin, DecodeMixin, JobStagesMixin, CommitMixin):
    """VAD-gated OfflineRecognizer with partial/final events + RTF."""

    config: AsrHarnessConfig
    on_event: Optional[EventCallback] = None
    metrics: RtfAccumulator = field(init=False)
    provider_used: str = field(default="", init=False)
    fell_back_to_cpu: bool = field(default=False, init=False)
    diarizer: Optional[OnlineSpeakerClusterer | Community1OnlineLabeler] = (
        field(default=None, init=False, repr=False)
    )
    polish_worker: Optional[LlmPolishWorker] = field(
        default=None, init=False, repr=False
    )
    # Set by StreamingSession under backlog: 1 = no segmentation pass,
    # 2 = no speaker assignment (suite load-shedding semantics).
    shedding_level: int = field(default=0, init=False)
    _job_seq: int = field(default=0, init=False, repr=False)
    diagnostics: list = field(default_factory=list, init=False, repr=False)
    on_diagnostic: Optional[Callable[["Diagnostic"], None]] = field(
        default=None, init=False, repr=False
    )
    _diag_lock: object = field(default_factory=threading.Lock, init=False, repr=False)
    _finalizer: Optional[_ParallelFinalizer] = field(default=None, init=False, repr=False)
    _dictionary: object = field(default=None, init=False, repr=False)
    _hotwords: str = field(default="", init=False, repr=False)
    # Phase 19: session transcript (finals + latest relabel) for export.
    transcript: "TranscriptStore" = field(default_factory=lambda: _new_transcript(), init=False, repr=False)
    _punct_model: object = field(default=None, init=False, repr=False)
    # Backend fallbacks decided at construction (reported on engine_ready).
    diarization_warnings: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    turn_merger: SpeakerTurnMerger = field(
        default_factory=SpeakerTurnMerger, init=False, repr=False
    )
    # Window for async LLM summarize (does not affect realtime ASR text).
    _polish_finals: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    _polish_final_count: int = field(default=0, init=False, repr=False)
    # LLM interface (llm_context, output only): final ids, reading provider.
    _final_id: int = field(default=0, init=False, repr=False)
    _llm_lock: object = field(default_factory=threading.Lock, init=False, repr=False)
    _llm_reading: object = field(default=None, init=False, repr=False)

    _vad: object = field(default=None, init=False, repr=False)
    _recognizer: object = field(default=None, init=False, repr=False)
    # Absolute-time PCM ring (numpy; survives VAD segment pops). The
    # utterance buffer is the ring range [_buffer_start, ring.end).
    _ring: "PcmRing" = field(init=False, repr=False)
    _buffer_start: int = field(default=0, init=False)
    _vad_fed: int = field(default=0, init=False)
    _speech_started: bool = field(default=False, init=False)
    # Forced VAD cuts (max_speech_sec, see _feed_vad): sherpa-onnx 2.x does not
    # split long speech itself, its buffer only shrinks at a segment end.
    _vad_seg_from: int = field(default=-1, init=False, repr=False)
    _vad_cut_ends: list = field(default_factory=list, init=False, repr=False)
    _vad_cut_watch: bool = field(default=False, init=False, repr=False)
    _vad_cut_ended: int = field(default=-1, init=False, repr=False)
    _vad_last_cut: int = field(default=-1, init=False, repr=False)
    _continue_from: int = field(default=-1, init=False, repr=False)
    _vad_hard_cut: int = field(default=-1, init=False, repr=False)
    _partial_t0: float = field(default=0.0, init=False)
    _last_partial_wall: float = field(default=0.0, init=False, repr=False)
    # Early commit (Phase 14): samples before this were already finalized.
    _committed: int = field(default=0, init=False, repr=False)
    _last_commit_try: int = field(default=0, init=False, repr=False)
    _early_commits: int = field(default=0, init=False, repr=False)
    _sentence_commits: int = field(default=0, init=False, repr=False)
    _turn_commits: int = field(default=0, init=False, repr=False)
    _last_turn_try: int = field(default=0, init=False, repr=False)
    _turn_checked: int = field(default=0, init=False, repr=False)
    _preroll_from: int = field(default=-1, init=False, repr=False)
    _last_partial: object = field(default=None, init=False, repr=False)
    _last_partial_sample: int = field(default=0, init=False, repr=False)
    _last_partial_start: int = field(default=-1, init=False, repr=False)
    _last_partial_cost: float = field(default=0.0, init=False, repr=False)
    _last_partial_len: int = field(default=0, init=False, repr=False)

    WINDOW = 512

    def __post_init__(self) -> None:
        self._ring = PcmRing(self._ring_capacity())
        self.metrics = RtfAccumulator(
            warn_threshold=self.config.rtf_warn_threshold
        )
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())
        self.diarizer = build_diarizer(self.config, self.diarization_warnings)
        if isinstance(self.diarizer, OnlineSpeakerClusterer):
            # Merge for the soft cap after a job's text-less speakers are
            # retracted (stages._retract_textless_speakers).
            self.diarizer.defer_soft_cap = True
        for w in self.diarization_warnings:
            code, _, msg = w.partition(": ")
            self._record_diagnostic(Diagnostic(code, msg, "diarization"))

    def _emit(self, event: dict) -> None:
        if event.get("type") == "metrics" and (
            "warning" in event or event.get("text") in DIAGNOSTIC_CODES
        ):
            code = str(event.get("text") or "warning")
            if code not in ("rtf_ok", "rtf_warn", "engine_ready"):
                self._record_diagnostic(
                    Diagnostic(code, str(event.get("warning", "")), "engine")
                )
        if event.get("type") in ("final", "speaker_relabel"):
            self.transcript.add_event(event)
        if self.on_event:
            self.on_event(event)

    def _record_diagnostic(self, diag: "Diagnostic") -> None:
        with self._diag_lock:
            self.diagnostics.append(diag)
            if len(self.diagnostics) > 1000:
                del self.diagnostics[:-1000]
        if self.on_diagnostic is not None:
            try:
                self.on_diagnostic(diag)
            except Exception:  # noqa: BLE001 — never stop transcription
                pass

    def init(self) -> None:
        try:
            from ..dll_guard import ensure_native_isolation

            ensure_native_isolation()
        except Exception:  # noqa: BLE001 — never block ASR init
            pass
        try:
            from ..sherpa_openvino import ensure_sherpa_openvino

            # Opt-in only (SHERPA_ONNX_OPENVINO=1); CPU is default.
            ensure_sherpa_openvino()
        except Exception:  # noqa: BLE001 — optional until OV rebuild
            pass
        import sherpa_onnx

        cfg = self.config
        for path in (
            cfg.vad_model_path,
            cfg.encoder,
            cfg.decoder,
            cfg.joiner,
            cfg.tokens,
        ):
            if not Path(path).is_file():
                raise ModelNotReadyError(
                    f"Missing model file: {path}. "
                    "Run scripts/fetch_models.sh (or windows/fetch_models.ps1)."
                )

        vad_config = sherpa_onnx.VadModelConfig()
        vad_config.silero_vad.model = cfg.vad_model_path
        vad_config.silero_vad.threshold = float(cfg.vad_threshold)
        vad_config.silero_vad.min_silence_duration = float(
            cfg.vad_min_silence_duration
        )
        vad_config.silero_vad.min_speech_duration = float(
            cfg.vad_min_speech_duration
        )
        vad_config.silero_vad.max_speech_duration = cfg.max_speech_sec
        vad_config.sample_rate = cfg.sample_rate
        vad_config.num_threads = 1
        vad_config.provider = "cpu"
        self._vad = sherpa_onnx.VoiceActivityDetector(
            vad_config,
            buffer_size_in_seconds=max(30, int(cfg.max_speech_sec) + 10),
        )

        self._load_dictionary()
        self._hotwords = self._build_hotwords()

        def _make_recognizer(provider: str):
            # Pass the full ``openvino:config`` string — sherpa splits it.
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                joiner=cfg.joiner,
                tokens=cfg.tokens,
                # Parallel: concurrent Runs on 1 intra-op thread each scale
                # better than one Run on N threads (measured 1.7x @ 2).
                num_threads=1 if self._workers() > 1 else cfg.num_threads_asr,
                sample_rate=cfg.sample_rate,
                feature_dim=80,
                decoding_method=(
                    "modified_beam_search" if self._hotwords else "greedy_search"
                ),
                max_active_paths=max(1, int(cfg.max_active_paths)),
                hotwords_score=float(cfg.hotwords_score),
                provider=provider,
                debug=cfg.debug,
            )

        providers_to_try = [cfg.provider]
        base = provider_base(cfg.provider)
        if base == "openvino":
            providers_to_try.append("cpu")

        last_err: Optional[Exception] = None
        for idx, provider in enumerate(providers_to_try):
            try:
                # OpenVINO may be unavailable in pip wheels; fall back to cpu.
                use = provider
                self._recognizer = _make_recognizer(use)
                self.provider_used = use
                used_base = provider_base(use)
                self.fell_back_to_cpu = idx > 0 or (
                    used_base == "cpu" and base == "openvino"
                )
                # pip sherpa-onnx wheels ship CPU-only ORT; OpenVINO requests
                # still construct a session that silently runs on CPU.
                if base == "openvino" and used_base == "openvino":
                    if os.environ.get("SHERPA_ONNX_OPENVINO", "") != "1":
                        self.fell_back_to_cpu = True
                if base == "openvino" and used_base == "cpu":
                    self.fell_back_to_cpu = True
                break
            except Exception as exc:  # noqa: BLE001 — harness must keep trying
                last_err = exc
                self._recognizer = None
                continue
        if self._recognizer is None:
            raise ModelLoadError(
                f"Failed to create OfflineRecognizer: {last_err}"
            )

        self.metrics.provider_used = self.provider_used
        self.metrics.fell_back_to_cpu = self.fell_back_to_cpu
        self._load_punct_model()
        workers = self._workers()
        if workers > 1 and self._finalizer is None:
            self._finalizer = _ParallelFinalizer(self, workers)

        emb_loaded = False
        seg_loaded = False
        dia_backend = "off"
        if self.diarizer is not None:
            if isinstance(self.diarizer, Community1OnlineLabeler):
                dia_backend = self.diarizer.backend_name
                emb_loaded = bool(self.diarizer._ready)
                if self.config.embedding_model:
                    self.diarizer.try_load_embedding_model(
                        self.config.embedding_model
                    )
            else:
                dia_backend = "embedding"
                if self.config.embedding_model:
                    emb_loaded = self.diarizer.try_load_embedding_model(
                        self.config.embedding_model
                    )
                cfg_d = self.diarizer.config
                if (
                    self.config.segmentation_model
                    and (cfg_d.seg_overlap or cfg_d.seg_aizuchi)
                ):
                    seg_loaded = self.diarizer.try_load_segmentation_model(
                        self.config.segmentation_model
                    )
                    if not seg_loaded:
                        msg = (
                            "overlap/aizuchi off "
                            f"({self.config.segmentation_model})"
                        )
                        self.diarization_warnings.append(
                            f"segmentation_missing: {msg}"
                        )
                        self._record_diagnostic(
                            Diagnostic("segmentation_missing", msg, "diarization")
                        )

        polish_ready = False
        polish_stages = resolve_stages(
            self.config.polish_level, self.config.polish.stages
        )
        if self.polish_worker is not None:
            polish_ready = True  # init() called again: keep the running worker
        elif polish_wants_worker(self.config.polish_level, self.config.polish):
            self.polish_worker = build_polish_worker(self.config.polish)
            polish_ready = self.polish_worker is not None
            if self.polish_worker is not None:
                self.polish_worker.start()

        self._emit(
            {
                "type": "metrics",
                "text": "engine_ready",
                "provider_used": self.provider_used,
                "fell_back_to_cpu": self.fell_back_to_cpu,
                "diarization": self.diarizer is not None,
                "diarization_backend": dia_backend,
                "diarization_warnings": list(self.diarization_warnings),
                "diarization_segmentation_loaded": seg_loaded,
                "diarization_embedding_loaded": emb_loaded,
                "max_speakers": self.config.max_speakers,
                "diarization_soft_cap": self.config.diarization_soft_cap,
                "polish_level": self.config.polish_level,
                "polish_stages": polish_stages,
                "polish_available": polish_ready,
                "polish_async": True,
                "asr_realtime": True,
                "rss_bytes": rss_bytes(),
            }
        )
        if self.config.llm_context:
            from ..llm_context import default_reading_provider

            if (self.config.llm_context_reading or "off").lower() == "auto":
                self._llm_reading = default_reading_provider()
            self._emit(self.llm_session())

    def _workers(self) -> int:
        """Effective pool size (community-1 labeler is not thread-safe)."""
        n = int(self.config.parallel_workers)
        if n <= 0:
            n = max(1, min(4, (os.cpu_count() or 2) - 1))
        if isinstance(self.diarizer, Community1OnlineLabeler):
            return 1
        return n

    @property
    def pending_seconds(self) -> float:
        """Audio finalized by VAD but not yet emitted (parallel back-end)."""
        return self._finalizer.pending_seconds if self._finalizer else 0.0

    def drain(self) -> None:
        """Wait until every finalized utterance has been emitted."""
        if self._finalizer is not None:
            self._finalizer.drain()


    @property
    def _stream_time(self) -> float:
        return self._ring.end / float(self.config.sample_rate)

    @property
    def _samples_seen(self) -> int:
        return self._ring.end

    def _ring_capacity(self) -> int:
        """Longest open utterance + both pads + pre-roll (bounded RSS).

        The open utterance is bounded by the VAD cut (max_speech_sec) and,
        when early commits run, by their forced cut (factor x
        early_commit_sec, 12 s by default): with max_speech_sec below that
        the ring dropped the head of long utterances."""
        cfg = self.config
        pad = float(cfg.vad_speech_pad_sec)
        longest = float(cfg.max_speech_sec)
        if float(cfg.early_commit_sec) > 0 and float(cfg.early_commit_force_factor) > 0:
            longest = max(longest, float(cfg.early_commit_force_factor) * float(cfg.early_commit_sec))
        sec = longest + 2.0 * pad + 2.0
        return int(sec * float(cfg.sample_rate))


    def _decode(
        self,
        samples,
        t0: float,
        t1: float,
        is_final: bool,
    ) -> None:
        """Partial decode; finals route through :meth:`_finalize_audio`."""
        if samples is None or len(samples) == 0:
            return
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if is_final:
            # Back-compat entry: the whole range is treated as speech.
            self._finalize_audio(audio, t0, t0, t1)
            return
        if self._finalizer is not None:
            # Partials are disposable: skipped while finals are queued.
            self._finalizer.submit_partial(audio, t0, t1)
            return
        text, wall = self._run_asr(audio)
        self._emit_partial(text, wall, audio.size, t0, t1)

    def _emit_partial(
        self, text: str, wall: float, n: int, t0: float, t1: float
    ) -> None:
        from ..textpost import convert_numerals

        audio_sec = n / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=False
        )
        self._last_partial_cost = float(wall)
        text = convert_numerals(text, self.config.numerals)
        self._emit(
            {
                "type": "partial",
                "text": text,
                "t0": t0,
                "t1": t1,
                "rtf": sample.rtf,
                "audio_sec": audio_sec,
                "wall_sec": wall,
                "provider_used": self.provider_used,
            }
        )

    def _finalize_span(
        self,
        core_start: int,
        core_end: int,
        pad_start: int,
        pad_end: int,
        fallback: Optional[np.ndarray] = None,
        *,
        cut_end: bool = False,
    ) -> None:
        """Finalize one utterance given absolute sample bounds.

        ``core_*`` is the VAD speech span (diarization / speaker turns);
        ``pad_*`` widens it by ``vad_speech_pad_sec`` for ASR only.
        """
        sr = float(self.config.sample_rate)
        audio = self._ring.slice(pad_start, pad_end)
        if (
            self._ring.start > core_start or audio.size == 0
        ) and fallback is not None:
            # Ring lost the head (should not happen within capacity).
            audio = np.asarray(fallback, dtype=np.float32).reshape(-1)
            pad_start = core_start
            core_end = core_start + audio.size
        else:
            # pad_end may lie in the future (not yet pushed) → clip.
            pad_start = max(pad_start, self._ring.start)
        self._finalize_audio(
            audio,
            pad_start / sr,
            core_start / sr,
            min(core_end, pad_start + audio.size) / sr,
            cut_end=cut_end,
        )

    def _finalize_audio(
        self,
        audio: np.ndarray,
        audio_t0: float,
        speech_t0: float,
        speech_t1: float,
        *,
        cut_end: bool = False,
    ) -> None:
        """Diarize (split at speaker changes when supported), then ASR.

        Serial path runs the stages inline; with ``parallel_workers > 1``
        the job goes to :class:`_ParallelFinalizer` (stateless stages on a
        pool, ordered stages on dedicated threads → identical output).
        """
        if audio.size == 0:
            return
        sr = float(self.config.sample_rate)
        c0 = min(audio.size, max(0, int(round((speech_t0 - audio_t0) * sr))))
        c1 = min(audio.size, max(c0, int(round((speech_t1 - audio_t0) * sr))))
        if c1 <= c0:
            c0, c1 = 0, audio.size
        self._job_seq += 1
        job = _UtteranceJob(self._job_seq, audio, audio_t0, c0, c1, cut_end=cut_end)
        if self._finalizer is not None:
            self._finalizer.submit(job)
            return
        self._analyze_job(job)
        self._label_job(job)
        if self._segment_decode(job):
            self._split_segment(job, *self._run_asr_detail(job.audio))
        else:
            for piece in job.pieces:
                piece.text, piece.wall, piece.times, piece.tokens = self._run_asr_detail(audio[piece.lo : piece.hi])
        self._emit_job(job)


    def push_pcm(self, samples) -> None:
        if self._vad is None:
            raise RuntimeError("SimulateStreamingAsr.init() must be called before push_pcm()")
        chunk = np.asarray(samples, dtype=np.float32).reshape(-1)
        if chunk.size == 0:
            return
        sr = float(self.config.sample_rate)
        abs_t0 = self._ring.end / sr
        self._ring.append(chunk)
        # Feed community-1 streaming diarizer with absolute-time PCM.
        if isinstance(self.diarizer, Community1OnlineLabeler):
            try:
                self.diarizer.accept_pcm(chunk, absolute_t0=abs_t0)
            except Exception:  # noqa: BLE001 — fail-open like assign()
                pass
        window = self.WINDOW
        end = self._ring.end

        while self._vad_fed + window <= end:
            self._vad.accept_waveform(
                self._ring.slice(self._vad_fed, self._vad_fed + window)
            )
            detected = self._vad.is_speech_detected()
            if (not self._speech_started) and detected:
                self._speech_started = True
                self._partial_t0 = self._vad_fed / sr
                self._last_partial_wall = 0.0
            self._vad_fed += window
            self._limit_vad_segment(detected)

        if not self._speech_started:
            # Keep enough pre-roll for onset; old 10*window (~0.2s) clipped JA.
            keep = max(
                10 * window,
                int((float(self.config.vad_speech_pad_sec) + 0.5) * sr),
            )
            self._buffer_start = max(self._buffer_start, end - keep)
        else:
            self._maybe_early_commit(end)
            self._maybe_turn_commit(end)
        if self._speech_started and self.config.emit_partials:
            # Partial refresh of the open utterance (simulate-streaming).
            # "stream" clock = every partial_interval_sec of audio
            # (deterministic, used by evaluation); "wall" = real time.
            interval = float(self.config.partial_interval_sec)
            now = time.perf_counter()
            if self.config.partial_clock == "stream":
                due = end - self._last_partial_sample >= int(interval * sr)
            else:
                duty = float(self.config.partial_max_duty)
                wait = interval
                if 0.0 < duty < 1.0:
                    wait = max(interval, self._last_partial_cost * (1.0 / duty - 1.0))
                due = now - self._last_partial_wall > wait
            growth = float(self.config.partial_growth)
            if due and growth > 0.0 and self._last_partial_start == self._buffer_start:
                # Same open utterance: wait for geometric growth.
                due = end - self._buffer_start >= (1.0 + growth) * self._last_partial_len
            if due:
                self._partial_decode(self._buffer_start, end)
                # Measured from the end of the decode (duty cycle above).
                self._last_partial_wall = time.perf_counter()
                self._last_partial_sample = end
                self._last_partial_start = self._buffer_start
                self._last_partial_len = end - self._buffer_start
            self._maybe_sentence_commit(end)

        pad = int(float(self.config.vad_speech_pad_sec) * sr)
        while not self._vad.empty():
            seg = self._vad.front
            raw = np.asarray(seg.samples, dtype=np.float32).reshape(-1)
            core_start = int(getattr(seg, "start", 0))
            core_end = core_start + raw.size
            self._vad.pop()
            forced = core_end in self._vad_cut_ends
            if forced:
                self._vad_cut_ends.remove(core_end)
                if self._continues_across_vad_cut():
                    # Not an utterance end: the open utterance goes on (early
                    # commits keep finalizing it); the next segment closes it.
                    if self._continue_from < 0:
                        self._continue_from = core_start
                    continue
            fallback = raw
            if self._continue_from >= 0:
                # Closes an utterance that began before a forced VAD cut: the
                # ring holds it (early commits bound the open part).
                core_start, fallback = self._continue_from, None
                self._continue_from = -1
            pad_start = max(0, core_start - pad)
            pad_end = core_end + pad
            if core_start == self._vad_hard_cut:
                pad_start = core_start  # the other side of a hard cut: no overlap
                self._vad_hard_cut = -1
            if forced:
                pad_end = core_end  # hard cut (no early commit): no overlap either
                self._vad_hard_cut = core_end
            if self._committed > core_start:
                # Head already finalized by early commit: only the rest.
                raw = raw[min(raw.size, self._committed - core_start) :]
                core_start = self._committed
                pad_start = self._take_preroll(core_start)
            self._preroll_from = -1
            if core_end > core_start:
                self._finalize_span(
                    core_start,
                    core_end,
                    pad_start,
                    pad_end,
                    fallback=fallback,
                )
            self._buffer_start = self._ring.end
            self._speech_started = False
        if self._vad_cut_ended >= 0 and not self._vad_cut_ends:
            cut, self._vad_cut_ended = self._vad_cut_ended, -1
        else:
            cut = -1
        if cut >= 0 and self._continue_from >= 0:
            # Speech stopped right at a forced cut: close the open utterance.
            start, self._continue_from = self._continue_from, -1
            pad_start = max(0, start - pad)
            if self._committed > start:
                start = self._committed
                pad_start = self._take_preroll(start)
            self._preroll_from = -1
            if cut > start:
                self._finalize_span(start, cut, pad_start, cut + pad)
            self._buffer_start = self._ring.end
            self._speech_started = False

    def _continues_across_vad_cut(self) -> bool:
        """Early commits (with a forced cut) bound the open utterance, so a
        forced VAD cut need not end it; without them the cut is a hard split
        (the documented max_speech_sec behaviour) so the ring keeps up."""
        cfg = self.config
        return float(cfg.early_commit_sec) > 0 and float(cfg.early_commit_force_factor) > 0

    def _limit_vad_segment(self, detected: bool) -> None:
        """Cut the VAD's open segment at max_speech_sec (after each window).

        sherpa-onnx 2.x does not split long speech (past max_speech_duration
        it only raises the threshold): its buffer, trimmed only at a segment
        end, outgrew its capacity ("Overflow! ... Increase capacity", every
        ~10th ReazonSpeech segment > 20 s, up to 47 s at SNR 10) and grows
        without bound in endless speech-like noise, copying the whole segment
        every 32 ms. flush() emits the segment so far and frees the buffer;
        the next window starts a new segment exactly at the cut.
        """
        if self._vad_cut_watch:
            # First window after a forced cut: does the speech go on?
            self._vad_cut_watch = False
            if not detected:
                self._vad_cut_ended = self._vad_last_cut
        if not detected:
            self._vad_seg_from = -1
            return
        if self._vad_seg_from < 0:
            self._vad_seg_from = self._vad_fed - self.WINDOW
            return
        limit = int(float(self.config.max_speech_sec) * float(self.config.sample_rate))
        if limit > 0 and self._vad_fed - self._vad_seg_from >= limit:
            self._vad.flush()
            self._vad_cut_ends.append(self._vad_fed)  # a forced segment ends at the fed edge
            self._vad_last_cut = self._vad_fed
            self._vad_cut_watch = True
            self._vad_seg_from = -1

    def _partial_decode(self, start: int, end: int) -> None:
        """Decode the open utterance; keep its tokens for sentence commit."""
        sr = float(self.config.sample_rate)
        audio = self._ring.slice(start, end)
        if audio.size == 0:
            return
        if self._finalizer is not None:
            self._finalizer.submit_partial(audio, self._partial_t0, end / sr, start)
            return
        text, wall, toks = self._run_asr_tokens(audio)
        self._set_partial_tokens(start, toks)
        self._emit_partial(text, wall, audio.size, self._partial_t0, end / sr)

    def _set_partial_tokens(self, start: int, toks) -> None:  # noqa: ANN001
        with self._diag_lock:
            self._last_partial = (start, toks) if toks else None


    def _request_polish(self, text: str, t0: float, t1: float) -> None:
        """Enqueue LLM stages without blocking realtime ASR emission."""
        text = (text or "").strip()
        if not text or self.polish_worker is None:
            return
        stages = resolve_stages(
            self.config.polish_level, self.config.polish.stages
        )
        if stages:
            self.polish_worker.request(
                text,
                self.config.polish_level,
                stages=stages,
                t0=t0,
                t1=t1,
                on_done=self._emit,
            )
        every = int(self.config.polish.summarize_every_finals)
        level = (self.config.polish_level or "").lower()
        want_sum = (
            every > 0
            or self.config.polish.summarize_on_flush
            or level in ("summarize", "summary")
        )
        if not want_sum:
            return
        self._polish_finals.append(text)
        self._polish_final_count += 1
        if every > 0 and self._polish_final_count % every == 0:
            # One window = the finals since the previous summary (the prompt
            # must not grow with the meeting).
            self._request_summarize(t0=t0, t1=t1, clear=True)

    def _request_summarize(
        self,
        *,
        t0: float = 0.0,
        t1: float = 0.0,
        clear: bool = False,
    ) -> None:
        if self.polish_worker is None or not self._polish_finals:
            return
        blob = "\n".join(self._polish_finals).strip()
        if clear:
            self._polish_finals.clear()
        if not blob:
            return
        self.polish_worker.request(
            blob,
            STAGE_SUMMARIZE,
            stages=[STAGE_SUMMARIZE],
            t0=t0,
            t1=t1,
            on_done=self._emit,
            emit_each_stage=True,
        )

    def flush(self) -> None:
        self._flush_tail()
        self.drain()
        self._flush_finish()

    def _flush_tail(self) -> None:
        end = self._ring.end
        if self._speech_started and end > self._buffer_start:
            sr = float(self.config.sample_rate)
            pad = int(float(self.config.vad_speech_pad_sec) * sr)
            start = self._buffer_start
            pad_start = (
                start if self._committed >= start else max(0, start - pad)
            )
            # Absolute ring slice so onset before speech_started is kept.
            self._finalize_span(start, end, max(pad_start, self._committed), end)

    def _flush_finish(self) -> None:
        if self.diarizer is not None:
            if isinstance(self.diarizer, Community1OnlineLabeler):
                try:
                    self.diarizer.finalize()
                except Exception:  # noqa: BLE001 — fail-open
                    pass
            for turn_ev in self.turn_merger.close_open():
                self._emit(turn_ev.to_dict())
            if self.config.relabel_on_flush:
                self.relabel_speakers()
        if self.config.polish.summarize_on_flush or (
            (self.config.polish_level or "").lower()
            in ("summarize", "summary")
        ):
            self._request_summarize(
                t0=0.0,
                t1=self._stream_time,
                clear=True,
            )
        self.reset()

    def reset(self) -> None:
        if self._finalizer is not None:
            if self._finalizer.failed:
                # The failure was raised from submit()/drain() already; a
                # fresh back-end lets the next session run.
                self._finalizer.close()
                self._finalizer = _ParallelFinalizer(self, self._workers())
            else:
                self._finalizer.drain()
        self._ring.clear()
        self._buffer_start = 0
        self._committed = 0
        self._last_commit_try = 0
        self._last_turn_try = 0
        self._turn_checked = 0
        self._preroll_from = -1
        self._last_partial = None
        self._last_partial_sample = 0
        self._last_partial_start = -1
        self._last_partial_len = 0
        self._vad_fed = 0
        self._speech_started = False
        self._vad_seg_from = -1
        self._vad_cut_ends = []
        self._vad_cut_watch = False
        self._vad_cut_ended = -1
        self._vad_last_cut = -1
        self._continue_from = -1
        self._vad_hard_cut = -1
        self._partial_t0 = 0.0
        self._last_partial_wall = 0.0
        self._last_partial_cost = 0.0
        if self._vad is not None:
            self._vad.reset()
        # Keep diarization prototypes across flush of one utterance buffer;
        # call reset_diarization() for a fresh speaker space.
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def relabel_speakers(self) -> list[dict]:
        """Session-level speaker re-clustering (Phase 17).

        Emits one ``speaker_relabel`` event listing every labeled piece of
        the session (since the last :meth:`reset_diarization`) with its live
        and corrected speaker id; hosts rewrite the stored transcript with
        it. Live labels and prototypes are unchanged.
        """
        dia = self.diarizer
        if not isinstance(dia, OnlineSpeakerClusterer):
            return []
        try:
            segs = dia.relabel()
        except Exception as exc:  # noqa: BLE001 — fail-open: keep live labels
            self._emit({"type": "metrics", "text": "relabel_failed", "warning": str(exc)})
            return []
        return self._emit_relabel(segs, final=True)

    # --- LLM accuracy interface (docs/LLM_INTERFACE.md) -------------------
    # Output only: the engine streams llm_session / llm_context; what an LLM
    # makes of them is the consumer's business (nothing is fed back).
    def llm_session(self) -> dict:
        """The ``llm_session`` record (schema, language, model, dictionary)."""
        from ..llm_context import session_record

        return session_record(
            language="ja",
            asr_model=Path(self.config.model_dir).name,
            dictionary=self._dictionary,
            sample_rate=int(self.config.sample_rate),
        )

    def set_llm_reading_provider(self, provider) -> None:  # noqa: ANN001
        """Kana reading function for llm_context (``str -> str``, None = off).

        The built-in one (pykakasi, ``llm_context_reading="auto"``) is a
        best-effort default; a host with MeCab / UniDic should pass its own.
        """
        self._llm_reading = provider

    def _next_final_id(self) -> int:
        with self._llm_lock:
            self._final_id += 1
            return self._final_id

    def _emit_llm_context(self, final_ev: dict, tokens, token_t0: float, edits: list, cut_end: bool) -> None:  # noqa: ANN001
        from ..llm_context import context_record

        self._emit(
            context_record(
                final_ev,
                tokens=tokens,
                token_t0=token_t0,
                dictionary_edits=edits,
                cut_end=cut_end,
                low_logprob=float(self.config.llm_context_low_logprob),
                reading=self._llm_reading,  # type: ignore[arg-type]
                postprocess={"punctuation": self.config.punctuation, "numerals": self.config.numerals},
            )
        )

    def reset_diarization(self) -> None:
        """Clear online speaker prototypes and the transcript (new meeting)."""
        self.transcript.clear()
        if self.diarizer is not None:
            self.diarizer.reset()
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def close(self) -> None:
        """Release polish worker / session resources (idempotent)."""
        if self._finalizer is not None:
            self._finalizer.close()
            self._finalizer = None
        if self.polish_worker is not None:
            self.polish_worker.close()
            self.polish_worker = None
