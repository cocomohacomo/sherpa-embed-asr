"""Silero VAD + JA Zipformer simulate-streaming (Python measurement path)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .community1 import Community1OnlineLabeler, models_ready
from .diarization import DiarizationConfig, OnlineSpeakerClusterer
from .events import SpeakerTurnMerger, TranscriptSegment, TurnOptions
from .metrics import RtfAccumulator, WallTimer, rss_bytes
from .polish import (
    STAGE_SUMMARIZE,
    Lfm3PolishWorker,
    PolishConfig,
    build_polish_worker,
    polish_wants_worker,
    resolve_stages,
)

EventCallback = Callable[[dict], None]


def provider_base(provider: str) -> str:
    """Return the EP name before an optional ``:config`` suffix."""
    return provider.split(":", 1)[0].strip().lower()


def resolve_provider_string(provider: str, root: Path) -> str:
    """Keep ``openvino:config`` intact; make the config path absolute.

    sherpa-onnx parses ``provider:config-file`` itself (see session.cc
    ``SplitProviderAndConfig``). Callers must **not** strip the suffix.
    """
    base, sep, rest = provider.partition(":")
    if not sep or base.strip().lower() != "openvino":
        return provider
    cfg_path = Path(rest.strip().strip("\"'"))
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    return f"openvino:{cfg_path}"


@dataclass
class AsrHarnessConfig:
    """Mirrors native AsrConfig defaults (CPU default; OpenVINO opt-in)."""

    model_dir: str = (
        "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    )
    vad_model_path: str = "models/silero_vad.int8.onnx"
    vad_threshold: float = 0.35
    vad_min_silence_duration: float = 0.25
    vad_min_speech_duration: float = 0.1
    # Extra audio around each VAD segment (onset/offset clip guard).
    vad_speech_pad_sec: float = 0.35
    encoder: str = "encoder-epoch-99-avg-1.int8.onnx"
    decoder: str = "decoder-epoch-99-avg-1.onnx"
    joiner: str = "joiner-epoch-99-avg-1.int8.onnx"
    tokens: str = "tokens.txt"
    provider: str = "cpu"
    sample_rate: int = 16000
    num_threads_asr: int = 2
    max_speech_sec: float = 20.0
    rtf_warn_threshold: float = 1.2
    enable_diarization: bool = False
    # Product default: Phase8 embedding. community1 is opt-in
    # (config / --backend / ASR_DIARIZATION_BACKEND); see PHASE10.
    diarization_backend: str = "embedding"
    community1_model_dir: str = "models/diarization"
    # encoder_mean matches suite batch DER; community1 = masked pooling.
    community1_speaker_embedding: str = "encoder_mean"
    # 0 = unbounded for embedding backend; community1 hard-caps at 3.
    max_speakers: int = 0
    diarization_soft_cap: int = 32
    # Phase8 embedding default (0.35). community1 opt-in uses 0.2.
    diarization_similarity: float = 0.35
    diarization_sticky_similarity: float = 0.20
    diarization_speaker_memory: int = 50
    diarization_gap_seconds: float = 2.5
    embedding_model: str = (
        "models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    polish_level: str = "off"
    polish_residency: str = "lazy_unload"
    polish: PolishConfig = field(default_factory=PolishConfig)
    # Intermediate partial Offline decodes (UI); disable for CER RTF gate.
    emit_partials: bool = True
    debug: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> "AsrHarnessConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        asr = data.get("asr", {})
        vad = data.get("vad", {})
        dia = data.get("diarization", {})
        polish_obj = data.get("polish", {})
        residency = str(
            data.get(
                "polish_residency",
                polish_obj.get("residency", cls.polish_residency)
                if isinstance(polish_obj, dict)
                else cls.polish_residency,
            )
        )
        model_dir = asr.get(
            "model_dir",
            cls.model_dir,
        )
        return cls(
            model_dir=model_dir,
            vad_model_path=vad.get("model", cls.vad_model_path),
            vad_threshold=float(
                vad.get("threshold", cls.vad_threshold)
            ),
            vad_min_silence_duration=float(
                vad.get(
                    "min_silence_duration",
                    cls.vad_min_silence_duration,
                )
            ),
            vad_min_speech_duration=float(
                vad.get(
                    "min_speech_duration",
                    cls.vad_min_speech_duration,
                )
            ),
            vad_speech_pad_sec=float(
                vad.get("speech_pad_sec", cls.vad_speech_pad_sec)
            ),
            encoder=asr.get("encoder", cls.encoder),
            decoder=asr.get("decoder", cls.decoder),
            joiner=asr.get("joiner", cls.joiner),
            tokens=asr.get("tokens", cls.tokens),
            provider=data.get("provider", cls.provider),
            sample_rate=int(data.get("sample_rate", 16000)),
            num_threads_asr=int(data.get("num_threads_asr", 2)),
            max_speech_sec=float(data.get("max_speech_sec", 20)),
            rtf_warn_threshold=float(data.get("rtf_warn_threshold", 1.2)),
            enable_diarization=bool(
                data.get(
                    "enable_diarization",
                    dia.get("enabled", False),
                )
            ),
            diarization_backend=str(
                dia.get("backend", cls.diarization_backend)
            ).strip().lower()
            or cls.diarization_backend,
            community1_model_dir=str(
                dia.get("community1_model_dir", cls.community1_model_dir)
            ),
            community1_speaker_embedding=str(
                dia.get(
                    "speaker_embedding",
                    cls.community1_speaker_embedding,
                )
            ),
            max_speakers=int(
                data.get("max_speakers", dia.get("max_speakers", 0))
            ),
            diarization_soft_cap=int(dia.get("soft_cap", 32)),
            diarization_similarity=float(
                dia.get("similarity_threshold", cls.diarization_similarity)
            ),
            diarization_sticky_similarity=float(
                dia.get("sticky_similarity", 0.20)
            ),
            diarization_speaker_memory=int(dia.get("speaker_memory", 50)),
            diarization_gap_seconds=float(
                dia.get("speaker_gap_seconds", 2.5)
            ),
            embedding_model=str(
                dia.get("embedding_model", cls.embedding_model)
            ),
            polish_level=str(data.get("polish_level", "off")),
            polish_residency=residency,
            polish=PolishConfig.from_json_obj(
                polish_obj if isinstance(polish_obj, dict) else {},
                residency=residency,
            ),
            emit_partials=bool(data.get("emit_partials", True)),
            debug=bool(data.get("debug", False)),
        )

    def resolve(self, root: Path | None = None) -> "AsrHarnessConfig":
        root = root or Path.cwd()

        def _p(p: str) -> str:
            path = Path(p)
            if path.is_absolute():
                return str(path)
            return str((root / path).resolve())

        model_dir = _p(self.model_dir)
        emb = self.embedding_model
        emb_resolved = _p(emb) if emb else ""
        c1_dir = self.community1_model_dir
        c1_resolved = _p(c1_dir) if c1_dir else ""
        # Opt-in override (product default remains embedding).
        env_backend = os.environ.get(
            "ASR_DIARIZATION_BACKEND", ""
        ).strip().lower()
        dia_backend = (
            env_backend if env_backend else self.diarization_backend
        )
        return AsrHarnessConfig(
            model_dir=model_dir,
            vad_model_path=_p(self.vad_model_path),
            vad_threshold=self.vad_threshold,
            vad_min_silence_duration=self.vad_min_silence_duration,
            vad_min_speech_duration=self.vad_min_speech_duration,
            vad_speech_pad_sec=self.vad_speech_pad_sec,
            encoder=str(Path(model_dir) / self.encoder)
            if not Path(self.encoder).is_absolute()
            and "/" not in self.encoder.replace("\\", "/")
            else _p(self.encoder),
            decoder=str(Path(model_dir) / self.decoder)
            if not Path(self.decoder).is_absolute()
            and "/" not in self.decoder.replace("\\", "/")
            else _p(self.decoder),
            joiner=str(Path(model_dir) / self.joiner)
            if not Path(self.joiner).is_absolute()
            and "/" not in self.joiner.replace("\\", "/")
            else _p(self.joiner),
            tokens=str(Path(model_dir) / self.tokens)
            if not Path(self.tokens).is_absolute()
            and "/" not in self.tokens.replace("\\", "/")
            else _p(self.tokens),
            provider=resolve_provider_string(self.provider, root),
            sample_rate=self.sample_rate,
            num_threads_asr=self.num_threads_asr,
            max_speech_sec=self.max_speech_sec,
            rtf_warn_threshold=self.rtf_warn_threshold,
            enable_diarization=self.enable_diarization,
            diarization_backend=dia_backend,
            community1_model_dir=c1_resolved,
            community1_speaker_embedding=self.community1_speaker_embedding,
            max_speakers=self.max_speakers,
            diarization_soft_cap=self.diarization_soft_cap,
            diarization_similarity=self.diarization_similarity,
            diarization_sticky_similarity=self.diarization_sticky_similarity,
            diarization_speaker_memory=self.diarization_speaker_memory,
            diarization_gap_seconds=self.diarization_gap_seconds,
            embedding_model=emb_resolved,
            polish_level=self.polish_level,
            polish_residency=self.polish_residency,
            polish=self.polish.resolve(root),
            emit_partials=self.emit_partials,
            debug=self.debug,
        )


@dataclass
class SimulateStreamingAsr:
    """VAD-gated OfflineRecognizer with partial/final events + RTF."""

    config: AsrHarnessConfig
    on_event: Optional[EventCallback] = None
    metrics: RtfAccumulator = field(init=False)
    provider_used: str = field(default="", init=False)
    fell_back_to_cpu: bool = field(default=False, init=False)
    diarizer: Optional[OnlineSpeakerClusterer | Community1OnlineLabeler] = (
        field(default=None, init=False, repr=False)
    )
    polish_worker: Optional[Lfm3PolishWorker] = field(
        default=None, init=False, repr=False
    )
    turn_merger: SpeakerTurnMerger = field(
        default_factory=SpeakerTurnMerger, init=False, repr=False
    )
    # Window for async LFM summarize (does not affect realtime ASR text).
    _polish_finals: list[str] = field(
        default_factory=list, init=False, repr=False
    )
    _polish_final_count: int = field(default=0, init=False, repr=False)

    _vad: object = field(default=None, init=False, repr=False)
    _recognizer: object = field(default=None, init=False, repr=False)
    _buffer: list[float] = field(default_factory=list, init=False)
    _offset: int = field(default=0, init=False)
    _speech_started: bool = field(default=False, init=False)
    _stream_time: float = field(default=0.0, init=False)
    _partial_t0: float = field(default=0.0, init=False)
    # Absolute PCM ring for speech_pad (survives VAD segment pops).
    _ring: list[float] = field(default_factory=list, init=False)
    _ring_start_sample: int = field(default=0, init=False)
    _samples_seen: int = field(default=0, init=False)

    WINDOW = 512

    def __post_init__(self) -> None:
        self.metrics = RtfAccumulator(
            warn_threshold=self.config.rtf_warn_threshold
        )
        self.turn_merger = SpeakerTurnMerger(TurnOptions())
        if self.config.enable_diarization:
            emb_cfg = DiarizationConfig(
                enabled=True,
                max_speakers=self.config.max_speakers,
                soft_cap=self.config.diarization_soft_cap,
                similarity_threshold=self.config.diarization_similarity,
                sticky_similarity=(
                    self.config.diarization_sticky_similarity
                ),
                speaker_memory=self.config.diarization_speaker_memory,
                speaker_gap_seconds=self.config.diarization_gap_seconds,
                embedding_model=self.config.embedding_model,
                sample_rate=self.config.sample_rate,
            )
            backend = (
                self.config.diarization_backend or "embedding"
            ).lower()
            use_c1 = backend in ("community1", "suite_port", "pyannote")
            c1_dir = self.config.community1_model_dir
            need_proj = (
                self.config.community1_speaker_embedding == "community1"
            )
            if use_c1 and models_ready(c1_dir, need_projection=need_proj):
                # Opt-in only: ASR-segment E2E DER not better than embedding.
                c1_sim = self.config.diarization_similarity
                if c1_sim >= 0.3:
                    c1_sim = 0.2  # suite community-1 default
                self.diarizer = Community1OnlineLabeler(
                    model_dir=c1_dir,
                    similarity_threshold=c1_sim,
                    max_speakers=self.config.max_speakers or 3,
                    speaker_memory=self.config.diarization_speaker_memory,
                    speaker_embedding=(
                        self.config.community1_speaker_embedding
                    ),
                    num_threads=self.config.num_threads_asr,
                    sample_rate=self.config.sample_rate,
                    fallback_cfg=emb_cfg,
                )
            else:
                if use_c1:
                    # Requested community1 but models missing → embedding.
                    emb_cfg.similarity_threshold = max(
                        emb_cfg.similarity_threshold, 0.35
                    )
                self.diarizer = OnlineSpeakerClusterer(emb_cfg)

    def _emit(self, event: dict) -> None:
        if self.on_event:
            self.on_event(event)

    def init(self) -> None:
        try:
            from .dll_guard import ensure_native_isolation

            ensure_native_isolation()
        except Exception:  # noqa: BLE001 — never block ASR init
            pass
        try:
            from .sherpa_openvino import ensure_sherpa_openvino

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
                raise FileNotFoundError(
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
            vad_config, buffer_size_in_seconds=20
        )

        def _make_recognizer(provider: str):
            # Pass the full ``openvino:config`` string — sherpa splits it.
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                joiner=cfg.joiner,
                tokens=cfg.tokens,
                num_threads=cfg.num_threads_asr,
                sample_rate=cfg.sample_rate,
                feature_dim=80,
                decoding_method="greedy_search",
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
                    import os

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
            raise RuntimeError(
                f"Failed to create OfflineRecognizer: {last_err}"
            )

        self.metrics.provider_used = self.provider_used
        self.metrics.fell_back_to_cpu = self.fell_back_to_cpu

        emb_loaded = False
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

        polish_ready = False
        polish_stages = resolve_stages(
            self.config.polish_level, self.config.polish.stages
        )
        if polish_wants_worker(self.config.polish_level, self.config.polish):
            self.polish_worker = build_polish_worker(self.config.polish)
            polish_ready = self.polish_worker is not None
            if polish_ready:
                assert self.polish_worker is not None
                self.polish_worker.start()

        self._emit(
            {
                "type": "metrics",
                "text": "engine_ready",
                "provider_used": self.provider_used,
                "fell_back_to_cpu": self.fell_back_to_cpu,
                "diarization": self.diarizer is not None,
                "diarization_backend": dia_backend,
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

    def _decode(self, samples: list[float], t0: float, t1: float, is_final: bool) -> None:
        import numpy as np

        if not samples:
            return
        audio = np.asarray(samples, dtype=np.float32)
        stream = self._recognizer.create_stream()
        with WallTimer() as timer:
            stream.accept_waveform(self.config.sample_rate, audio)
            self._recognizer.decode_stream(stream)
        text = stream.result.text
        audio_sec = len(samples) / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec,
            wall_sec=timer.elapsed,
            text=text,
            is_final=is_final,
        )
        # Assign speaker before final emit so UI/bench see labels on
        # TranscriptSegment (Phase 7: avoid 「話者なし」 on finals).
        spk_id: Optional[str] = None
        if is_final and self.diarizer is not None:
            try:
                with WallTimer() as dia_timer:
                    spk_id = self.diarizer.assign(samples, t0, t1)
                self.metrics.add_diarization_wall(dia_timer.elapsed)
            except Exception as exc:  # noqa: BLE001 — fail-open like suite
                spk_id = None
                self._emit(
                    {
                        "type": "metrics",
                        "text": "diarization_failed",
                        "warning": str(exc),
                    }
                )

        final_ev: dict = {
            "type": "final" if is_final else "partial",
            "text": text,
            "t0": t0,
            "t1": t1,
            "rtf": sample.rtf,
            "audio_sec": audio_sec,
            "wall_sec": timer.elapsed,
            "provider_used": self.provider_used,
        }
        if is_final and self.diarizer is not None:
            final_ev["speaker"] = spk_id
            final_ev["spk_id"] = spk_id
        self._emit(final_ev)

        if is_final:
            if self.diarizer is not None:
                self._emit(
                    {
                        "type": "speaker",
                        "spk_id": spk_id,
                        "speaker": spk_id,
                        "text": text,
                        "t0": t0,
                        "t1": t1,
                        "speaker_count": self.diarizer.speaker_count,
                    }
                )
                seg = TranscriptSegment(
                    start=t0, end=t1, text=text, speaker=spk_id
                )
                for turn_ev in self.turn_merger.add(seg):
                    self._emit(turn_ev.to_dict())
            # LFM post-process is async; finals already emitted above.
            self._request_polish(text, t0, t1)
            self._emit(
                {
                    "type": "metrics",
                    "text": "rtf_warn"
                    if self.metrics.rtf > self.config.rtf_warn_threshold
                    else "rtf_ok",
                    **self.metrics.summary(),
                }
            )

    def _trim_ring(self) -> None:
        """Bound absolute PCM ring to max_speech + pads."""
        sr = float(self.config.sample_rate)
        max_sec = (
            float(self.config.max_speech_sec)
            + 2.0 * float(self.config.vad_speech_pad_sec)
            + 1.0
        )
        max_samples = int(max_sec * sr)
        if len(self._ring) > max_samples:
            drop = len(self._ring) - max_samples
            self._ring = self._ring[drop:]
            self._ring_start_sample += drop

    def _slice_ring(self, start_sample: int, end_sample: int) -> list[float]:
        """Slice absolute sample range from the PCM ring."""
        lo = max(start_sample, self._ring_start_sample)
        hi = min(end_sample, self._ring_start_sample + len(self._ring))
        if hi <= lo:
            return []
        a = lo - self._ring_start_sample
        b = hi - self._ring_start_sample
        return self._ring[a:b]

    def _padded_from_vad_seg(self, seg: object) -> tuple[list[float], float, float]:
        """Expand a Silero segment with speech_pad using the absolute ring."""
        sr = float(self.config.sample_rate)
        pad = int(float(self.config.vad_speech_pad_sec) * sr)
        raw = (
            seg.samples.tolist()
            if hasattr(seg.samples, "tolist")
            else list(seg.samples)
        )
        seg_start = int(getattr(seg, "start", 0))
        seg_end = seg_start + len(raw)
        start = max(0, seg_start - pad)
        end = seg_end + pad
        padded = self._slice_ring(start, end)
        if not padded:
            padded = raw
            start = seg_start
            end = seg_end
        return padded, start / sr, end / sr

    def push_pcm(self, samples) -> None:
        import numpy as np

        chunk = np.asarray(samples, dtype=np.float32).tolist()
        abs_t0 = self._samples_seen / float(self.config.sample_rate)
        self._ring.extend(chunk)
        self._samples_seen += len(chunk)
        self._trim_ring()
        self._buffer.extend(chunk)
        self._stream_time += len(chunk) / float(self.config.sample_rate)
        # Feed community-1 streaming diarizer with absolute-time PCM.
        if isinstance(self.diarizer, Community1OnlineLabeler):
            try:
                self.diarizer.accept_pcm(chunk, absolute_t0=abs_t0)
            except Exception:  # noqa: BLE001 — fail-open like assign()
                pass
        window = self.WINDOW

        while self._offset + window <= len(self._buffer):
            self._vad.accept_waveform(
                self._buffer[self._offset : self._offset + window]
            )
            if (not self._speech_started) and self._vad.is_speech_detected():
                self._speech_started = True
                self._partial_t0 = self._stream_time - (
                    len(self._buffer) - self._offset
                ) / float(self.config.sample_rate)
                self._last_partial = 0.0
            self._offset += window

        if not self._speech_started:
            # Keep enough pre-roll for onset; old 10*window (~0.2s) clipped JA.
            keep = max(
                10 * window,
                int(
                    (
                        float(self.config.vad_speech_pad_sec) + 0.5
                    )
                    * float(self.config.sample_rate)
                ),
            )
            if len(self._buffer) > keep:
                drop = len(self._buffer) - keep
                self._buffer = self._buffer[drop:]
                self._offset = max(0, self._offset - drop)
        elif self.config.emit_partials:
            # ~200 ms partial refresh using full buffer (simulate-streaming)
            import time

            now = time.perf_counter()
            last = getattr(self, "_last_partial_wall", 0.0)
            if now - last > 0.2:
                self._decode(
                    self._buffer, self._partial_t0, self._stream_time, False
                )
                self._last_partial_wall = now

        while not self._vad.empty():
            seg = self._vad.front
            samples_seg, t0, t1 = self._padded_from_vad_seg(seg)
            self._vad.pop()
            self._decode(samples_seg, t0, t1, True)
            self._buffer.clear()
            self._offset = 0
            self._speech_started = False

    def _request_polish(self, text: str, t0: float, t1: float) -> None:
        """Enqueue LFM stages without blocking realtime ASR emission."""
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
            self._request_summarize(t0=t0, t1=t1)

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
        if clear:
            self._polish_finals.clear()

    def flush(self) -> None:
        if self._speech_started and self._buffer:
            sr = float(self.config.sample_rate)
            pad = int(float(self.config.vad_speech_pad_sec) * sr)
            # Prefer absolute ring slice so onset before speech_started is kept.
            end_sample = self._samples_seen
            start_sample = max(0, end_sample - len(self._buffer) - pad)
            padded = self._slice_ring(start_sample, end_sample)
            if not padded:
                padded = self._buffer
                t0 = self._partial_t0
            else:
                t0 = start_sample / sr
            self._decode(padded, t0, self._stream_time, True)
        if self.diarizer is not None:
            if isinstance(self.diarizer, Community1OnlineLabeler):
                try:
                    self.diarizer.finalize()
                except Exception:  # noqa: BLE001 — fail-open
                    pass
            for turn_ev in self.turn_merger.close_open():
                self._emit(turn_ev.to_dict())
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
        self._buffer.clear()
        self._offset = 0
        self._speech_started = False
        self._ring.clear()
        self._ring_start_sample = 0
        self._samples_seen = 0
        self._stream_time = 0.0
        self._partial_t0 = 0.0
        if self._vad is not None:
            self._vad.reset()
        # Keep diarization prototypes across flush of one utterance buffer;
        # call reset_diarization() for a fresh speaker space.
        self.turn_merger = SpeakerTurnMerger(TurnOptions())

    def reset_diarization(self) -> None:
        """Clear online speaker prototypes (new meeting / session)."""
        if self.diarizer is not None:
            self.diarizer.reset()
        self.turn_merger = SpeakerTurnMerger(TurnOptions())

    def close(self) -> None:
        """Release polish worker / session resources (idempotent)."""
        if self.polish_worker is not None:
            self.polish_worker.close()
            self.polish_worker = None
