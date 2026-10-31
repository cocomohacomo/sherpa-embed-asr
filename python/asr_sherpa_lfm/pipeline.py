"""Silero VAD + JA Zipformer simulate-streaming (Python measurement path)."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import numpy as np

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


class PcmRing:
    """Bounded absolute-index float32 PCM ring (amortised O(1) append).

    Replaces the former ``list[float]`` ring whose ``ring[drop:]`` trim
    copied ~20 s of Python floats on every pushed chunk.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = max(1, int(capacity))
        self._buf = np.zeros(2 * self.capacity, dtype=np.float32)
        self._len = 0
        self.start = 0  # absolute sample index of _buf[0]

    @property
    def end(self) -> int:
        return self.start + self._len

    def __len__(self) -> int:
        return self._len

    def clear(self) -> None:
        self._len = 0
        self.start = 0

    def append(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32).reshape(-1)
        n = int(chunk.size)
        if n >= self.capacity:
            self.start += self._len + n - self.capacity
            self._buf[: self.capacity] = chunk[-self.capacity :]
            self._len = self.capacity
            return
        if self._len + n > self._buf.size:
            keep = self.capacity - n
            drop = self._len - keep
            self._buf[:keep] = self._buf[drop : self._len]
            self.start += drop
            self._len = keep
        self._buf[self._len : self._len + n] = chunk
        self._len += n

    def slice(self, abs_start: int, abs_end: int) -> np.ndarray:
        """Copy of an absolute range, clipped to what is still retained."""
        lo = max(int(abs_start), self.start) - self.start
        hi = min(int(abs_end), self.end) - self.start
        if hi <= lo:
            return np.zeros(0, dtype=np.float32)
        return self._buf[lo:hi].copy()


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
    # Phase 11: split VAD segments at speaker changes (embedding backend).
    diarization_change_detection: bool = True
    diarization_change_threshold: float = 0.30
    diarization_change_window_sec: float = 1.5
    diarization_change_hop_sec: float = 0.75
    diarization_min_piece_sec: float = 1.0
    # Phase 12: second simultaneous voice (overlap / overlapped aizuchi).
    diarization_overlap_detection: bool = True
    diarization_overlap_min_sim: float = 0.18
    diarization_overlap_margin: float = 0.30
    # Turn merging: keep the speaker's turn open across aizuchi.
    turn_absorb_backchannel: bool = True
    turn_backchannel_seconds: float = 1.0
    embedding_model: str = (
        "models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
    )
    # Phase 12: pyannote segmentation-3.0 (NumPy; MIT) → overlap + aizuchi.
    # Missing file → feature off (no crash, reported on engine_ready).
    segmentation_model: str = (
        "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx"
    )
    diarization_seg_overlap: bool = True
    diarization_seg_aizuchi: bool = True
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
            diarization_change_detection=bool(
                dia.get("change_detection", cls.diarization_change_detection)
            ),
            diarization_change_threshold=float(
                dia.get("change_threshold", cls.diarization_change_threshold)
            ),
            diarization_change_window_sec=float(
                dia.get(
                    "change_window_sec", cls.diarization_change_window_sec
                )
            ),
            diarization_change_hop_sec=float(
                dia.get("change_hop_sec", cls.diarization_change_hop_sec)
            ),
            diarization_min_piece_sec=float(
                dia.get("min_piece_sec", cls.diarization_min_piece_sec)
            ),
            diarization_overlap_detection=bool(
                dia.get(
                    "overlap_detection", cls.diarization_overlap_detection
                )
            ),
            diarization_overlap_min_sim=float(
                dia.get("overlap_min_sim", cls.diarization_overlap_min_sim)
            ),
            diarization_overlap_margin=float(
                dia.get("overlap_margin", cls.diarization_overlap_margin)
            ),
            turn_absorb_backchannel=bool(
                data.get("turns", {}).get(
                    "absorb_backchannel", cls.turn_absorb_backchannel
                )
            ),
            turn_backchannel_seconds=float(
                data.get("turns", {}).get(
                    "backchannel_seconds", cls.turn_backchannel_seconds
                )
            ),
            embedding_model=str(
                dia.get("embedding_model", cls.embedding_model)
            ),
            segmentation_model=str(
                dia.get("segmentation_model", cls.segmentation_model)
            ),
            diarization_seg_overlap=bool(
                dia.get("seg_overlap", cls.diarization_seg_overlap)
            ),
            diarization_seg_aizuchi=bool(
                dia.get("seg_aizuchi", cls.diarization_seg_aizuchi)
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
        """Absolute paths + env opt-ins; every other field is copied."""
        root = root or Path.cwd()

        def _p(p: str) -> str:
            if not p:
                return ""
            path = Path(p)
            if path.is_absolute():
                return str(path)
            return str((root / path).resolve())

        model_dir = _p(self.model_dir)

        def _model_file(name: str) -> str:
            # Bare file names live in model_dir; paths are root-relative.
            bare = not Path(name).is_absolute() and "/" not in name.replace(
                "\\", "/"
            )
            return str(Path(model_dir) / name) if bare else _p(name)

        # Opt-in override (product default remains embedding).
        env_backend = os.environ.get(
            "ASR_DIARIZATION_BACKEND", ""
        ).strip().lower()
        return replace(
            self,
            model_dir=model_dir,
            vad_model_path=_p(self.vad_model_path),
            encoder=_model_file(self.encoder),
            decoder=_model_file(self.decoder),
            joiner=_model_file(self.joiner),
            tokens=_model_file(self.tokens),
            provider=resolve_provider_string(self.provider, root),
            diarization_backend=env_backend or self.diarization_backend,
            community1_model_dir=_p(self.community1_model_dir),
            embedding_model=_p(self.embedding_model),
            segmentation_model=_p(self.segmentation_model),
            polish=self.polish.resolve(root),
        )

    def diarization_config(self) -> DiarizationConfig:
        """Clusterer knobs derived from this harness config."""
        return DiarizationConfig(
            enabled=True,
            max_speakers=self.max_speakers,
            soft_cap=self.diarization_soft_cap,
            similarity_threshold=self.diarization_similarity,
            sticky_similarity=self.diarization_sticky_similarity,
            speaker_memory=self.diarization_speaker_memory,
            speaker_gap_seconds=self.diarization_gap_seconds,
            embedding_model=self.embedding_model,
            sample_rate=self.sample_rate,
            change_detection=self.diarization_change_detection,
            change_threshold=self.diarization_change_threshold,
            change_window_sec=self.diarization_change_window_sec,
            change_hop_sec=self.diarization_change_hop_sec,
            min_piece_sec=self.diarization_min_piece_sec,
            overlap_detection=self.diarization_overlap_detection,
            overlap_min_sim=self.diarization_overlap_min_sim,
            overlap_margin=self.diarization_overlap_margin,
            backchannel_seconds=self.turn_backchannel_seconds,
            segmentation_model=self.segmentation_model,
            seg_overlap=self.diarization_seg_overlap,
            seg_aizuchi=self.diarization_seg_aizuchi,
        )

    def turn_options(self) -> TurnOptions:
        return TurnOptions(
            absorb_backchannel=self.turn_absorb_backchannel,
            backchannel_seconds=self.turn_backchannel_seconds,
        )


def build_diarizer(
    config: AsrHarnessConfig,
    warnings: Optional[list[str]] = None,
) -> Optional[OnlineSpeakerClusterer | Community1OnlineLabeler]:
    """Select the diarization backend for ``config`` (None when off).

    ``embedding`` (default) → :class:`OnlineSpeakerClusterer` — sherpa-onnx
    only, no second native runtime. ``community1`` (opt-in) →
    :class:`Community1OnlineLabeler` when its ONNX files exist **and** pip
    ``onnxruntime`` can coexist with sherpa's bundled ORT; otherwise the
    embedding backend with a warning (never a DLL crash).
    """
    if not config.enable_diarization:
        return None
    emb_cfg = config.diarization_config()
    backend = (config.diarization_backend or "embedding").lower()
    use_c1 = backend in ("community1", "suite_port", "pyannote")
    c1_dir = config.community1_model_dir
    need_proj = config.community1_speaker_embedding == "community1"
    if use_c1:
        from .native_runtime import ort_coexistence

        compat = ort_coexistence()
        if not compat["ok"]:
            if warnings is not None:
                warnings.append(f"community1_disabled: {compat['reason']}")
            use_c1 = False
            emb_cfg.similarity_threshold = max(
                emb_cfg.similarity_threshold, 0.35
            )
    if use_c1 and models_ready(c1_dir, need_projection=need_proj):
        # Opt-in only: ASR-segment E2E DER not better than embedding.
        c1_sim = config.diarization_similarity
        if c1_sim >= 0.3:
            c1_sim = 0.2  # suite community-1 default
        return Community1OnlineLabeler(
            model_dir=c1_dir,
            similarity_threshold=c1_sim,
            max_speakers=config.max_speakers or 3,
            speaker_memory=config.diarization_speaker_memory,
            speaker_embedding=config.community1_speaker_embedding,
            num_threads=config.num_threads_asr,
            sample_rate=config.sample_rate,
            fallback_cfg=emb_cfg,
        )
    if use_c1:
        # Requested community1 but models missing → embedding.
        if warnings is not None:
            warnings.append(f"community1_models_missing: {c1_dir}")
        emb_cfg.similarity_threshold = max(emb_cfg.similarity_threshold, 0.35)
    return OnlineSpeakerClusterer(emb_cfg)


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
    # Set by StreamingSession under backlog: 1 = no segmentation pass,
    # 2 = no speaker assignment (suite load-shedding semantics).
    shedding_level: int = field(default=0, init=False)
    # Backend fallbacks decided at construction (reported on engine_ready).
    diarization_warnings: list[str] = field(
        default_factory=list, init=False, repr=False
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
    # Absolute-time PCM ring (numpy; survives VAD segment pops). The
    # utterance buffer is the ring range [_buffer_start, ring.end).
    _ring: "PcmRing" = field(init=False, repr=False)
    _buffer_start: int = field(default=0, init=False)
    _vad_fed: int = field(default=0, init=False)
    _speech_started: bool = field(default=False, init=False)
    _partial_t0: float = field(default=0.0, init=False)
    _last_partial_wall: float = field(default=0.0, init=False, repr=False)

    WINDOW = 512

    def __post_init__(self) -> None:
        self._ring = PcmRing(self._ring_capacity())
        self.metrics = RtfAccumulator(
            warn_threshold=self.config.rtf_warn_threshold
        )
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())
        self.diarizer = build_diarizer(self.config, self.diarization_warnings)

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
                        self.diarization_warnings.append(
                            "segmentation_missing: overlap/aizuchi off "
                            f"({self.config.segmentation_model})"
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

    @property
    def _stream_time(self) -> float:
        return self._ring.end / float(self.config.sample_rate)

    @property
    def _samples_seen(self) -> int:
        return self._ring.end

    def _ring_capacity(self) -> int:
        """Max utterance + both pads + pre-roll (bounded RSS)."""
        pad = float(self.config.vad_speech_pad_sec)
        sec = float(self.config.max_speech_sec) + 2.0 * pad + 2.0
        return int(sec * float(self.config.sample_rate))

    # Zipformer's conv front-end rejects < ~7 fbank frames
    # ("Invalid input shape {1,80}"); pad tiny pieces with silence.
    MIN_ASR_SEC = 0.3

    def _run_asr(self, audio: np.ndarray) -> tuple[str, float]:
        min_len = int(self.MIN_ASR_SEC * self.config.sample_rate)
        if audio.size < min_len:
            audio = np.pad(audio, (0, min_len - audio.size))
        with WallTimer() as timer:
            try:
                stream = self._recognizer.create_stream()
                stream.accept_waveform(self.config.sample_rate, audio)
                self._recognizer.decode_stream(stream)
                text = stream.result.text
            except Exception as exc:  # noqa: BLE001 — never kill streaming
                text = ""
                self._emit(
                    {
                        "type": "metrics",
                        "text": "asr_decode_failed",
                        "warning": f"{type(exc).__name__}: {exc}",
                    }
                )
        return text, timer.elapsed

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
        text, wall = self._run_asr(audio)
        audio_sec = audio.size / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=False
        )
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
        )

    def _finalize_audio(
        self,
        audio: np.ndarray,
        audio_t0: float,
        speech_t0: float,
        speech_t1: float,
    ) -> None:
        """Diarize (split at speaker changes when supported), then ASR."""
        if audio.size == 0:
            return
        sr = float(self.config.sample_rate)
        c0 = min(audio.size, max(0, int(round((speech_t0 - audio_t0) * sr))))
        c1 = min(audio.size, max(c0, int(round((speech_t1 - audio_t0) * sr))))
        if c1 <= c0:
            c0, c1 = 0, audio.size
        # (asr_lo, asr_hi, speech_lo, speech_hi, speaker, overlaps) in
        # audio samples; overlaps = ((lo, hi, partner_speaker), ...).
        pieces: list[tuple] = []
        dia = self.diarizer if self.shedding_level < 2 else None
        if dia is not None:
            core = audio[c0:c1]
            t_core = audio_t0 + c0 / sr
            saved_seg = getattr(dia, "_segmenter", None)
            if self.shedding_level >= 1 and saved_seg is not None:
                dia._segmenter = None  # shed overlap/aizuchi pass
            try:
                with WallTimer() as dia_timer:
                    if hasattr(dia, "label_segment"):
                        labeled = dia.label_segment(core, t_core, int(sr))
                    else:
                        spk = dia.assign(core, t_core, t_core + core.size / sr)
                        labeled = [(0, core.size, spk)]
                self.metrics.add_diarization_wall(dia_timer.elapsed)
                last = len(labeled) - 1
                for k, piece in enumerate(labeled):
                    a, b, spk = piece[0], piece[1], piece[2]
                    sa = getattr(piece, "speech_start", -1)
                    sb = getattr(piece, "speech_end", -1)
                    if sa < 0 or sb <= sa:
                        sa, sb = a, b
                    # Outer pieces keep the ASR pad; inner cuts are exact.
                    lo = 0 if k == 0 else c0 + a
                    hi = audio.size if k == last else c0 + b
                    ovs = tuple(
                        (c0 + o0, c0 + o1, o_spk)
                        for o0, o1, o_spk in getattr(piece, "overlaps", ())
                    )
                    pieces.append((lo, hi, c0 + sa, c0 + sb, spk, ovs))
            except Exception as exc:  # noqa: BLE001 — fail-open like suite
                pieces = []
                self._emit(
                    {
                        "type": "metrics",
                        "text": "diarization_failed",
                        "warning": str(exc),
                    }
                )
            finally:
                if saved_seg is not None:
                    dia._segmenter = saved_seg
        if not pieces:
            pieces = [(0, audio.size, c0, c1, None, ())]

        for lo, hi, s_lo, s_hi, spk, ovs in pieces:
            self._emit_final(
                audio[lo:hi],
                audio_t0 + lo / sr,
                audio_t0 + hi / sr,
                audio_t0 + s_lo / sr,
                audio_t0 + s_hi / sr,
                spk,
                overlaps=[
                    (
                        max(audio_t0 + o0 / sr, audio_t0 + s_lo / sr),
                        min(audio_t0 + o1 / sr, audio_t0 + s_hi / sr),
                        o_spk,
                    )
                    for o0, o1, o_spk in ovs
                ],
            )

    def _emit_final(
        self,
        audio: np.ndarray,
        t0: float,
        t1: float,
        speech_t0: float,
        speech_t1: float,
        spk_id: Optional[str],
        overlaps: Optional[list[tuple[float, float, Optional[str]]]] = None,
    ) -> None:
        overlaps = [o for o in (overlaps or []) if o[1] > o[0]]
        text, wall = self._run_asr(audio)
        audio_sec = audio.size / float(self.config.sample_rate)
        sample = self.metrics.add(
            audio_sec=audio_sec, wall_sec=wall, text=text, is_final=True
        )
        final_ev: dict = {
            "type": "final",
            "text": text,
            "t0": t0,
            "t1": t1,
            # Unpadded VAD speech span (speaker-turn timing).
            "speech_t0": speech_t0,
            "speech_t1": speech_t1,
            "rtf": sample.rtf,
            "audio_sec": audio_sec,
            "wall_sec": wall,
            "provider_used": self.provider_used,
        }
        if self.diarizer is not None:
            final_ev["speaker"] = spk_id
            final_ev["spk_id"] = spk_id
            # Suite-compatible overlap fields + the partner voice (Suite
            # only had times; one speaker per ASR segment).
            final_ev["overlapped"] = bool(overlaps)
            final_ev["overlap_ranges"] = [[a, b] for a, b, _ in overlaps]
            final_ev["overlap_speakers"] = [o for _, _, o in overlaps]
            final_ev["backchannel"] = self._is_backchannel(
                text, speech_t1 - speech_t0
            )
        self._emit(final_ev)

        if self.diarizer is not None:
            self._emit(
                {
                    "type": "speaker",
                    "spk_id": spk_id,
                    "speaker": spk_id,
                    "text": text,
                    "t0": speech_t0,
                    "t1": speech_t1,
                    "speaker_count": self.diarizer.speaker_count,
                    "overlapped": bool(overlaps),
                    "backchannel": final_ev["backchannel"],
                }
            )
            for o_t0, o_t1, o_spk in overlaps:
                # Second simultaneous voice (overlapped aizuchi / cross-talk).
                self._emit(
                    {
                        "type": "overlap",
                        "spk_id": o_spk,
                        "speaker": o_spk,
                        "primary": spk_id,
                        "t0": o_t0,
                        "t1": o_t1,
                        "backchannel": (o_t1 - o_t0)
                        <= self._backchannel_seconds(),
                    }
                )
            seg = TranscriptSegment(
                start=speech_t0,
                end=speech_t1,
                text=text,
                speaker=spk_id,
                overlapped=bool(overlaps),
                backchannel=final_ev["backchannel"],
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

    def _backchannel_seconds(self) -> float:
        return float(self.turn_merger.options.backchannel_seconds)

    def _is_backchannel(self, text: str, speech_sec: float) -> bool:
        """Short aizuchi: pure backchannel text, or very short speech."""
        from .cer import is_pure_backchannel_text

        if speech_sec > 2.0 * self._backchannel_seconds():
            return False
        stripped = (text or "").strip()
        if stripped and is_pure_backchannel_text(stripped):
            return True
        return speech_sec <= self._backchannel_seconds() and len(stripped) <= 4

    def push_pcm(self, samples) -> None:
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
            if (not self._speech_started) and self._vad.is_speech_detected():
                self._speech_started = True
                self._partial_t0 = self._vad_fed / sr
                self._last_partial_wall = 0.0
            self._vad_fed += window

        if not self._speech_started:
            # Keep enough pre-roll for onset; old 10*window (~0.2s) clipped JA.
            keep = max(
                10 * window,
                int((float(self.config.vad_speech_pad_sec) + 0.5) * sr),
            )
            self._buffer_start = max(self._buffer_start, end - keep)
        elif self.config.emit_partials:
            # ~200 ms partial refresh using full buffer (simulate-streaming)
            now = time.perf_counter()
            if now - self._last_partial_wall > 0.2:
                self._decode(
                    self._ring.slice(self._buffer_start, end),
                    self._partial_t0,
                    end / sr,
                    False,
                )
                self._last_partial_wall = now

        pad = int(float(self.config.vad_speech_pad_sec) * sr)
        while not self._vad.empty():
            seg = self._vad.front
            raw = np.asarray(seg.samples, dtype=np.float32).reshape(-1)
            core_start = int(getattr(seg, "start", 0))
            core_end = core_start + raw.size
            self._vad.pop()
            self._finalize_span(
                core_start,
                core_end,
                max(0, core_start - pad),
                core_end + pad,
                fallback=raw,
            )
            self._buffer_start = self._ring.end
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
        end = self._ring.end
        if self._speech_started and end > self._buffer_start:
            sr = float(self.config.sample_rate)
            pad = int(float(self.config.vad_speech_pad_sec) * sr)
            # Absolute ring slice so onset before speech_started is kept.
            self._finalize_span(
                self._buffer_start,
                end,
                max(0, self._buffer_start - pad),
                end,
            )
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
        self._ring.clear()
        self._buffer_start = 0
        self._vad_fed = 0
        self._speech_started = False
        self._partial_t0 = 0.0
        self._last_partial_wall = 0.0
        if self._vad is not None:
            self._vad.reset()
        # Keep diarization prototypes across flush of one utterance buffer;
        # call reset_diarization() for a fresh speaker space.
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def reset_diarization(self) -> None:
        """Clear online speaker prototypes (new meeting / session)."""
        if self.diarizer is not None:
            self.diarizer.reset()
        self.turn_merger = SpeakerTurnMerger(self.config.turn_options())

    def close(self) -> None:
        """Release polish worker / session resources (idempotent)."""
        if self.polish_worker is not None:
            self.polish_worker.close()
            self.polish_worker = None
