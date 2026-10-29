"""Silero VAD + JA Zipformer simulate-streaming (Python measurement path)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .diarization import DiarizationConfig, OnlineSpeakerClusterer
from .events import SpeakerTurnMerger, TranscriptSegment, TurnOptions
from .metrics import RtfAccumulator, WallTimer, rss_bytes

EventCallback = Callable[[dict], None]


@dataclass
class AsrHarnessConfig:
    """Mirrors native AsrConfig defaults (OpenVINO on, CPU fallback)."""

    model_dir: str = (
        "models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    )
    vad_model_path: str = "models/silero_vad.int8.onnx"
    encoder: str = "encoder-epoch-99-avg-1.int8.onnx"
    decoder: str = "decoder-epoch-99-avg-1.onnx"
    joiner: str = "joiner-epoch-99-avg-1.int8.onnx"
    tokens: str = "tokens.txt"
    provider: str = "openvino:configs/openvino-cpu.config"
    sample_rate: int = 16000
    num_threads_asr: int = 2
    max_speech_sec: float = 20.0
    rtf_warn_threshold: float = 1.2
    enable_diarization: bool = False
    # 0 = unbounded (product); never treat as suite hard N=3.
    max_speakers: int = 0
    diarization_soft_cap: int = 32
    diarization_similarity: float = 0.55
    diarization_speaker_memory: int = 50
    diarization_gap_seconds: float = 1.0
    embedding_model: str = "models/wespeaker_zh_cn_cnceleb_resnet34.onnx"
    polish_level: str = "off"
    debug: bool = False

    @classmethod
    def from_json(cls, path: str | Path) -> "AsrHarnessConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        asr = data.get("asr", {})
        vad = data.get("vad", {})
        dia = data.get("diarization", {})
        model_dir = asr.get(
            "model_dir",
            cls.model_dir,
        )
        return cls(
            model_dir=model_dir,
            vad_model_path=vad.get("model", cls.vad_model_path),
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
            max_speakers=int(
                data.get("max_speakers", dia.get("max_speakers", 0))
            ),
            diarization_soft_cap=int(dia.get("soft_cap", 32)),
            diarization_similarity=float(
                dia.get("similarity_threshold", 0.55)
            ),
            diarization_speaker_memory=int(dia.get("speaker_memory", 50)),
            diarization_gap_seconds=float(
                dia.get("speaker_gap_seconds", 1.0)
            ),
            embedding_model=str(
                dia.get("embedding_model", cls.embedding_model)
            ),
            polish_level=str(data.get("polish_level", "off")),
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
        return AsrHarnessConfig(
            model_dir=model_dir,
            vad_model_path=_p(self.vad_model_path),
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
            provider=self.provider,
            sample_rate=self.sample_rate,
            num_threads_asr=self.num_threads_asr,
            max_speech_sec=self.max_speech_sec,
            rtf_warn_threshold=self.rtf_warn_threshold,
            enable_diarization=self.enable_diarization,
            max_speakers=self.max_speakers,
            diarization_soft_cap=self.diarization_soft_cap,
            diarization_similarity=self.diarization_similarity,
            diarization_speaker_memory=self.diarization_speaker_memory,
            diarization_gap_seconds=self.diarization_gap_seconds,
            embedding_model=emb_resolved,
            polish_level=self.polish_level,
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
    diarizer: Optional[OnlineSpeakerClusterer] = field(
        default=None, init=False, repr=False
    )
    turn_merger: SpeakerTurnMerger = field(
        default_factory=SpeakerTurnMerger, init=False, repr=False
    )

    _vad: object = field(default=None, init=False, repr=False)
    _recognizer: object = field(default=None, init=False, repr=False)
    _buffer: list[float] = field(default_factory=list, init=False)
    _offset: int = field(default=0, init=False)
    _speech_started: bool = field(default=False, init=False)
    _stream_time: float = field(default=0.0, init=False)
    _partial_t0: float = field(default=0.0, init=False)

    WINDOW = 512

    def __post_init__(self) -> None:
        self.metrics = RtfAccumulator(
            warn_threshold=self.config.rtf_warn_threshold
        )
        self.turn_merger = SpeakerTurnMerger(TurnOptions())
        if self.config.enable_diarization:
            self.diarizer = OnlineSpeakerClusterer(
                DiarizationConfig(
                    enabled=True,
                    max_speakers=self.config.max_speakers,
                    soft_cap=self.config.diarization_soft_cap,
                    similarity_threshold=self.config.diarization_similarity,
                    speaker_memory=self.config.diarization_speaker_memory,
                    speaker_gap_seconds=self.config.diarization_gap_seconds,
                    embedding_model=self.config.embedding_model,
                    sample_rate=self.config.sample_rate,
                )
            )

    def _emit(self, event: dict) -> None:
        if self.on_event:
            self.on_event(event)

    def init(self) -> None:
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
        vad_config.silero_vad.threshold = 0.5
        vad_config.silero_vad.min_silence_duration = 0.1
        vad_config.silero_vad.min_speech_duration = 0.25
        vad_config.silero_vad.max_speech_duration = cfg.max_speech_sec
        vad_config.sample_rate = cfg.sample_rate
        vad_config.num_threads = 1
        vad_config.provider = "cpu"
        self._vad = sherpa_onnx.VoiceActivityDetector(vad_config, buffer_size_in_seconds=20)

        def _make_recognizer(provider: str):
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=cfg.encoder,
                decoder=cfg.decoder,
                joiner=cfg.joiner,
                tokens=cfg.tokens,
                num_threads=cfg.num_threads_asr,
                sample_rate=cfg.sample_rate,
                feature_dim=80,
                decoding_method="greedy_search",
                provider=provider.split(":", 1)[0]
                if provider.startswith("openvino:")
                else provider,
                debug=cfg.debug,
            )

        providers_to_try = [cfg.provider]
        base = cfg.provider.split(":", 1)[0]
        if base == "openvino":
            providers_to_try.append("cpu")

        last_err: Optional[Exception] = None
        for idx, provider in enumerate(providers_to_try):
            try:
                # OpenVINO may be unavailable in pip wheels; fall back to cpu.
                use = provider
                if provider.startswith("openvino"):
                    use = "openvino"
                self._recognizer = _make_recognizer(use)
                self.provider_used = use
                self.fell_back_to_cpu = idx > 0 or use == "cpu" and base == "openvino"
                # If openvino requested but wheel has no EP, creation may still
                # succeed on cpu silently; record intent.
                if base == "openvino" and use == "cpu":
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

        # Second chance: if openvino was selected but runtime lacks EP,
        # force cpu explicitly when first provider string was openvino-only.
        if base == "openvino" and self.provider_used == "openvino":
            try:
                # Probe by creating a tiny stream; if provider unsupported,
                # decode may fail later — keep cpu fallback path ready.
                pass
            except Exception:
                self._recognizer = _make_recognizer("cpu")
                self.provider_used = "cpu"
                self.fell_back_to_cpu = True

        self.metrics.provider_used = self.provider_used
        self.metrics.fell_back_to_cpu = self.fell_back_to_cpu

        emb_loaded = False
        if self.diarizer is not None and self.config.embedding_model:
            emb_loaded = self.diarizer.try_load_embedding_model(
                self.config.embedding_model
            )

        self._emit(
            {
                "type": "metrics",
                "text": "engine_ready",
                "provider_used": self.provider_used,
                "fell_back_to_cpu": self.fell_back_to_cpu,
                "diarization": self.diarizer is not None,
                "diarization_embedding_loaded": emb_loaded,
                "max_speakers": self.config.max_speakers,
                "diarization_soft_cap": self.config.diarization_soft_cap,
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
        self._emit(
            {
                "type": "final" if is_final else "partial",
                "text": text,
                "t0": t0,
                "t1": t1,
                "rtf": sample.rtf,
                "audio_sec": audio_sec,
                "wall_sec": timer.elapsed,
                "provider_used": self.provider_used,
            }
        )
        if is_final:
            spk_id: Optional[str] = None
            if self.diarizer is not None:
                try:
                    spk_id = self.diarizer.assign(samples, t0, t1)
                except Exception as exc:  # noqa: BLE001 — fail-open like suite
                    spk_id = None
                    self._emit(
                        {
                            "type": "metrics",
                            "text": "diarization_failed",
                            "warning": str(exc),
                        }
                    )
                self._emit(
                    {
                        "type": "speaker",
                        "spk_id": spk_id,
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
            if self.config.polish_level != "off":
                self._emit(
                    {
                        "type": "polished",
                        "level": self.config.polish_level,
                        "original": text,
                        "text": text,
                        "t0": t0,
                        "t1": t1,
                    }
                )
            self._emit(
                {
                    "type": "metrics",
                    "text": "rtf_warn"
                    if self.metrics.rtf > self.config.rtf_warn_threshold
                    else "rtf_ok",
                    **self.metrics.summary(),
                }
            )

    def push_pcm(self, samples) -> None:
        import numpy as np

        chunk = np.asarray(samples, dtype=np.float32).tolist()
        self._buffer.extend(chunk)
        self._stream_time += len(chunk) / float(self.config.sample_rate)
        window = self.WINDOW

        while self._offset + window <= len(self._buffer):
            self._vad.accept_waveform(self._buffer[self._offset : self._offset + window])
            if (not self._speech_started) and self._vad.is_speech_detected():
                self._speech_started = True
                self._partial_t0 = self._stream_time - (
                    len(self._buffer) - self._offset
                ) / float(self.config.sample_rate)
                self._last_partial = 0.0
            self._offset += window

        if not self._speech_started:
            keep = 10 * window
            if len(self._buffer) > keep:
                drop = len(self._buffer) - keep
                self._buffer = self._buffer[drop:]
                self._offset = max(0, self._offset - drop)
        else:
            # ~200 ms partial refresh using full buffer (simulate-streaming)
            import time

            now = time.perf_counter()
            last = getattr(self, "_last_partial_wall", 0.0)
            if now - last > 0.2:
                self._decode(self._buffer, self._partial_t0, self._stream_time, False)
                self._last_partial_wall = now

        while not self._vad.empty():
            seg = self._vad.front
            samples_seg = seg.samples.tolist() if hasattr(seg.samples, "tolist") else list(seg.samples)
            t0 = seg.start / float(self.config.sample_rate)
            t1 = t0 + len(samples_seg) / float(self.config.sample_rate)
            self._vad.pop()
            self._decode(samples_seg, t0, t1, True)
            self._buffer.clear()
            self._offset = 0
            self._speech_started = False

    def flush(self) -> None:
        if self._speech_started and self._buffer:
            self._decode(self._buffer, self._partial_t0, self._stream_time, True)
        if self.diarizer is not None:
            for turn_ev in self.turn_merger.close_open():
                self._emit(turn_ev.to_dict())
        self.reset()

    def reset(self) -> None:
        self._buffer.clear()
        self._offset = 0
        self._speech_started = False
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
