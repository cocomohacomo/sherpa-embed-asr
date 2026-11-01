"""Zipformer RealtimePipeline for suite EngineHost (file + live)."""

from __future__ import annotations

import os
import sys
import threading
import time
import wave
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np

# Repo / distro roots on sys.path
_ROOT = Path(__file__).resolve().parents[1]
_BENCH = Path(__file__).resolve().parent
_PY = _ROOT / "python"
for _p in (_ROOT, _BENCH, _PY):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from whisper_diarization_suite.diagnostics import Diagnostic
from whisper_diarization_suite.errors import ModelNotReadyError
from whisper_diarization_suite.paths import install_root
from whisper_diarization_suite.timing import StageTimes
from whisper_diarization_suite.types import TranscriptResult, TranscriptSegment


def _map_device(device: str) -> str:
    d = (device or "AUTO").upper()
    if d == "CPU":
        return "cpu"
    # Zipformer OV EP needs SHERPA_ONNX_OPENVINO=1 + matching NuGet runtime.
    # Default bench path is CPU (pip ORT) to avoid OV ABI entry-point dialogs.
    if os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1":
        if d == "GPU":
            return "openvino:configs/openvino-gpu.config"
        return "openvino:configs/openvino-cpu.config"
    return "cpu"


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def resolve_harness_config_path(
    root: Path,
    *,
    enable_diarization: bool | None = None,
) -> Path:
    """Pick ASR JSON: ``ASR_CONFIG`` → diarization profile → default.

    Product default remains ``asr_default.json`` (diarization OFF).
    """
    env_cfg = os.environ.get("ASR_CONFIG", "").strip()
    if env_cfg:
        path = Path(env_cfg)
        return path if path.is_absolute() else (root / path)

    want_dia = (
        enable_diarization
        if enable_diarization is not None
        else _env_truthy("ASR_ENABLE_DIARIZATION")
    )
    if want_dia:
        dia = root / "configs" / "asr_diarization.json"
        if dia.is_file():
            return dia
    default = root / "configs" / "asr_default.json"
    return default


def _speaker_from_event(ev: dict) -> str | None:
    raw = ev.get("speaker")
    if raw is None:
        raw = ev.get("spk_id")
    if raw is None or raw == "":
        return None
    return str(raw)


def _stage_sec(seconds: float) -> float:
    """Suite UI rounds stage seconds to 3 decimals; keep a visible floor."""
    value = float(seconds or 0.0)
    if value <= 0.0:
        return 0.0
    return max(value, 0.001)


def segment_from_final_event(ev: dict) -> TranscriptSegment:
    """Map SimulateStreamingAsr ``final`` dict → suite TranscriptSegment."""
    return TranscriptSegment(
        start=float(ev.get("t0", 0)),
        end=float(ev.get("t1", 0)),
        text=str(ev.get("text") or ""),
        speaker=_speaker_from_event(ev),
    )


class ZipformerRealtimePipeline:
    """EngineHost-compatible pipeline backed by SimulateStreamingAsr."""

    def __init__(
        self,
        device: str = "AUTO",
        *,
        root: Path | None = None,
        enable_diarization: bool | None = None,
    ) -> None:
        self._requested = (device or "AUTO").upper()
        self.asr_device = self._requested
        self.ready = False
        self.loading = False
        self.on_diagnostic: Any = None
        self.warmup_breakdown: dict[str, float] = {}
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        self.stats = StageTimes()
        self._root = root or install_root()
        # None = follow ASR_CONFIG / ASR_ENABLE_DIARIZATION / asr_default.
        self.enable_diarization = enable_diarization
        self.config_path: Path | None = None
        self.streaming_engine = None
        self._live_finals: list[TranscriptSegment] = []
        self._live_lock = threading.Lock()
        self._closed = False
        self._live_t0: float | None = None
        self._live_samples = 0
        self._live_asr_wall = 0.0

    def start_warmup(self) -> Future[float]:
        future: Future[float] = Future()

        def work() -> None:
            self.loading = True
            t0 = time.monotonic()
            try:
                from asr_sherpa_lfm.pipeline import AsrHarnessConfig, SimulateStreamingAsr

                cfg_path = resolve_harness_config_path(
                    self._root,
                    enable_diarization=self.enable_diarization,
                )
                self.config_path = cfg_path
                if cfg_path.is_file():
                    cfg = AsrHarnessConfig.from_json(cfg_path)
                else:
                    cfg = AsrHarnessConfig()
                if self.enable_diarization is True:
                    cfg.enable_diarization = True
                elif self.enable_diarization is False:
                    cfg.enable_diarization = False
                cfg.provider = _map_device(self._requested)
                # Prefer env model dirs when pack sets them.
                model_env = os.environ.get("ASR_ZIPFORMER_MODEL_DIR") or os.environ.get(
                    "WDS_OPENVINO_MODEL_DIR"
                )
                if model_env:
                    cfg.model_dir = model_env
                vad_env = os.environ.get("ASR_VAD_MODEL")
                if vad_env:
                    cfg.vad_model_path = vad_env
                cfg = cfg.resolve(self._root)
                for path in (
                    cfg.vad_model_path,
                    cfg.encoder,
                    cfg.decoder,
                    cfg.joiner,
                    cfg.tokens,
                ):
                    if not Path(path).is_file():
                        raise ModelNotReadyError(
                            f"モデルがありません: {path}。"
                            "scripts/windows/fetch_models.ps1 を実行してください。"
                        )

                engine = SimulateStreamingAsr(
                    config=cfg, on_event=self._on_live_event
                )
                engine.init()
                self.streaming_engine = engine
                self.asr_device = engine.provider_used or self._requested
                self.warmup_breakdown = {
                    "load": time.monotonic() - t0,
                    "provider": 0.0,
                    "diarization": 1.0 if engine.diarizer is not None else 0.0,
                }
                if cfg.enable_diarization:
                    emb_ok = bool(
                        getattr(engine, "diarizer", None) is not None
                    )
                    self._emit(
                        "diarization",
                        "話者ラベル ON"
                        f"（config={cfg_path.name}）",
                    )
                    if not emb_ok:
                        self._emit(
                            "diarization",
                            "話者分離を有効化できませんでした（config を確認してください）。",
                        )
                else:
                    self._emit(
                        "diarization",
                        "話者ラベル OFF（--diarization または "
                        "ASR_ENABLE_DIARIZATION=1 で有効）",
                    )
                punct_mode = (cfg.punctuation or "off").lower()
                if punct_mode != "off":
                    loaded = getattr(engine, "_punct_model", None) is not None
                    if punct_mode == "model" and loaded:
                        self._emit(
                            "punctuation",
                            f"句読点モデル ON（{Path(cfg.punct_model_path).name}）",
                        )
                    elif punct_mode == "model":
                        self._emit(
                            "punctuation",
                            "句読点モデル未読込 → ルール句読点にフォールバック",
                        )
                    else:
                        self._emit("punctuation", f"句読点モード={punct_mode}")
                else:
                    self._emit("punctuation", "句読点 OFF")
                if engine.fell_back_to_cpu and self._requested in ("GPU", "AUTO"):
                    self._emit(
                        "ov_fallback",
                        "OpenVINO 初期化に失敗したため CPU ONNX にフォールバックしました。",
                    )
                self.ready = True
                future.set_result(time.monotonic() - t0)
            except Exception as exc:  # noqa: BLE001
                future.set_exception(exc)
            finally:
                self.loading = False

        threading.Thread(target=work, name="zipformer-warmup", daemon=True).start()
        return future

    def _emit(self, code: str, message: str) -> None:
        cb = self.on_diagnostic
        if cb:
            cb(Diagnostic(code=code, message=message, source="zipformer"))

    def _on_live_event(self, ev: dict) -> None:
        """Stable callback: live path drains via ``drain_live_finals``."""
        if ev.get("type") != "final":
            return
        seg = segment_from_final_event(ev)
        with self._live_lock:
            self._live_finals.append(seg)

    def drain_live_finals(self) -> list[TranscriptSegment]:
        with self._live_lock:
            out = list(self._live_finals)
            self._live_finals.clear()
            return out

    def prepare_live(self) -> None:
        """Reset engine and rebind live ``on_event`` before mic capture.

        ``transcribe_file`` temporarily swaps ``on_event``; without rebind,
        realtime UI would get no segments after any file run.

        Also clears ``stats`` / decode metrics so live RTF is not the
        leftover file-job RTF (which falsely trips RTF>1 verdicts).
        """
        if not self.ready or self.streaming_engine is None:
            raise RuntimeError("エンジンが準備できていません。")
        engine = self.streaming_engine
        engine.on_event = self._on_live_event
        # Partials re-decode the growing buffer every ~200 ms on the capture
        # thread; after a file job that work can push live RTF well above 1
        # even when final-only decode is fine. File path keeps partials.
        # Idempotent: EngineHost + LiveTranscriber may both call prepare_live.
        cfg = getattr(engine, "config", None)
        if not getattr(self, "_live_partials_armed", False):
            if cfg is not None and hasattr(cfg, "emit_partials"):
                self._live_saved_emit_partials = bool(cfg.emit_partials)
                cfg.emit_partials = False
            else:
                self._live_saved_emit_partials = None
            self._live_partials_armed = True
        engine.reset()
        metrics = getattr(engine, "metrics", None)
        clear_run = getattr(metrics, "clear_run", None)
        if callable(clear_run):
            clear_run()
        else:
            samples = getattr(metrics, "samples", None)
            if isinstance(samples, list):
                samples.clear()
        self.drain_live_finals()
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        self.stats = StageTimes()
        self._live_t0 = None
        self._live_samples = 0
        self._live_asr_wall = 0.0

    def note_live_audio(self, samples: int, asr_wall: float) -> None:
        """Accumulate live capture ASR wall time and realtime lag.

        ``asr_wall`` is time spent in ``push_pcm`` / ``flush`` on the capture
        thread. Lag ≈ wall elapsed since first frame − heard audio seconds.
        """
        now = time.perf_counter()
        if self._live_t0 is None:
            self._live_t0 = now
        if samples > 0:
            self._live_samples += int(samples)
        if asr_wall > 0:
            self._live_asr_wall += float(asr_wall)
        heard = self._live_samples / 16000.0
        self.realtime_lag_seconds = max(
            0.0, (now - self._live_t0) - heard
        )
        self._publish_live_stats(heard)

    def finalize_live_stats(self) -> None:
        """Refresh stats after the last ``flush``; restore file partials flag."""
        heard = self._live_samples / 16000.0
        self._publish_live_stats(heard)
        cfg = getattr(self.streaming_engine, "config", None)
        saved = getattr(self, "_live_saved_emit_partials", None)
        if (
            getattr(self, "_live_partials_armed", False)
            and cfg is not None
            and saved is not None
            and hasattr(cfg, "emit_partials")
        ):
            cfg.emit_partials = saved
        self._live_partials_armed = False

    def _publish_live_stats(self, heard: float) -> None:
        """Publish StageTimes for EngineHost live verdict.

        Prefer final-segment decode metrics when present (matches CER/RTF
        gate definition). Fall back to capture-thread push/flush wall.
        Diarization / punctuation walls feed the suite UI stage cards.
        """
        engine = self.streaming_engine
        metrics = getattr(engine, "metrics", None)
        metric_audio = float(getattr(metrics, "audio_sec_total", 0.0) or 0.0)
        metric_wall = float(getattr(metrics, "wall_sec_total", 0.0) or 0.0)
        dia_wall = float(getattr(metrics, "diarization_wall_sec", 0.0) or 0.0)
        punct_wall = float(
            getattr(metrics, "punctuation_wall_sec", 0.0) or 0.0
        )
        if metric_audio > 0.0:
            wall = metric_wall
            audio = metric_audio
        else:
            wall = self._live_asr_wall
            audio = heard
        n_finals = len(getattr(metrics, "samples", []) or [])
        self.stats = StageTimes(
            asr=wall,
            diarize=_stage_sec(dia_wall),
            polish=_stage_sec(punct_wall),
            total=wall + dia_wall,
            audio_seconds=audio,
            asr_calls=n_finals,
            slices=n_finals,
        )

    def transcribe_file(self, path: Path | str) -> TranscriptResult:
        if not self.ready or self.streaming_engine is None:
            raise RuntimeError("エンジンが準備できていません。")
        path = Path(path)
        pcm, meta = load_audio_mono_16k(path)
        engine = self.streaming_engine
        engine.reset()
        metrics = getattr(engine, "metrics", None)
        clear_run = getattr(metrics, "clear_run", None)
        if callable(clear_run):
            clear_run()
        self.drain_live_finals()
        box: list[TranscriptSegment] = []

        def on_event(ev: dict) -> None:
            if ev.get("type") == "final":
                box.append(segment_from_final_event(ev))

        previous = engine.on_event
        engine.on_event = on_event
        t0 = time.monotonic()
        try:
            chunk = 1600
            for i in range(0, len(pcm), chunk):
                engine.push_pcm(pcm[i : i + chunk])
            engine.flush()
        finally:
            # Always restore live handler (flush() also resets PCM state).
            engine.on_event = previous or self._on_live_event
            self.drain_live_finals()
        wall = time.monotonic() - t0
        audio_sec = len(pcm) / 16000.0
        asr_wall = float(getattr(metrics, "wall_sec_total", 0.0) or 0.0)
        dia_wall = float(getattr(metrics, "diarization_wall_sec", 0.0) or 0.0)
        punct_wall = float(
            getattr(metrics, "punctuation_wall_sec", 0.0) or 0.0
        )
        if asr_wall <= 0.0:
            asr_wall = max(0.0, wall - dia_wall)
        self.stats = StageTimes(
            asr=asr_wall,
            diarize=_stage_sec(dia_wall),
            polish=_stage_sec(punct_wall),
            vad=0.0,
            total=max(wall, asr_wall + dia_wall),
            audio_seconds=audio_sec,
            asr_calls=max(1, len(box)),
            slices=len(box),
        )
        text = "".join(s.text for s in box)
        warnings: list[str] = []
        if meta.get("resampled"):
            warnings.append(
                f"入力 {meta['source_rate']} Hz → 16 kHz にリサンプルしました"
                f"（{meta.get('format', path.suffix)}）"
            )
        if int(meta.get("source_channels", 1)) > 1:
            warnings.append("ステレオをモノラルに混合しました")
        return TranscriptResult(
            segments=box,
            audio_seconds=audio_sec,
            processing_seconds=wall,
            text=text,
            warnings=warnings,
        )

    def close(self, timeout: float = 30.0) -> None:
        self._closed = True
        self.ready = False
        self.streaming_engine = None


def zipformer_pipeline_factory(
    device: str,
    *,
    enable_diarization: bool | None = None,
) -> ZipformerRealtimePipeline:
    """Drop-in EngineHost pipeline_factory.

    ``enable_diarization``: ``True`` / ``False`` force; ``None`` follows
    ``ASR_CONFIG`` / ``ASR_ENABLE_DIARIZATION`` (unset → OFF for library /
    CER paths; ``asr_bench`` launchers set the env to ON).
    """
    return ZipformerRealtimePipeline(
        device=device,
        root=install_root(),
        enable_diarization=enable_diarization,
    )


_TARGET_SR = 16000
# UI / dialogs; actual decode is via soundfile (+ wave fallback for PCM WAV).
SUPPORTED_AUDIO_LABEL = "WAV / FLAC / OGG / MP3 / AIFF / CAF"
SUPPORTED_AUDIO_SUFFIXES = (
    ".wav",
    ".flac",
    ".ogg",
    ".oga",
    ".mp3",
    ".aiff",
    ".aif",
    ".caf",
    ".w64",
    ".rf64",
)


def load_audio_mono_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load audio as float32 mono @ 16 kHz (resample / downmix as needed)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    suffix = path.suffix.lower()
    try:
        pcm, sr, channels, fmt = _read_with_soundfile(path)
    except Exception as sf_exc:  # noqa: BLE001
        if suffix == ".wav":
            try:
                pcm, sr, channels = _read_wav_pcm(path)
                fmt = "WAV"
            except Exception as wav_exc:  # noqa: BLE001
                raise ValueError(
                    f"音声を読めません（{path.name}）: {sf_exc}"
                ) from wav_exc
        else:
            raise ValueError(
                f"未対応または破損した音声です（{path.name} / {suffix or 'noext'}）。"
                f"対応: {SUPPORTED_AUDIO_LABEL}。詳細: {sf_exc}"
            ) from sf_exc

    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    resampled = int(sr) != _TARGET_SR
    if resampled:
        pcm = _resample_mono(pcm, int(sr), _TARGET_SR)
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    return pcm, {
        "source_rate": int(sr),
        "source_channels": int(channels),
        "resampled": resampled,
        "format": str(fmt or suffix.lstrip(".")).upper(),
        "path": str(path),
    }


def _read_with_soundfile(
    path: Path,
) -> tuple[np.ndarray, int, int, str]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "soundfile が必要です: pip install soundfile"
        ) from exc
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    channels = int(data.shape[1]) if data.ndim == 2 else 1
    if channels > 1:
        mono = data.mean(axis=1)
    else:
        mono = data[:, 0]
    info = sf.info(str(path))
    fmt = getattr(info, "format", None) or path.suffix.lstrip(".")
    return mono.astype(np.float32, copy=False), int(sr), channels, str(fmt)


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int, int]:
    """Minimal stdlib fallback for 16-bit PCM WAV."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"WAV sample width {sw * 8}-bit is unsupported without soundfile")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, int(sr), int(ch)


def _resample_mono(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or pcm.size == 0:
        return pcm.astype(np.float32, copy=False)
    # Prefer scipy polyphase when available (better anti-alias).
    try:
        from scipy.signal import resample_poly  # type: ignore

        from math import gcd

        g = gcd(src_sr, dst_sr)
        up, down = dst_sr // g, src_sr // g
        out = resample_poly(pcm.astype(np.float64), up, down)
        return out.astype(np.float32)
    except Exception:  # noqa: BLE001 — optional dep
        pass
    duration = float(pcm.size) / float(src_sr)
    n_out = max(1, int(round(duration * dst_sr)))
    x_old = np.linspace(0.0, duration, num=pcm.size, endpoint=False)
    x_new = np.linspace(0.0, duration, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, pcm).astype(np.float32)
