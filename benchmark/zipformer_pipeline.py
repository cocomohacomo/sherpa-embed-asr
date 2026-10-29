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
    if d in ("GPU", "AUTO"):
        # Product default: OpenVINO; AUTO prefers OV CPU config on laptop without NPU.
        return "openvino:configs/openvino-cpu.config"
    return "cpu"


class ZipformerRealtimePipeline:
    """EngineHost-compatible pipeline backed by SimulateStreamingAsr."""

    def __init__(self, device: str = "AUTO", *, root: Path | None = None) -> None:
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
        self.streaming_engine = None
        self._live_finals: list[TranscriptSegment] = []
        self._live_lock = threading.Lock()
        self._closed = False

    def start_warmup(self) -> Future[float]:
        future: Future[float] = Future()

        def work() -> None:
            self.loading = True
            t0 = time.monotonic()
            try:
                from asr_sherpa_lfm.pipeline import AsrHarnessConfig, SimulateStreamingAsr

                cfg_path = self._root / "configs" / "asr_default.json"
                if cfg_path.is_file():
                    cfg = AsrHarnessConfig.from_json(cfg_path)
                else:
                    cfg = AsrHarnessConfig()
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

                finals: list[TranscriptSegment] = []

                def on_event(ev: dict) -> None:
                    if ev.get("type") != "final":
                        return
                    seg = TranscriptSegment(
                        start=float(ev.get("t0", 0)),
                        end=float(ev.get("t1", 0)),
                        text=str(ev.get("text") or ""),
                        speaker=None,
                    )
                    finals.append(seg)
                    with self._live_lock:
                        self._live_finals.append(seg)

                engine = SimulateStreamingAsr(config=cfg, on_event=on_event)
                engine.init()
                self.streaming_engine = engine
                self._finals_box = finals  # type: ignore[attr-defined]
                self.asr_device = engine.provider_used or self._requested
                self.warmup_breakdown = {
                    "load": time.monotonic() - t0,
                    "provider": 0.0,
                }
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

    def drain_live_finals(self) -> list[TranscriptSegment]:
        with self._live_lock:
            out = list(self._live_finals)
            self._live_finals.clear()
            return out

    def transcribe_file(self, path: Path | str) -> TranscriptResult:
        if not self.ready or self.streaming_engine is None:
            raise RuntimeError("エンジンが準備できていません。")
        path = Path(path)
        pcm, sr = _load_wav_mono(path)
        if sr != 16000:
            raise ValueError(f"16 kHz WAV が必要です（got {sr}）")
        engine = self.streaming_engine
        engine.reset()
        box: list[TranscriptSegment] = []

        def on_event(ev: dict) -> None:
            if ev.get("type") == "final":
                box.append(
                    TranscriptSegment(
                        start=float(ev.get("t0", 0)),
                        end=float(ev.get("t1", 0)),
                        text=str(ev.get("text") or ""),
                    )
                )

        engine.on_event = on_event
        t0 = time.monotonic()
        chunk = 1600
        for i in range(0, len(pcm), chunk):
            engine.push_pcm(pcm[i : i + chunk])
        engine.flush()
        wall = time.monotonic() - t0
        audio_sec = len(pcm) / 16000.0
        self.stats = StageTimes(
            asr=wall,
            vad=0.0,
            total=wall,
            audio_seconds=audio_sec,
            asr_calls=max(1, len(box)),
            slices=len(box),
        )
        text = "".join(s.text for s in box)
        return TranscriptResult(
            segments=box,
            audio_seconds=audio_sec,
            processing_seconds=wall,
            text=text,
            warnings=[],
        )

    def close(self, timeout: float = 30.0) -> None:
        self._closed = True
        self.ready = False
        self.streaming_engine = None


def zipformer_pipeline_factory(device: str) -> ZipformerRealtimePipeline:
    """Drop-in EngineHost pipeline_factory."""
    return ZipformerRealtimePipeline(device=device, root=install_root())


def _load_wav_mono(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError("16-bit PCM only")
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    return pcm, sr
