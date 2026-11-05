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
from whisper_diarization_suite.types import (
    FileCancelled,
    FileControl,
    TranscriptResult,
    TranscriptSegment,
    compact_speakers,
)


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


# ---------------------------------------------------------------------------
# Term dictionary (Phase 18): suite JSON [{term, reading?, aliases[]}]
# ---------------------------------------------------------------------------
_DICT_LOCK = threading.Lock()
# None = not set at runtime → ASR_DICTIONARY env → configs/terms.json.
_DICT_OVERRIDE: dict[str, Any] = {"path": None, "hotwords_score": None, "cleared": False}


def set_dictionary(path: str | Path | None, hotwords_score: float | None = None) -> None:
    """Runtime dictionary for pipelines created from now on (None = off)."""
    with _DICT_LOCK:
        _DICT_OVERRIDE["path"] = str(path) if path else None
        _DICT_OVERRIDE["hotwords_score"] = hotwords_score
        _DICT_OVERRIDE["cleared"] = path is None


def resolve_dictionary(
    root: Path, explicit: str | Path | None = None
) -> tuple[Path | None, float | None]:
    """Dictionary path + hotword score: argument → runtime → env → default.

    ``ASR_DICTIONARY`` / ``ASR_HOTWORDS_SCORE`` env; the drop-in default is
    ``<root>/configs/terms.json`` when present.
    """
    with _DICT_LOCK:
        rt = dict(_DICT_OVERRIDE)
    score_env = os.environ.get("ASR_HOTWORDS_SCORE", "").strip()
    score = rt["hotwords_score"]
    if score is None and score_env:
        try:
            score = float(score_env)
        except ValueError:
            score = None  # a typo in the env must not stop the engine load
    if explicit:
        path = Path(explicit)
    elif rt["path"]:
        path = Path(rt["path"])
    elif rt["cleared"]:
        return None, score
    elif os.environ.get("ASR_DICTIONARY", "").strip():
        path = Path(os.environ["ASR_DICTIONARY"].strip())
    else:
        for name in ("terms.json", "terms.csv", "terms.tsv"):
            default = root / "configs" / name
            if default.is_file():
                return default, score
        return None, score
    if not path.is_absolute():
        path = root / path
    return path, score


def describe_dictionary(path: Path | None, hotwords: str = "", error: str = "") -> dict[str, Any]:
    """UI / report summary of the dictionary in use."""
    info: dict[str, Any] = {"enabled": False, "path": str(path) if path else None, "error": error or None}
    if path is None or error:
        return info
    try:
        from sherpa_embed_asr.textpost import TermDictionary

        d = TermDictionary.load(path)
    except Exception as exc:  # noqa: BLE001
        info["error"] = str(exc)
        return info
    info.update(
        enabled=True,
        terms=len(d.terms),
        aliases=len(d.mapping),
        fuzzy_keys=len(d.fuzzy),
        reading_keys=len(d.readings),
        boosted=len(d.boosts),
        hotwords=len([h for h in hotwords.split("\n") if h]),
    )
    return info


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
    ranges_raw = ev.get("overlap_ranges") or ()
    ranges: tuple[tuple[float, float], ...] = tuple(
        (float(a), float(b)) for a, b in ranges_raw
    )
    return TranscriptSegment(
        start=float(ev.get("t0", 0)),
        end=float(ev.get("t1", 0)),
        text=str(ev.get("text") or ""),
        speaker=_speaker_from_event(ev),
        overlapped=bool(ev.get("overlapped", False) or ranges),
        overlap_ranges=ranges,
    )


class _SpeakerNames:
    """Engine speaker id → display label (spk_0, spk_1, ... in order of first
    appearance). Engine ids keep gaps (merged / retracted speakers are not
    renumbered); the screen shows the speakers that carry text without gaps."""

    def __init__(self) -> None:
        self._map: dict[str, str] = {}

    def __call__(self, spk: str | None) -> str | None:
        if spk is None:
            return None
        if spk not in self._map:
            self._map[spk] = f"spk_{len(self._map)}"
        return self._map[spk]


def _apply_live_relabel(track: list, relabel: list[dict], names: "_SpeakerNames") -> bool:
    """Rewrite shown segments with a re-labeling (in place): each entry of
    ``track`` is (segment, engine id at emission, speech t0, speech t1)."""
    from sherpa_embed_asr.meeting_eval import apply_relabel

    changed = False
    for seg, raw, a, b in track:
        if raw is None:
            continue
        new = names(apply_relabel(a, b, raw, relabel))
        if new != seg.speaker:
            seg.speaker = new
            changed = True
    return changed


def _relabeled(finals: list[dict], segments: list[TranscriptSegment], relabel: list[dict]) -> list[TranscriptSegment]:
    """Apply the session's final re-labeling (``speaker_relabel`` final) to
    the file result: each final takes the corrected id of its speech span."""
    if not relabel:
        return segments
    from sherpa_embed_asr.meeting_eval import apply_relabel

    out = []
    for ev, seg in zip(finals, segments):
        spk = ev.get("spk_id") or ev.get("speaker")
        if spk:
            t0 = float(ev.get("speech_t0", seg.start))
            t1 = float(ev.get("speech_t1", seg.end))
            spk = apply_relabel(t0, t1, str(spk), relabel)
        out.append(TranscriptSegment(seg.start, seg.end, seg.text, spk or None, seg.overlapped, seg.overlap_ranges))
    return out


def engine_kind(root: Path | None = None) -> str:
    """``ASR_ENGINE``: ``auto`` (default: ``native`` when the C++ library is
    found, else ``python``), ``native`` or ``python``."""
    from sherpa_embed_asr.native_engine import resolve_engine

    try:
        return resolve_engine(os.environ.get("ASR_ENGINE"), root)[0]
    except ValueError:
        return "python"


class ZipformerRealtimePipeline:
    """EngineHost-compatible pipeline backed by SimulateStreamingAsr."""

    def __init__(
        self,
        device: str = "AUTO",
        *,
        root: Path | None = None,
        enable_diarization: bool | None = None,
        dictionary: str | Path | None = None,
        hotwords_score: float | None = None,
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
        self._dictionary_arg = dictionary
        self._hotwords_arg = hotwords_score
        self.dictionary_info: dict[str, Any] = {"enabled": False, "path": None, "error": None}
        self.config_path: Path | None = None
        self.streaming_engine = None
        self._live_finals: list[TranscriptSegment] = []
        self._live_lock = threading.Lock()
        self._live_names = _SpeakerNames()
        # Shown segments with their engine ids / speech spans: the periodic
        # re-labeling rewrites their labels; relabel_rev counts rewrites so a
        # screen knows to fetch the transcript again.
        self._live_track: list = []
        self.relabel_rev = 0
        # Last file job, for relabel_file(): the finals (engine ids, speech
        # spans) while the engine still holds that session's voices.
        self._last_file: dict[str, Any] | None = None
        # Guards streaming_engine / _closed between warmup thread and close().
        self._engine_lock = threading.Lock()
        self._closed = False
        self._live_t0: float | None = None
        self._live_samples = 0
        self._live_asr_wall = 0.0
        self.engine_kind = engine_kind(self._root)

    def start_warmup(self) -> Future[float]:
        future: Future[float] = Future()

        def work() -> None:
            self.loading = True
            t0 = time.monotonic()
            try:
                from sherpa_embed_asr.pipeline import AsrHarnessConfig, SimulateStreamingAsr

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
                dict_path, score = resolve_dictionary(self._root, self._dictionary_arg)
                if self._hotwords_arg is not None:
                    score = self._hotwords_arg
                if dict_path is not None:
                    cfg.dictionary_path = str(dict_path)
                if score is not None:
                    cfg.hotwords_score = float(score)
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

                kind = engine_kind(self._root)
                if kind == "native":
                    from sherpa_embed_asr.native_engine import NativeStreamingAsr

                    engine = NativeStreamingAsr(cfg, on_event=self._on_live_event, root=self._root)
                else:
                    engine = SimulateStreamingAsr(
                        config=cfg, on_event=self._on_live_event
                    )
                self.engine_kind = kind
                dict_errors: list[str] = []
                prev_cb = engine.on_event

                def _watch(ev: dict) -> None:
                    if ev.get("type") == "metrics" and ev.get("text") == "dictionary_failed":
                        dict_errors.append(str(ev.get("warning", "")))
                    if prev_cb is not None:
                        prev_cb(ev)

                engine.on_event = _watch
                try:
                    engine.init()
                except BaseException:
                    engine.close()
                    raise
                engine.on_event = prev_cb
                self.dictionary_info = describe_dictionary(
                    dict_path, getattr(engine, "_hotwords", ""), dict_errors[0] if dict_errors else ""
                )
                if self.dictionary_info["enabled"]:
                    i = self.dictionary_info
                    self._emit(
                        "dictionary",
                        f"用語辞書 ON（{Path(i['path']).name}: 用語 {i['terms']}・"
                        f"別名 {i['aliases']}・ホットワード {i['hotwords']}）",
                    )
                elif self.dictionary_info["error"]:
                    self._emit("dictionary_failed", f"用語辞書を読めません: {self.dictionary_info['error']}")
                with self._engine_lock:
                    closed = self._closed
                    if not closed:
                        self.streaming_engine = engine
                if closed:
                    # close() ran while loading: do not leak the engine's
                    # worker threads / LLM process.
                    engine.close()
                    raise RuntimeError("パイプラインは読み込み中に閉じられました。")
                self.asr_device = engine.provider_used or self._requested
                self._emit(
                    "engine",
                    "エンジン: C++（sherpa_embed_asr ライブラリ）"
                    if self.engine_kind == "native"
                    else "エンジン: Python（SimulateStreamingAsr）"
                    + ("。C++ ライブラリが見つからないため" if "not found" in os.environ.get("ASR_ENGINE_REASON", "") else ""),
                )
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
                        "話者ラベル OFF（画面の「話者分離」、起動時の --diarization "
                        "または ASR_ENABLE_DIARIZATION=1 で有効）",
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
        kind = ev.get("type")
        if kind == "speaker_relabel":
            with self._live_lock:
                if _apply_live_relabel(self._live_track, list(ev.get("segments") or []), self._live_names):
                    self.relabel_rev += 1
            return
        if kind != "final":
            return
        seg = segment_from_final_event(ev)
        with self._live_lock:
            raw = seg.speaker
            seg.speaker = self._live_names(raw)
            self._live_track.append((seg, raw, float(ev.get("speech_t0", seg.start)), float(ev.get("speech_t1", seg.end))))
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
        # Always force emit_partials off while armed; only snapshot once.
        cfg = getattr(engine, "config", None)
        if cfg is not None and hasattr(cfg, "emit_partials"):
            if not getattr(self, "_live_partials_armed", False):
                self._live_saved_emit_partials = bool(cfg.emit_partials)
                self._live_partials_armed = True
            cfg.emit_partials = False
        elif not getattr(self, "_live_partials_armed", False):
            self._live_saved_emit_partials = None
            self._live_partials_armed = True
        engine.reset()
        self._reset_speakers(engine)
        self._last_file = None
        with self._live_lock:
            self._live_names = _SpeakerNames()
            self._live_track = []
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

    @staticmethod
    def _reset_speakers(engine: Any) -> None:
        """New recording / file = new meeting: speakers restart at spk_0
        (``reset`` alone keeps them, so a live session could continue)."""
        reset = getattr(engine, "reset_diarization", None)
        if callable(reset):
            reset()

    def transcribe_file(
        self,
        path: Path | str,
        *,
        on_progress: Any = None,
        control: FileControl | None = None,
    ) -> TranscriptResult:
        """Transcribe a file; optionally stream partial/final progress.

        ``on_progress`` receives a dict::

            {
              "type": "partial" | "final" | "position",
              "text": str,
              "t0": float,
              "t1": float,
              "committed_text": str,
              "partial_text": str,
              "segments": list[TranscriptSegment],
              "position": float, "duration": float,   # seconds fed / file length
            }

        ``control`` (optional): pause / resume / stop (keep what was
        processed) / cancel (``FileCancelled``, nothing kept).

        Every file is a new meeting: speakers restart at spk_0. The result
        takes the session's final speaker re-labeling and numbers the
        speakers that carry text without gaps (spk_0, spk_1, ...).
        """
        if not self.ready or self.streaming_engine is None:
            raise RuntimeError("エンジンが準備できていません。")
        path = Path(path)
        pcm, meta = load_audio_mono_16k(path)
        engine = self.streaming_engine
        engine.reset()
        self._reset_speakers(engine)
        self._last_file = None
        metrics = getattr(engine, "metrics", None)
        clear_run = getattr(metrics, "clear_run", None)
        if callable(clear_run):
            clear_run()
        self.drain_live_finals()
        box: list[TranscriptSegment] = []
        finals: list[dict] = []
        relabel: list[dict] = []
        names = _SpeakerNames()
        track: list = []
        duration = len(pcm) / 16000.0
        fed = 0
        # Interim refreshes only when a UI listens, on a bounded schedule
        # (see ``_file_partial_overrides``); saved values restored below.
        cfg = getattr(engine, "config", None)
        saved_cfg: dict[str, Any] = {}
        if cfg is not None:
            for key, value in _file_partial_overrides(on_progress is not None).items():
                if hasattr(cfg, key):
                    saved_cfg[key] = getattr(cfg, key)
                    setattr(cfg, key, value)

        def _notify(kind: str, text: str, t0: float, t1: float) -> None:
            if on_progress is None:
                return
            on_progress(
                {
                    "type": kind,
                    "text": text,
                    "t0": t0,
                    "t1": t1,
                    "committed_text": "".join(s.text for s in box),
                    "partial_text": text if kind == "partial" else "",
                    "segments": list(box),
                    "position": fed / 16000.0,
                    "duration": duration,
                }
            )

        def on_event(ev: dict) -> None:
            kind = ev.get("type")
            if control is not None and control.cancelled:
                return  # finals still queued in the engine: discarded
            if kind == "final":
                seg = segment_from_final_event(ev)
                raw_id = seg.speaker
                seg.speaker = names(raw_id)
                track.append((seg, raw_id, float(ev.get("speech_t0", seg.start)), float(ev.get("speech_t1", seg.end))))
                finals.append(ev)
                box.append(seg)
                _notify("final", seg.text, seg.start, seg.end)
            elif kind == "partial":
                text = str(ev.get("text") or "")
                if text:
                    _notify(
                        "partial",
                        text,
                        float(ev.get("t0", 0.0) or 0.0),
                        float(ev.get("t1", 0.0) or 0.0),
                    )
            elif kind == "speaker_relabel":
                if ev.get("final"):
                    relabel[:] = list(ev.get("segments") or [])
                elif _apply_live_relabel(track, list(ev.get("segments") or []), names):
                    self.relabel_rev += 1  # the preview shows the corrected labels

        previous = engine.on_event
        engine.on_event = on_event
        t0 = time.monotonic()
        paused_wall = 0.0
        cancelled = False
        try:
            chunk = 1600
            last_tick = 0.0
            for i in range(0, len(pcm), chunk):
                if control is not None:
                    if control.paused:
                        _notify("position", "", 0.0, 0.0)
                        p0 = time.monotonic()
                        while control.paused:
                            control.wait(0.2)
                        paused_wall += time.monotonic() - p0
                    if control.ended:
                        break
                engine.push_pcm(pcm[i : i + chunk])
                fed = min(len(pcm), i + chunk)
                now = time.monotonic()
                if now - last_tick >= 0.25:
                    last_tick = now
                    _notify("position", "", 0.0, 0.0)
            cancelled = control is not None and control.cancelled
            if cancelled:
                # Drop the open utterance and the queued finals; forget the
                # speakers this file made.
                engine.reset()
                self._reset_speakers(engine)
            else:
                engine.flush()
        finally:
            # Always restore live handler (flush() also resets PCM state).
            engine.on_event = previous or self._on_live_event
            for key, value in saved_cfg.items():
                setattr(cfg, key, value)
            self.drain_live_finals()
        if cancelled:
            raise FileCancelled(f"キャンセルしました（{fed / 16000.0:.1f} / {duration:.1f} 秒の時点）")
        stopped = control is not None and control.stopped and fed < len(pcm)
        wall = time.monotonic() - t0 - paused_wall
        audio_sec = fed / 16000.0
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
            partial=float(getattr(metrics, "partial_wall_sec", 0.0) or 0.0),
            partial_calls=int(getattr(metrics, "partial_calls", 0) or 0),
            total=max(wall, asr_wall + dia_wall),
            audio_seconds=audio_sec,
            asr_calls=max(1, len(box)),
            slices=len(box),
        )
        # Raw engine ids → final re-labeling → gap-free display numbering.
        raw = [
            TranscriptSegment(s.start, s.end, s.text, _speaker_from_event(ev), s.overlapped, s.overlap_ranges)
            for s, ev in zip(box, finals)
        ]
        segments = compact_speakers(_relabeled(finals, raw, relabel))
        self._last_file = {"finals": finals, "raw": raw}
        text = "".join(s.text for s in segments)
        warnings: list[str] = []
        if stopped:
            warnings.append(f"途中で停止しました（{audio_sec:.1f} / {duration:.1f} 秒を処理）")
        if meta.get("resampled"):
            warnings.append(
                f"入力 {meta['source_rate']} Hz → 16 kHz にリサンプルしました"
                f"（{meta.get('format', path.suffix)}）"
            )
        if int(meta.get("source_channels", 1)) > 1:
            warnings.append("ステレオをモノラルに混合しました")
        return TranscriptResult(
            segments=segments,
            audio_seconds=audio_sec,
            processing_seconds=wall,
            text=text,
            warnings=warnings,
            stopped=stopped,
            total_audio_seconds=duration,
        )

    def relabel_file(self, num_speakers: int = 0) -> list[TranscriptSegment]:
        """Re-label the last file's speakers by voice features.

        ``num_speakers`` > 0: exactly that many speakers (fewer only when the
        recording has fewer voice groups); 0 = automatic. Uses the voices the
        engine keeps from that file (until the next file / live start).
        """
        last = self._last_file
        engine = self.streaming_engine
        if last is None or engine is None:
            raise RuntimeError("振り直せるファイルの結果がありません（次のファイルやリアルタイムを始めると消えます）。")
        relabel = getattr(engine, "relabel_speakers", None)
        if not callable(relabel):
            raise RuntimeError("このエンジンは話者の振り直しに対応していません。")
        segs = relabel(int(num_speakers or 0))
        return compact_speakers(_relabeled(last["finals"], last["raw"], list(segs or [])))

    def close(self, timeout: float = 30.0) -> None:
        """Release the engine (parallel finalizer threads, LLM worker)."""
        with self._engine_lock:
            self._closed = True
            self.ready = False
            engine, self.streaming_engine = self.streaming_engine, None
        if engine is not None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001 — shutdown must not raise
                pass


# File runs feed PCM much faster than real time, so the engine's default
# wall-clock cadence (one partial per 0.2 s of *wall*) re-decodes the whole
# open utterance after almost every chunk: O(length^2) work that dominated
# file RTF on slow CPUs (measured 7x the final decode). Use the audio clock
# with geometric growth instead: partial work stays <= ~1x the final decode.
_FILE_PARTIAL_INTERVAL_SEC = 3.0
_FILE_PARTIAL_GROWTH = 1.0


def _file_partial_overrides(ui_listening: bool) -> dict[str, Any]:
    """Engine config for a file run.

    No listener → no partials (they are UI-only). ``ASR_BENCH_FILE_PARTIALS=0``
    turns them off even with a UI (pure final-decode RTF).
    """
    env = os.environ.get("ASR_BENCH_FILE_PARTIALS", "").strip().lower()
    if not ui_listening or env in ("0", "false", "no", "off"):
        return {"emit_partials": False}
    return {
        "emit_partials": True,
        "partial_clock": "stream",
        "partial_interval_sec": _FILE_PARTIAL_INTERVAL_SEC,
        "partial_growth": _FILE_PARTIAL_GROWTH,
    }


def zipformer_pipeline_factory(
    device: str,
    *,
    enable_diarization: bool | None = None,
    dictionary: str | Path | None = None,
    hotwords_score: float | None = None,
) -> ZipformerRealtimePipeline:
    """Drop-in EngineHost pipeline_factory.

    ``enable_diarization``: ``True`` / ``False`` force; ``None`` follows
    ``ASR_CONFIG`` / ``ASR_ENABLE_DIARIZATION`` (unset → OFF; library and
    bench share this default).
    """
    return ZipformerRealtimePipeline(
        device=device,
        root=install_root(),
        enable_diarization=enable_diarization,
        dictionary=dictionary,
        hotwords_score=hotwords_score,
    )


_TARGET_SR = 16000
# UI / dialogs. Decode: soundfile (libsndfile) → PyAV (bundled FFmpeg; AAC /
# M4A / MP4 …) → ffmpeg on PATH → stdlib wave for 16-bit PCM WAV.
SUPPORTED_AUDIO_LABEL = "WAV / FLAC / OGG / MP3 / M4A / AAC / AIFF / CAF"
SUPPORTED_AUDIO_SUFFIXES = (
    ".wav",
    ".flac",
    ".ogg",
    ".oga",
    ".opus",
    ".mp3",
    ".m4a",
    ".mp4",
    ".aac",
    ".aiff",
    ".aif",
    ".caf",
    ".w64",
    ".rf64",
)
# libsndfile cannot read these containers / codecs: go straight to FFmpeg.
_FFMPEG_FIRST = (".m4a", ".mp4", ".aac", ".m4b", ".mov", ".webm", ".3gp", ".wma")


def load_audio_mono_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load audio as float32 mono @ 16 kHz (resample / downmix as needed)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    suffix = path.suffix.lower()
    readers = [_read_with_soundfile, _read_with_av, _read_with_ffmpeg_cli]
    if suffix in _FFMPEG_FIRST:
        readers = [_read_with_av, _read_with_ffmpeg_cli, _read_with_soundfile]
    if suffix == ".wav":
        readers.append(_read_wav_pcm)
    errors: list[str] = []
    for reader in readers:
        try:
            got = reader(path)
            pcm, sr, channels, fmt = got[:4]
            # FFmpeg readers resample themselves; they report the source rate.
            source_rate = int(got[4]) if len(got) > 4 else int(sr)
            break
        except Exception as exc:  # noqa: BLE001 — try the next decoder
            errors.append(f"{reader.__name__.removeprefix('_read_')}: {exc}")
    else:
        hint = ""
        if suffix in _FFMPEG_FIRST:
            hint = "（M4A / AAC は PyAV が必要です: pip install av）"
        raise ValueError(
            f"未対応または破損した音声です（{path.name} / {suffix or 'noext'}）。"
            f"対応: {SUPPORTED_AUDIO_LABEL}{hint}。詳細: {' / '.join(errors)}"
        )

    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    resampled = source_rate != _TARGET_SR
    if int(sr) != _TARGET_SR:
        pcm = _resample_mono(pcm, int(sr), _TARGET_SR)
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    return pcm, {
        "source_rate": source_rate,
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


def _read_with_av(path: Path) -> tuple[np.ndarray, int, int, str, int]:
    """Decode any FFmpeg-readable file (AAC / M4A …) to float32 mono 16 kHz."""
    try:
        import av  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyAV がありません（pip install av）") from exc
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("音声トラックがありません")
        stream = container.streams.audio[0]
        channels = int(stream.codec_context.channels or 1)
        source_rate = int(stream.codec_context.sample_rate or _TARGET_SR)
        fmt = str(stream.codec_context.name or path.suffix.lstrip(".")).upper()
        resampler = av.AudioResampler(format="flt", layout="mono", rate=_TARGET_SR)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    pcm = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    return pcm, _TARGET_SR, channels, fmt, source_rate


def _read_with_ffmpeg_cli(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Last resort: ``ffmpeg`` on PATH → raw float32 mono 16 kHz."""
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg が見つかりません")
    proc = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(_TARGET_SR), "-f", "f32le", "-"],
        capture_output=True, check=False, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:])
    return np.frombuffer(proc.stdout, dtype="<f4").copy(), _TARGET_SR, 1, path.suffix.lstrip(".").upper()


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Minimal stdlib fallback for 16-bit PCM WAV (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import read_wav

    with wave.open(str(path), "rb") as wf:
        channels = int(wf.getnchannels())
    pcm, sr = read_wav(path)
    return pcm, int(sr), channels, "WAV"


def _resample_mono(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase (scipy) or linear resample (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import resample

    return resample(pcm, src_sr, dst_sr)
