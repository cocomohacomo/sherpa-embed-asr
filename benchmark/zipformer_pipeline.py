"""Zipformer RealtimePipeline for suite EngineHost (file + live)."""

from __future__ import annotations

import re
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
    is_anonymous_speaker,
)

from partial_board import PartialBoard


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
    der_profile: bool | None = None,
) -> Path:
    """Pick ASR JSON: ``ASR_CONFIG`` → diarization profile → default.

    Product default remains ``asr_default.json`` (diarization OFF).
    ``der_profile`` selects the Phase 20 meeting knobs
    (``configs/asr_diarization_der.json``).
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
    want_der = (
        der_profile
        if der_profile is not None
        else _env_truthy("ASR_DER_PROFILE")
    )
    if want_dia and want_der:
        der = root / "configs" / "asr_diarization_der.json"
        if der.is_file():
            return der
    if want_dia:
        dia = root / "configs" / "asr_diarization.json"
        if dia.is_file():
            return dia
    default = root / "configs" / "asr_default.json"
    return default


def voiceprint_available() -> dict[str, Any]:
    """Native identification, or Python oed when the C++ library is absent."""
    try:
        from sherpa_embed_asr.native_engine import resolve_engine

        kind, _why = resolve_engine(
            os.environ.get("ASR_ENGINE"),
            os.environ.get("SHERPA_EMBED_ASR_ROOT") or None,
        )
        if kind == "native":
            return {"ok": True, "reason": None, "backend": "native"}
    except Exception:  # noqa: BLE001 — try the Python layer
        pass
    try:
        import oed.integrations.sherpa_embed_asr  # noqa: F401
    except Exception as exc:  # noqa: BLE001 — UI must stay up
        return {"ok": False, "reason": str(exc)}
    return {"ok": True, "reason": None, "backend": "oed"}


def voiceprint_store_for(root: Path) -> Path:
    """The store the running engine uses. The C++ engine keeps it encrypted
    (docs/VOICEPRINT_ENCRYPTION.md); the Python reference engine (only without
    the C++ library) cannot read that format and writes plain OEDSTOR2, so it
    gets a file of its own and never touches the encrypted one."""
    store = default_voiceprint_store(root)
    if engine_kind(root) == "native":
        return store
    return store.with_name("voiceprints-python-plain.oed")


def _owner_only(path: Any) -> None:
    """The voiceprint store holds biometric data: readable by its owner only (POSIX)."""
    if os.name == "nt" or not path:
        return
    try:
        os.chmod(str(path), 0o600)
    except OSError:
        pass


def default_voiceprint_store(root: Path) -> Path:
    """Persistent bench profile store (survives meetings and restarts): in the
    user's folder (userdata.py); an older store under ``<root>/.cache/bench``
    is moved there once."""
    from whisper_diarization_suite.benchmark.userdata import voiceprint_store

    return voiceprint_store(root)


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
    t0 = float(ev.get("t0", 0))
    t1 = float(ev.get("t1", 0))
    speech_t0 = float(ev.get("speech_t0", t0) or t0)
    speech_t1 = float(ev.get("speech_t1", t1) or t1)
    engine_spk = _speaker_from_event(ev)
    conf = ev.get("speaker_confidence")
    return TranscriptSegment(
        start=t0,
        end=t1,
        text=str(ev.get("text") or ""),
        speaker=engine_spk,
        overlapped=bool(ev.get("overlapped", False) or ranges),
        overlap_ranges=ranges,
        speaker_status=ev.get("speaker_status"),
        speaker_confidence=(
            None if conf is None or conf == "" else float(conf)
        ),
        speaker_name=ev.get("speaker_name"),
        speaker_enrolled=bool(ev.get("speaker_enrolled", False)),
        speech_t0=speech_t0,
        speech_t1=speech_t1,
        engine_speaker=engine_spk,
        emitted_speaker=engine_spk,
        unix_t0=None if ev.get("t0_unix") is None else float(ev["t0_unix"]),
        language=str(ev.get("language") or ""),
    )


# Text processing on the C++ engine's text worker (docs/SEIBUNKA.md,
# docs/LFM_CORRECTION.md, docs/CER_TARGET.md). seibunka follows the library
# default (on), like the deletion guard; the others are opt-in. Env ASR_SEIBUNKA / ASR_CORRECTION /
# ASR_SESSION_TERMS / ASR_DELETION_GUARD (1/0) override the defaults.
# full spec by default, like the library (docs/LIGHT_CORRECTION.md)
TEXT_OPTION_DEFAULTS = {"seibunka": True, "correction": True, "session_terms": True, "deletion_guard": True,
                        "other_languages": False, "speaker_ask": False}
_TEXT_ENV = {"seibunka": "ASR_SEIBUNKA", "correction": "ASR_CORRECTION",
             "session_terms": "ASR_SESSION_TERMS", "deletion_guard": "ASR_DELETION_GUARD",
             "other_languages": "ASR_OTHER_LANGUAGES", "speaker_ask": "ASR_SPEAKER_ASK"}
# Language profiles (docs/MULTILINGUAL.md): Zipformer folders of other
# languages under models/ (sherpa-onnx-zipformer-<code>-...), not shipped.
_LANG_DIR = re.compile(r"^sherpa-onnx-zipformer-([a-z]{2})-")


def other_language_models(root: Path | None = None) -> list[tuple[str, str]]:
    """[(code, "models/<folder>")] of the other languages' Zipformers found."""
    models = (Path(root) if root else Path(__file__).resolve().parents[1]) / "models"
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    for d in sorted(models.glob("sherpa-onnx-zipformer-*")) if models.is_dir() else []:
        m = _LANG_DIR.match(d.name)
        if not m or m.group(1) == "ja" or m.group(1) in seen or not (d / "tokens.txt").is_file():
            continue
        seen.add(m.group(1))
        out.append((m.group(1), f"models/{d.name}"))
    return out
# Multichannel input (docs/MULTICHANNEL_PLAN.md): files with several channels
# and multichannel microphones. auto = one microphone per speaker is detected
# (else the channels are mixed, as before); env ASR_INPUT_MODE.
INPUT_MODES = ("auto", "mix", "separate", "array")
INPUT_MODE_DEFAULT = "auto"


def resolve_text_options(given: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = dict(TEXT_OPTION_DEFAULTS)
    for key, env in _TEXT_ENV.items():
        val = os.environ.get(env, "").strip().lower()
        if val:
            out[key] = val in ("1", "true", "yes", "on")
    out["input_mode"] = os.environ.get("ASR_INPUT_MODE", "").strip().lower() or INPUT_MODE_DEFAULT
    for key, val in (given or {}).items():
        if key == "input_mode" and val is not None:
            out["input_mode"] = str(val).strip().lower()
        elif key in out and val is not None:
            out[key] = bool(val)
    if out["input_mode"] not in INPUT_MODES:
        out["input_mode"] = INPUT_MODE_DEFAULT
    if out["session_terms"]:
        out["correction"] = True  # the terms feed the correction's re-decode
    return out


def native_text_options(opts: dict[str, Any]) -> str:
    """The C++ options string of the text worker (and input) settings."""
    # final_postprocess=0: each final shows the ASR's text at once and its
    # NORMALIZED event brings the post-processed 正文 (the library's own
    # speed on screen, docs/POSTPROCESS.md §7)
    parts = ["final_postprocess=0",
             f"seibunka={1 if opts['seibunka'] else 0}",
             f"correction_suggest={1 if opts['correction'] else 0}",
             f"correction_session_terms={50 if opts['session_terms'] else 0}",
             f"input_mode={opts.get('input_mode', INPUT_MODE_DEFAULT)}"]
    # 欠落ガード: the library default (1.2 s, docs/CER_TARGET.md); the density
    # rule (asr_redecode_min_cps) made meetings no better, so it stays off
    parts.append(f"asr_redecode_gap_sec={1.2 if opts['deletion_guard'] else 0}")
    if opts.get("other_languages"):
        langs = other_language_models()
        if langs:
            parts.append("asr_languages=" + ",".join(f"{c}:{p}" for c, p in langs))
    if opts.get("speaker_ask"):
        parts.append("diarization_deferred=1")
    return ";".join(parts)


def apply_text_event(ev: dict, by_unix: dict) -> bool:
    """A ``normalized`` / ``correction`` event onto its final's segment (matched
    by the final's unix start). True when a segment changed."""
    kind = ev.get("type")
    key = ev.get("t0_unix")
    seg = by_unix.get(None if key is None else round(float(key), 3))
    if seg is None:
        return False
    if kind == "correction":
        if ev.get("applied"):
            if seg.raw_text is None:
                seg.raw_text = seg.text
            seg.text = str(ev.get("text") or seg.text)
            seg.corrected = True
        elif not ev.get("options"):
            # only the ASR's own doubt, no alternative: nothing for the user to pick
            seg.doubt = str(ev.get("text") or "")
        else:
            seg.suggestions.append({"kind": "correction", "to": str(ev.get("text") or ""),
                                    "prob": float(ev.get("prob") or 0.0)})
        return True
    if kind == "normalized":
        if seg.raw_text is None:
            seg.raw_text = seg.text
        seg.text = str(ev.get("text") or "")
        edits = ev.get("edits") or {}
        # homophone choices still pending in this final (docs/HOMOPHONE.md); a
        # later event for the same final (the user's pick, the re-estimate) replaces them
        seg.choices = list(ev.get("choices") or edits.get("choices") or [])
        for e in edits.get("suggestions", []) or []:
            seg.suggestions.append({"kind": "seibunka", "from": e.get("from"), "to": e.get("to")})
        return True
    return False


# How long a final waits for its 正文 before the ASR text is shown instead
# (bench, final_postprocess=0). The 正文 comes 0.01 s after it (p90) today.
FINAL_HOLD_SEC = float(os.environ.get("ASR_BENCH_FINAL_HOLD", "0.5") or 0.5)


class FeedClock:
    """When the audio up to each stream second was handed to the engine
    (monotonic): the lag of a final = its arrival − when its speech end was fed."""

    def __init__(self) -> None:
        self._sec: list[float] = []
        self._wall: list[float] = []

    def clear(self) -> None:
        self._sec.clear()
        self._wall.clear()

    def fed(self, stream_sec: float, wall: float) -> None:
        if self._sec and stream_sec <= self._sec[-1]:
            return
        self._sec.append(stream_sec)
        self._wall.append(wall)

    def wall_at(self, stream_sec: float) -> float | None:
        """The wall time the audio at ``stream_sec`` was fed (None before any)."""
        import bisect

        i = bisect.bisect_left(self._sec, stream_sec)
        if i >= len(self._sec):
            return self._wall[-1] if self._wall else None
        return self._wall[i]


def stamp_final(seg: TranscriptSegment, ev: dict, clock: FeedClock, now: float, text_follows: bool) -> None:
    """The ASR stage of a final: its lag and whether a 正文 follows."""
    fed = clock.wall_at(float(ev.get("speech_t1", seg.end) or seg.end))
    seg.asr_lag = None if fed is None else round(max(0.0, now - fed), 3)
    seg.stage = "asr" if text_follows else ""


def stamp_text(ev: dict, by_unix: dict, arrived: dict, now: float) -> None:
    """The 正文 of a final came: its lag after the ASR text."""
    if ev.get("type") != "normalized":
        return
    key = ev.get("t0_unix")
    key = None if key is None else round(float(key), 3)
    seg = by_unix.get(key)
    if seg is None:
        return
    seg.stage = "text"
    t = arrived.pop(key, None)
    if t is not None and seg.text_lag is None:
        seg.text_lag = round(max(0.0, now - t), 3)


class _SpeakerNames:
    """Engine speaker id → display label.

    Anonymous ``spk_N`` are compacted in order of first appearance.
    Enrolled / user-named ids (Phase 20 voiceprints) are shown as typed.
    """

    def __init__(self) -> None:
        self._map: dict[str, str] = {}
        self._user: dict[str, str] = {}  # engine id -> name the user gave (rename)

    def set_user(self, names: dict[str, str]) -> None:
        """Names from the engine's relabel events (they list every named id)."""
        self._user = {str(k): str(v) for k, v in (names or {}).items() if v}

    def user_named(self, spk: str | None) -> bool:
        return spk is not None and spk in self._user

    def __call__(self, spk: str | None) -> str | None:
        if spk is None:
            return None
        if spk in self._user:
            return self._user[spk]
        if not is_anonymous_speaker(spk):
            self._map[spk] = spk
            return spk
        if spk not in self._map:
            n = sum(1 for v in self._map.values() if is_anonymous_speaker(v))
            self._map[spk] = f"spk_{n}"
        return self._map[spk]


def _apply_live_relabel(track: list, relabel: list[dict], names: "_SpeakerNames", by: str = "auto") -> bool:
    """Rewrite shown segments with a re-labeling (in place): each entry of
    ``track`` is (segment, engine id at emission, speech t0, speech t1).

    Relabel rows map the id a piece was EMITTED with to its id now, so the
    emitted id stays in the track (rewriting it made every later correction
    of the same line miss: a line could only be relabeled once)."""
    from sherpa_embed_asr.meeting_eval import apply_relabel

    changed = False
    for seg, raw, a, b in track:
        if raw is None:
            continue
        engine_new = apply_relabel(a, b, raw, relabel)
        new = names(engine_new)
        if engine_new != seg.engine_speaker:
            seg.engine_speaker = engine_new
            changed = True
        if new != seg.speaker:
            seg.speaker = new
            seg.speaker_rev += 1
            seg.speaker_by = by
            if names.user_named(engine_new):
                seg.speaker_name = new  # a name the user gave: not a voiceprint identification
            elif new and not is_anonymous_speaker(new):
                seg.speaker_name = new
                seg.speaker_enrolled = True
                seg.speaker_status = "identified"
            else:
                seg.speaker_name = None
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
        from dataclasses import replace as _replace

        out.append(_replace(seg, speaker=spk or None, engine_speaker=spk or None))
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
        enable_voiceprint: bool | None = None,
        der_profile: bool | None = None,
        dictionary: str | Path | None = None,
        hotwords_score: float | None = None,
        text_options: dict | None = None,
    ) -> None:
        self._requested = (device or "AUTO").upper()
        self.text_options = resolve_text_options(text_options)
        # what the loaded engine actually runs (model / table / llama.cpp found)
        self.textproc_info: dict[str, Any] = {"native": False, "seibunka": False, "correction": False}
        self._live_by_unix: dict = {}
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
        self.enable_voiceprint = (
            enable_voiceprint
            if enable_voiceprint is not None
            else _env_truthy("ASR_VOICEPRINT")
        )
        self.der_profile = (
            der_profile
            if der_profile is not None
            else _env_truthy("ASR_DER_PROFILE")
        )
        if self.enable_voiceprint and self.enable_diarization is None:
            self.enable_diarization = True
        self._dictionary_arg = dictionary
        self._hotwords_arg = hotwords_score
        self.dictionary_info: dict[str, Any] = {"enabled": False, "path": None, "error": None}
        self.config_path: Path | None = None
        self.streaming_engine = None
        self._live_finals: list[TranscriptSegment] = []
        self._live_final_evs: list[dict] = []  # their events, for the provisional lines
        self._live_final_at: list[float] = []  # when each came (monotonic)
        self._live_lock = threading.Lock()
        # the text still being heard, one line per open utterance (live tab)
        self._live_board = PartialBoard()
        self._live_clock = FeedClock()   # stream second -> when it was fed
        self.text_follows = False        # a NORMALIZED event follows every final
        self._live_arrived: dict = {}    # final (unix start) -> when its ASR text came
        self._live_names = _SpeakerNames()
        # Shown segments with their engine ids / speech spans: the periodic
        # re-labeling rewrites their labels; relabel_rev counts rewrites so a
        # screen knows to fetch the transcript again.
        self._live_track: list = []
        self.relabel_rev = 0
        # Last file job, for relabel_file(): the finals (engine ids, speech
        # spans) while the engine still holds that session's voices.
        self._last_file: dict[str, Any] | None = None
        # In-flight file track (same objects the progress UI shows) so a
        # user name during ASR rewrites the preview immediately.
        self._file_track: list = []
        self._file_names = _SpeakerNames()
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
                    der_profile=self.der_profile,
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
                if self.enable_voiceprint:
                    cfg.enable_diarization = True
                    self._prepare_voiceprint_env()
                    store = voiceprint_store_for(self._root)
                    cfg.voiceprint_store = str(store)
                    cfg.voiceprint_create_store = True
                    cfg.diarization_backend = (
                        "native"
                        if engine_kind(self._root) == "native"
                        else "oed"
                    )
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

                    engine = NativeStreamingAsr(cfg, on_event=self._on_live_event, root=self._root,
                                                native_options=native_text_options(self.text_options))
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
                native = hasattr(engine, "text_status")
                status = engine.text_status() if native else {}
                self.textproc_info = {"native": native,
                                      "seibunka": bool(status.get("seibunka")),
                                      "seibunka_scorer": status.get("seibunka_scorer", ""),
                                      "correction": bool(status.get("correction")),
                                      "correction_scorer": status.get("correction_scorer", ""),
                                      "deletion_guard": bool(self.text_options["deletion_guard"] and native),
                                      "languages": [c for c, _ in other_language_models()]
                                      if native and self.text_options.get("other_languages") else [],
                                      "speaker_ask": bool(native and self.text_options.get("speaker_ask"))}
                # the engine's text worker runs: every final's 正文 follows it
                # (final_postprocess=0, native_text_options)
                self.text_follows = bool(native and (self.textproc_info["seibunka"] or self.textproc_info["correction"]))
                missing = [k for k in ("seibunka", "correction") if self.text_options[k] and not self.textproc_info[k]]
                scorer = {"ngram": "文字 n-gram", "ngram+ranker": "文字 n-gram＋BiGRU",
                          "llm": "LLM"}.get(self.textproc_info["seibunka_scorer"], "")
                on = [n for k, n in (("seibunka", f"正文化（{scorer}）" if scorer else "正文化"),
                                     ("correction", "文脈補正（LLM: llm-jp-3-150m）" if self.textproc_info["correction_scorer"] == "llm"
                                      else "文脈補正（文字 n-gram＋語のグラフ）")) if self.textproc_info[k]]
                if on:
                    self._emit("textproc", "テキスト処理 ON: " + "・".join(on) + "（プロセス内）")
                if missing:
                    self._emit("textproc_unavailable",
                               "テキスト処理を使えません（" + "・".join(
                                   {"seibunka": "正文化", "correction": "文脈補正"}[k] for k in missing) +
                               "）: 正文化は C++ エンジンと models/seibunka/kana_kanji.tsv、"
                               "文脈補正は configs/seibunka_ngram.bin が必要です（correction_lm=lfm のときは llama.cpp と models/lfm）。")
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
                    extra = ""
                    if self.enable_voiceprint:
                        extra = (
                            "・声紋 ON（native）"
                            if kind == "native"
                            else "・声紋 ON（Python / oed）"
                        )
                    if self.der_profile:
                        extra += "・会議向け閾値"
                    self._emit(
                        "diarization",
                        "話者ラベル ON"
                        f"（config={cfg_path.name}{extra}）",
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
                if "names" in ev:
                    self._live_names.set_user(ev.get("names") or {})
                by = "user" if ev.get("kind") == "user" else "auto"
                if _apply_live_relabel(self._live_track, list(ev.get("segments") or []), self._live_names, by):
                    self.relabel_rev += 1
            return
        if kind in ("normalized", "correction"):
            now = time.monotonic()
            with self._live_lock:
                if apply_text_event(ev, self._live_by_unix):
                    stamp_text(ev, self._live_by_unix, getattr(self, "_live_arrived", {}), now)
                    self.relabel_rev += 1  # the screen fetches the transcript again
            return
        if kind == "partial":
            # the text still being heard (docs/REALTIME_FEEDBACK.md): a
            # provisional line per utterance until its final replaces it
            self._live_board.on_partial(ev)
            return
        if kind != "final":
            return
        seg = segment_from_final_event(ev)
        now = time.monotonic()
        stamp_final(seg, ev, getattr(self, "_live_clock", None) or FeedClock(), now,
                    bool(getattr(self, "text_follows", False)))
        with self._live_lock:
            if seg.unix_t0 is not None and seg.stage == "asr" and hasattr(self, "_live_arrived"):
                self._live_arrived[round(seg.unix_t0, 3)] = now
                if len(self._live_arrived) > 512:
                    self._live_arrived.pop(next(iter(self._live_arrived)))
            # its provisional line goes when the final is drained to the screen
            # (drain_live_finals), not before: no poll may show neither
            self._live_final_evs.append(ev)
            if hasattr(self, "_live_final_at"):
                self._live_final_at.append(now)
            if seg.unix_t0 is not None:
                self._live_by_unix[round(seg.unix_t0, 3)] = seg
            raw = seg.engine_speaker or seg.speaker
            shown = seg.speaker_name or self._live_names(raw)
            seg.speaker = shown
            self._live_track.append(
                (
                    seg,
                    raw,
                    float(ev.get("speech_t0", seg.start)),
                    float(ev.get("speech_t1", seg.end)),
                )
            )
            self._live_finals.append(seg)

    def live_partial(self) -> dict | None:
        """The newest provisional line (None when every utterance has its final)."""
        lines = self.live_partials()
        return lines[-1] if lines else None

    def live_partials(self) -> list[dict]:
        """Provisional lines (the text heard and not yet final), oldest first."""
        board = getattr(self, "_live_board", None)
        return board.lines() if board is not None else []

    def drain_live_finals(self, everything: bool = False) -> list[TranscriptSegment]:
        """The finals for the screen, in order. A final whose 正文 follows waits
        here up to ``FINAL_HOLD_SEC`` for it (its provisional line stays on
        screen meanwhile): the line then changes once, from the provisional
        text to the 正文, instead of twice (docs/POSTPROCESS.md §7).
        ``everything``: all of them now (the end of a run)."""
        now = time.monotonic()
        with self._live_lock:
            at = getattr(self, "_live_final_at", None)
            k = 0
            while k < len(self._live_finals):
                seg = self._live_finals[k]
                if (not everything and seg.stage == "asr" and at is not None and k < len(at)
                        and now - at[k] < FINAL_HOLD_SEC):
                    break  # later ones wait too: the order on screen is kept
                k += 1
            out = self._live_finals[:k]
            del self._live_finals[:k]
            evs = list(getattr(self, "_live_final_evs", [])[:k])
            if evs:
                del self._live_final_evs[:k]
            if at is not None:
                del at[:k]
        board = getattr(self, "_live_board", None)
        if board is not None:
            for ev in evs:
                board.on_final(ev)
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
        # Partials while someone talks (docs/REALTIME_FEEDBACK.md): wall clock,
        # capped by partial_max_duty, and skipped while finals wait — measured
        # on 2 cores in real time: the screen's longest still stretch 6.4 ->
        # 1.9 s, final latency unchanged (scripts/eval_display_gaps.py).
        # ASR_LIVE_PARTIALS=0 turns them off (finals only, as before).
        # Idempotent: EngineHost + LiveTranscriber may both call prepare_live.
        live_partials = os.environ.get("ASR_LIVE_PARTIALS", "").strip().lower() not in ("0", "false", "no", "off")
        cfg = getattr(engine, "config", None)
        if cfg is not None and hasattr(cfg, "emit_partials"):
            if not getattr(self, "_live_partials_armed", False):
                self._live_saved_emit_partials = bool(cfg.emit_partials)
                self._live_saved_partial_cfg = {k: getattr(cfg, k) for k in ("partial_clock", "partial_growth",
                                                                             "partial_interval_sec") if hasattr(cfg, k)}
                self._live_partials_armed = True
            cfg.emit_partials = live_partials
            if live_partials:  # a file run leaves the stream clock and its interval behind
                for k, v in (("partial_clock", "wall"), ("partial_growth", 0.0), ("partial_interval_sec", 0.2)):
                    if hasattr(cfg, k):
                        setattr(cfg, k, v)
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
        self.drain_live_finals(everything=True)
        self.realtime_lag_seconds = 0.0
        self.shedding_level = 0
        self.dropped_audio_seconds = 0.0
        self.stats = StageTimes()
        self._live_t0 = None
        self._live_samples = 0
        self._live_asr_wall = 0.0
        if hasattr(self, "_live_clock"):
            self._live_clock.clear()
            self._live_arrived.clear()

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
            # pushed just before this call: the audio was fed asr_wall ago
            if hasattr(self, "_live_clock"):
                self._live_clock.fed(self._live_samples / 16000.0, time.monotonic() - max(0.0, asr_wall))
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
            for k, v in (getattr(self, "_live_saved_partial_cfg", None) or {}).items():
                setattr(cfg, k, v)
        self._live_partials_armed = False
        self._live_board.clear()  # the last flush brought every final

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
        engine = self.streaming_engine
        multi_ok = (self.text_options.get("input_mode", "mix") != "mix" and hasattr(engine, "push_pcm_channels"))
        pcm, meta = load_audio_channels_16k(path) if multi_ok else load_audio_mono_16k(path)
        engine.reset()
        self._reset_speakers(engine)
        self._last_file = None
        metrics = getattr(engine, "metrics", None)
        clear_run = getattr(metrics, "clear_run", None)
        if callable(clear_run):
            clear_run()
        self.drain_live_finals(everything=True)
        box: list[TranscriptSegment] = []
        finals: list[dict] = []
        relabel: list[dict] = []
        names = _SpeakerNames()
        track: list = []
        self._file_names = names
        self._file_track = track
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

        board = PartialBoard()  # provisional lines until their finals
        clock = FeedClock()     # stream second -> when it was fed
        arrived: dict = {}      # final (unix start) -> when its ASR text came

        def _notify(kind: str, text: str, t0: float, t1: float) -> None:
            if on_progress is None:
                return
            lines = board.lines()
            on_progress(
                {
                    "type": kind,
                    "text": text,
                    "t0": t0,
                    "t1": t1,
                    "committed_text": "".join(s.text for s in box),
                    "partial_text": "".join(line["text"] for line in lines),
                    "partials": lines,
                    "segments": list(box),
                    "position": fed / 16000.0,
                    "duration": duration,
                }
            )

        by_unix: dict = {}

        def on_event(ev: dict) -> None:
            kind = ev.get("type")
            if control is not None and control.cancelled:
                return  # finals still queued in the engine: discarded
            if kind in ("normalized", "correction"):
                now = time.monotonic()
                if apply_text_event(ev, by_unix):
                    stamp_text(ev, by_unix, arrived, now)
                    _notify("text", "", 0.0, 0.0)
                return
            if kind == "final":
                seg = segment_from_final_event(ev)
                now = time.monotonic()
                stamp_final(seg, ev, clock, now, bool(getattr(self, "text_follows", False)))
                if seg.unix_t0 is not None:
                    by_unix[round(seg.unix_t0, 3)] = seg
                    if seg.stage == "asr":
                        arrived[round(seg.unix_t0, 3)] = now
                raw_id = seg.engine_speaker or seg.speaker
                seg.speaker = seg.speaker_name or names(raw_id)
                track.append(
                    (
                        seg,
                        raw_id,
                        float(ev.get("speech_t0", seg.start)),
                        float(ev.get("speech_t1", seg.end)),
                    )
                )
                finals.append(ev)
                box.append(seg)
                board.on_final(ev)
                _notify("final", seg.text, seg.start, seg.end)
            elif kind == "partial":
                text = str(ev.get("text") or "")
                if text and board.on_partial(ev):
                    _notify(
                        "partial",
                        text,
                        float(ev.get("t0", 0.0) or 0.0),
                        float(ev.get("t1", 0.0) or 0.0),
                    )
            elif kind == "speaker_relabel":
                if "names" in ev:
                    names.set_user(ev.get("names") or {})
                if ev.get("final"):
                    relabel[:] = list(ev.get("segments") or [])
                elif _apply_live_relabel(track, list(ev.get("segments") or []), names,
                                         "user" if ev.get("kind") == "user" else "auto"):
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
                if pcm.ndim == 2:
                    engine.push_pcm_channels(pcm[i : i + chunk])
                else:
                    engine.push_pcm(pcm[i : i + chunk])
                fed = min(len(pcm), i + chunk)
                clock.fed(fed / 16000.0, time.monotonic())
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
                # 正文 / corrections come from the text worker after the finals:
                # wait for them before the handler goes back to the live path
                if hasattr(engine, "wait_text") and (self.textproc_info.get("seibunka")
                                                      or self.textproc_info.get("correction")):
                    engine.wait_text(timeout=max(30.0, 0.5 * fed / 16000.0))
        finally:
            # Always restore live handler (flush() also resets PCM state).
            engine.on_event = previous or self._on_live_event
            for key, value in saved_cfg.items():
                setattr(cfg, key, value)
            self.drain_live_finals(everything=True)
        if cancelled:
            self._file_track = []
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
        # Engine ids → final re-labeling → display (enrolled names kept).
        from dataclasses import replace as _replace

        raw = [
            _replace(
                s,
                speaker=_speaker_from_event(ev),
                engine_speaker=_speaker_from_event(ev),
            )
            for s, ev in zip(box, finals)
        ]
        # ids after the end-of-meeting relabel (emitted_speaker keeps the id a
        # final came with: later relabel rows refer to that one)
        raw = _relabeled(finals, raw, relabel)
        segments = compact_speakers(raw)
        segments = [
            _replace(s, speaker=s.speaker_name or s.speaker) for s in segments
        ]
        self._last_file = {"finals": finals, "raw": raw}
        self._file_track = []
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
            st = engine.input_status() if pcm.ndim == 2 and hasattr(engine, "input_status") else {}
            if st.get("mode") == "separate":
                warnings.append(f"{pcm.shape[1]} チャンネルを話者ごとのマイクとして文字起こししました"
                                f"（話者 = チャンネル、docs/MULTICHANNEL_PLAN.md）")
            elif st.get("mode") == "array":
                warnings.append(f"{pcm.shape[1]} チャンネルを 1 台の機器の近いマイクとして音源分離してから文字起こししました"
                                f"（話者は声で判定、docs/MULTICHANNEL_PLAN.md §1e）")
            elif st.get("mode") == "mix":
                warnings.append(f"{pcm.shape[1]} チャンネルを混合しました（話者ごとのマイクではないと判定:"
                                f" 音量差 {st.get('level_diff_db', 0):.1f} dB / 到着の差 {st.get('lag_ms', 0):.1f} ms）")
            else:
                warnings.append("ステレオをモノラルに混合しました")
        self.last_input = (engine.input_status() if pcm.ndim == 2 and hasattr(engine, "input_status") else None)
        return TranscriptResult(
            segments=segments,
            audio_seconds=audio_sec,
            processing_seconds=wall,
            text=text,
            warnings=warnings,
            stopped=stopped,
            total_audio_seconds=duration,
        )

    def live_channels(self, device_channels: int) -> int:
        """Channels to capture live: all of a multichannel interface (up to 8)
        unless input_mode=mix (docs/MULTICHANNEL_PLAN.md)."""
        if self.text_options.get("input_mode", "mix") == "mix" or not hasattr(self.streaming_engine, "push_pcm_channels"):
            return 1
        return max(1, min(8, int(device_channels or 1)))

    def input_status(self) -> dict | None:
        engine = self.streaming_engine
        return engine.input_status() if engine is not None and hasattr(engine, "input_status") else None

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
        from dataclasses import replace as _replace

        last["raw"] = _relabeled(last["finals"], last["raw"], list(segs or []))
        out = compact_speakers(list(last["raw"]))
        return [
            _replace(s, speaker=s.speaker_name or s.speaker) for s in out
        ]

    def _prepare_voiceprint_env(self) -> None:
        """Point oed at the bench store + product Vox calibration."""
        store = voiceprint_store_for(self._root)
        store.parent.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("OED_PROFILES", str(store))
        os.environ.setdefault("OED_CREATE_STORE", "1")
        if not os.environ.get("OED_CALIBRATION", "").strip():
            try:
                from sherpa_embed_asr.pipeline.config import (
                    default_oed_calibration_path,
                )

                cal = default_oed_calibration_path(self._root)
                if cal.is_file():
                    os.environ["OED_CALIBRATION"] = str(cal)
            except Exception:  # noqa: BLE001 — oed has its own default
                pass

    def _diarizer(self) -> Any:
        engine = self.streaming_engine
        return None if engine is None else getattr(engine, "diarizer", None)

    def voiceprint_state(
        self, *, read_engine: bool = True, suggest: bool = True
    ) -> dict[str, Any]:
        """Profiles / suggestions for the bench UI.

        ``read_engine`` false skips the profile list and the label
        suggestions. Both take the finalizer lock. The transcript poll
        passes ``suggest`` false and composes that list from rows it
        already has. Actions (名前を付ける、登録) still ask the engine.
        """
        avail = voiceprint_available()
        dia = self._diarizer()
        identifying = bool(dia is not None and hasattr(dia, "reject_segment"))
        profiles: list[dict[str, Any]] = []
        suggestions: list[dict[str, Any]] = []
        store_path = os.environ.get("OED_PROFILES") or str(
            voiceprint_store_for(self._root)
        )
        warning = None if avail["ok"] else avail["reason"]
        if identifying and read_engine:
            store = getattr(dia, "store", None)
            if store is not None:
                model = getattr(store, "main", None)
                for sid, prof in store.profiles.items():
                    active = prof.active(model)
                    profiles.append(
                        {
                            "id": sid,
                            "name": prof.display_name,
                            "samples": len(active),
                            "seconds": round(
                                sum(float(s.duration) for s in active), 1
                            ),
                            "status": prof.status,
                        }
                    )
            if suggest:
                try:
                    suggestions = list(dia.suggest_labels(3) or [])
                except Exception as exc:  # noqa: BLE001 — UI still works
                    warning = str(exc)
        return {
            "enabled": bool(self.enable_voiceprint) and identifying,
            "available": bool(avail["ok"]),
            "reason": warning,
            "engine_kind": self.engine_kind,
            "store": store_path,
            "profiles": profiles,
            "suggestions": suggestions,
            "der_profile": bool(self.der_profile),
        }

    def _relabel_dicts(self, rows: list) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for row in rows or []:
            if isinstance(row, dict):
                out.append(row)
                continue
            t0, t1, old, new = row
            out.append({"t0": t0, "t1": t1, "from": old, "to": new})
        return out

    def _apply_voiceprint_relabel(self, rows: list[dict[str, Any]], by: str = "auto") -> None:
        """Rewrite live / in-flight-file / last-file labels after a name."""
        if not rows:
            return
        with self._live_lock:
            if by == "user":
                names = {r["to"]: r["name"] for r in rows if r.get("name")}
                self._live_names.set_user(names)
                self._file_names.set_user(names)
            if _apply_live_relabel(self._live_track, rows, self._live_names, by):
                self.relabel_rev += 1
            for seg, raw, _a, _b in self._live_track:
                if seg.speaker_name:
                    seg.speaker = seg.speaker_name
            if self._file_track:
                _apply_live_relabel(
                    self._file_track, rows, self._file_names, by
                )
        last = self._last_file
        if last is None:
            return
        from dataclasses import replace as _replace
        from sherpa_embed_asr.meeting_eval import apply_relabel

        user = {r["to"]: r["name"] for r in rows if r.get("name")}
        updated = []
        for seg in last["raw"]:
            emitted = seg.emitted_speaker or seg.engine_speaker or seg.speaker
            t0 = float(seg.speech_t0 if seg.speech_t0 is not None else seg.start)
            t1 = float(seg.speech_t1 if seg.speech_t1 is not None else seg.end)
            spk = apply_relabel(t0, t1, str(emitted), rows) if emitted else emitted
            if spk == (seg.engine_speaker or seg.speaker) and not user.get(spk):
                updated.append(seg)
                continue
            updated.append(_replace(seg, speaker=spk, engine_speaker=spk, speaker_name=user.get(spk),
                                    speaker_rev=seg.speaker_rev + 1, speaker_by="user"))
        last["raw"] = updated

    def file_segments(self) -> list[TranscriptSegment] | None:
        """Current display segments of the in-flight or last file."""
        from dataclasses import replace as _replace

        if self._file_track:
            segs = [item[0] for item in self._file_track]
            segs = compact_speakers(list(segs))
            return [
                _replace(s, speaker=s.speaker_name or s.speaker) for s in segs
            ]
        last = self._last_file
        if last is None:
            return None
        segs = compact_speakers(list(last["raw"]))
        return [
            _replace(s, speaker=s.speaker_name or s.speaker) for s in segs
        ]

    def label_speaker(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: str | None = None,
        consent_ref: str = "bench-ui",
    ) -> dict[str, Any]:
        """Name the piece overlapping ``[t0, t1]`` (oed ``label_segment``)."""
        dia = self._diarizer()
        if dia is None or not hasattr(dia, "reject_segment"):
            raise RuntimeError(
                "声紋識別が有効ではありません。"
                "ヘッダーの「声紋識別」を ON にしてください。"
            )
        name = display_name or speaker_id
        result = dia.label_segment(
            float(t0), float(t1), str(speaker_id), name, consent_ref
        )
        rows = self._relabel_dicts(result.get("relabel") or [])
        engine = self.streaming_engine
        emit = getattr(engine, "_emit_relabel", None)
        tuples = result.get("relabel") or []
        if tuples and callable(emit):
            emit(tuples, final=False)
        self._apply_voiceprint_relabel(rows)
        saved = self._save_voiceprints_quietly()
        state = self.voiceprint_state()
        state.update(
            ok=True,
            warning=result.get("warning"),
            relabel=len(rows),
            saved=saved,
        )
        return state

    def reject_speaker(self, t0: float, t1: float, speaker_id: str) -> dict[str, Any]:
        """This piece is not ``speaker_id``."""
        dia = self._diarizer()
        if dia is None or not hasattr(dia, "reject_segment"):
            raise RuntimeError("声紋識別が有効ではありません。")
        result = dia.reject_segment(float(t0), float(t1), str(speaker_id))
        rows = self._relabel_dicts(result.get("relabel") or [])
        emit = getattr(self.streaming_engine, "_emit_relabel", None)
        tuples = result.get("relabel") or []
        if tuples and callable(emit):
            emit(tuples, final=False)
        self._apply_voiceprint_relabel(rows)
        self._save_voiceprints_quietly()
        state = self.voiceprint_state()
        state.update(ok=True, warning=result.get("warning"), relabel=len(rows))
        return state

    def unlabel_speaker(self, t0: float, t1: float) -> dict[str, Any]:
        """Drop the user name on the piece overlapping ``[t0, t1]``."""
        dia = self._diarizer()
        if dia is None or not hasattr(dia, "unlabel_segment"):
            raise RuntimeError("声紋識別が有効ではありません。")
        result = dia.unlabel_segment(float(t0), float(t1))
        rows = self._relabel_dicts(result.get("relabel") or [])
        emit = getattr(self.streaming_engine, "_emit_relabel", None)
        tuples = result.get("relabel") or []
        if tuples and callable(emit):
            emit(tuples, final=False)
        self._apply_voiceprint_relabel(rows)
        self._save_voiceprints_quietly()
        state = self.voiceprint_state()
        state.update(ok=True, warning=result.get("warning"), relabel=len(rows))
        return state

    # ---- realtime feedback (docs/REALTIME_FEEDBACK.md): C++ engine only ----
    def _feedback_engine(self, method: str) -> Any:
        engine = self.streaming_engine
        if engine is None or not callable(getattr(engine, method, None)):
            raise RuntimeError("この操作は C++ エンジン（native）でだけ使えます。")
        return engine

    def _display_of(self, engine_id: str) -> str:
        """What the screen shows for an engine speaker id (the same
        compaction / names as the transcript, so the two always agree)."""
        # the session is the file when one ran after the last live start
        # (prepare_live clears _last_file); otherwise the live transcript
        if self._file_track or self._last_file is not None:
            shown = [seg for seg in self.file_segments() or []]
        else:
            shown = [seg for seg, _raw, _a, _b in list(self._live_track)]
        for seg in shown:
            if seg.engine_speaker == engine_id and seg.speaker:
                return seg.speaker
        return engine_id

    def speakers(self) -> list[dict[str, Any]]:
        """Speakers of the current session: engine id, what the screen shows, talk time."""
        engine = self.streaming_engine
        fn = getattr(engine, "speakers", None)
        if not callable(fn):
            return []
        out = []
        for row in fn():
            if row.get("id") == "?":  # speaker_ask: lines not decided yet are no speaker
                continue
            label = row.get("name") or self._display_of(str(row.get("id")))
            out.append({"id": row.get("id"), "label": label, "name": row.get("name") or "",
                        "seconds": row.get("seconds", 0.0), "pieces": row.get("pieces", 0)})
        return out

    def rename_speaker(self, engine_id: str, name: str) -> dict[str, Any]:
        engine = self._feedback_engine("rename_speaker")
        before = len(getattr(engine, "_relabel", []))
        engine.rename_speaker(engine_id, name)
        self._apply_voiceprint_relabel(list(getattr(engine, "_relabel", [])[before:]), by="user")
        return {"ok": True, "speakers": self.speakers()}

    def merge_speakers(self, from_id: str, into_id: str) -> dict[str, Any]:
        engine = self._feedback_engine("merge_speakers")
        rows = engine.merge_speakers(from_id, into_id)
        self._apply_voiceprint_relabel(list(rows), by="user")
        return {"ok": True, "changed": sum(1 for r in rows if r["from"] != r["to"]), "speakers": self.speakers()}

    def label_requests(self, k: int = 1) -> list[dict[str, Any]]:
        """speaker_ask (diarization_deferred): the pieces the engine asks about,
        candidates with what the screen calls them."""
        engine = self.streaming_engine
        fn = getattr(engine, "label_requests", None)
        if not callable(fn):
            return []
        out = []
        for r in fn(int(k), 2.0):
            cands = [{"id": c.get("speaker"), "label": self._display_of(str(c.get("speaker"))),
                      "score": round(float(c.get("score") or 0.0), 3)} for c in r.get("candidates") or []]
            out.append({"t0": r["t0"], "t1": r["t1"], "why": r.get("why", ""), "candidates": cands})
        return out

    def answer_speaker(self, t0: float, t1: float, into_id: str | None, name: str = "") -> dict[str, Any]:
        """The user's answer to "who is this?": that person (or a new one, named)."""
        res = self.move_segment(t0, t1, into_id)
        if not into_id and name.strip() and res.get("speaker"):
            res = {**self.rename_speaker(str(res["speaker"]), name.strip()), "speaker": res["speaker"]}
        return res

    def move_segment(self, t0: float, t1: float, into_id: str | None) -> dict[str, Any]:
        engine = self._feedback_engine("move_segment")
        before = len(getattr(engine, "_relabel", []))
        new_id = engine.move_segment(float(t0), float(t1), into_id or None)
        self._apply_voiceprint_relabel(list(getattr(engine, "_relabel", [])[before:]), by="user")
        return {"ok": True, "speaker": new_id, "speakers": self.speakers()}

    def edit_final(self, t0: float, t1: float, text: str, learn: bool = True) -> dict[str, Any]:
        """The user corrected a final on screen (its speech span [t0, t1]): the
        engine's transcript takes it and learns the new words as hotwords; the
        shown segment changes too."""
        engine = self._feedback_engine("edit_final")
        text = str(text or "").strip()
        if not text:
            raise RuntimeError("空の文にはできません。")
        added = engine.edit_final(float(t0), float(t1), text, learn)

        def best_of(segs: list) -> Any:
            best, best_ov = None, 0.0
            for seg in segs:
                a = seg.speech_t0 if seg.speech_t0 is not None else seg.start
                b = seg.speech_t1 if seg.speech_t1 is not None else seg.end
                ov = min(float(t1), float(b)) - max(float(t0), float(a))
                if ov > best_ov:
                    best, best_ov = seg, ov
            return best

        with self._live_lock:
            pools = [[x[0] for x in self._live_track], [x[0] for x in self._file_track or []]]
            if self._last_file is not None:
                pools.append(list(self._last_file["raw"]))
            for pool in pools:
                seg = best_of(pool)
                if seg is not None:
                    if seg.raw_text is None:
                        seg.raw_text = seg.text  # keep what was recognized (原文)
                    seg.text = text
                    seg.edited = True
                    seg.suggestions = []  # the user decided
                    seg.choices = []      # their places no longer match the text
            self.relabel_rev += 1  # the live screen fetches the transcript again
        state = self.hotwords()
        state["added"] = added
        return state

    def choose_homophone(self, choice_id: int, text: str) -> dict[str, Any]:
        """The user's pick for a pending same-reading choice (docs/HOMOPHONE.md).
        The engine changes that final and decides what the pick now settles
        elsewhere; every changed final comes back as a "normalized" event and
        is applied to the shown segments (live, running file, finished file)."""
        engine = self._feedback_engine("choose_homophone")
        text = str(text or "").strip()
        if not text:
            raise RuntimeError("空の表記は選べません。")
        seen: list[dict] = []
        prev = engine.on_event

        def tap(ev: dict) -> None:  # finals of a running session keep flowing to their handler
            if ev.get("type") == "normalized":
                seen.append(ev)
            if prev is not None:
                prev(ev)

        engine.on_event = tap
        try:
            changed = int(engine.choose_homophone(int(choice_id), text))
        finally:
            engine.on_event = prev
        auto = 0
        with self._live_lock:
            pools = [[x[0] for x in self._live_track], [x[0] for x in self._file_track or []]]
            if self._last_file is not None:
                pools.append(list(self._last_file["raw"]))
            for ev in seen:
                key = ev.get("t0_unix")
                if key is None:
                    continue
                key = round(float(key), 3)
                auto += 1 if (ev.get("edits") or {}).get("by") == "auto" else 0
                for pool in pools:
                    for seg in pool:
                        if seg.unix_t0 is not None and round(seg.unix_t0, 3) == key:
                            if seg.raw_text is None:
                                seg.raw_text = seg.text
                            seg.text = str(ev.get("text") or "")
                            seg.choices = list(ev.get("choices") or [])
            # the pick itself may leave the text as it was (the current spelling chosen):
            # no event then, but the choice is settled — drop it from the shown segments
            for pool in pools:
                for seg in pool:
                    if seg.choices:
                        seg.choices = [c for c in seg.choices if int(c.get("id", -1)) != int(choice_id)]
            self.relabel_rev += 1
        return {"ok": True, "changed": changed, "auto": auto}

    def set_hotwords(self, terms: list[str]) -> dict[str, Any]:
        engine = self._feedback_engine("set_hotwords")
        engine.set_hotwords([str(t).strip() for t in terms if str(t).strip()])
        return self.hotwords()

    def hotwords(self) -> dict[str, Any]:
        fn = getattr(self.streaming_engine, "hotwords", None)
        state = fn() if callable(fn) else {}
        state["available"] = callable(getattr(self.streaming_engine, "set_hotwords", None))
        return state

    def enroll_speaker(
        self,
        pcm: Any,
        speaker_id: str,
        display_name: str | None = None,
        sample_rate: int = 16000,
    ) -> dict[str, Any]:
        """Pre-enroll one speaker from mono PCM (before or during ASR)."""
        sid = str(speaker_id or "").strip()
        if not sid:
            raise RuntimeError("話者の名前を入れてください。")
        name = display_name or sid
        samples = np.ascontiguousarray(
            np.asarray(pcm, dtype=np.float32).reshape(-1)
        )
        if samples.size == 0:
            raise RuntimeError("登録する音声が空です。")
        dia = self._diarizer()
        if dia is None or not hasattr(dia, "reject_segment"):
            raise RuntimeError(
                "声紋識別が有効ではありません。"
                "ヘッダーの「声紋識別」を ON にしてください。"
            )
        engine = self.streaming_engine
        native = getattr(engine, "enroll_speaker", None)
        result: dict[str, Any]
        if callable(native):
            result = native(samples, sid, name)
        elif dia is not None and callable(getattr(dia, "enroll", None)):
            store = getattr(dia, "store", None)
            if store is None:
                raise RuntimeError("声紋ストアがありません。")
            raw = dia.enroll(
                store,
                sid,
                samples,
                display_name=name,
                sample_rate=int(sample_rate),
            )
            result = raw if isinstance(raw, dict) else {"samples": 0}
        else:
            raise RuntimeError("このエンジンは声紋の事前登録に対応していません。")
        saved = self._save_voiceprints_quietly()
        state = self.voiceprint_state()
        state.update(
            ok=True,
            enrolled=sid,
            samples=result.get("samples"),
            seconds=round(float(samples.size) / float(sample_rate or 16000), 1),
            saved=saved,
        )
        return state

    def enroll_file(
        self,
        path: Path | str,
        speaker_id: str,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Pre-enroll from a WAV / other audio file (16 kHz mono)."""
        pcm, _meta = load_audio_mono_16k(path)
        return self.enroll_speaker(pcm, speaker_id, display_name)

    def save_voiceprints(self) -> dict[str, Any]:
        """Write the profile store to disk."""
        dia = self._diarizer()
        if dia is None or not hasattr(dia, "save_store"):
            raise RuntimeError("声紋識別が有効ではありません。")
        path = dia.save_store()
        _owner_only(path)
        state = self.voiceprint_state()
        state.update(ok=True, saved=str(path))
        return state

    def delete_voiceprint(self, speaker_id: str) -> dict[str, Any]:
        """Erase one enrolled speaker (all samples) from the store and the file."""
        sid = str(speaker_id or "").strip()
        if not sid:
            raise RuntimeError("消す話者を選んでください。")
        dia = self._diarizer()
        delete = getattr(dia, "delete_profile", None)
        if callable(delete):
            try:
                delete(sid)
            except RuntimeError as exc:
                raise RuntimeError(f"声紋を消せませんでした（{sid}）: {exc}") from exc
        else:
            store = getattr(dia, "store", None)  # Python / oed (reference path)
            remove = getattr(store, "delete", None) or getattr(store, "remove", None)
            if not callable(remove):
                raise RuntimeError("このエンジンは声紋の削除に対応していません。")
            remove(sid)
            self._save_voiceprints_quietly()
        state = self.voiceprint_state()
        state.update(ok=True, deleted=sid)
        return state

    def _save_voiceprints_quietly(self) -> str | None:
        dia = self._diarizer()
        save = getattr(dia, "save_store", None)
        if not callable(save):
            return None
        try:
            path = save()
        except Exception:  # noqa: BLE001 — labeling still applied
            return None
        _owner_only(path)
        return str(path)

    def close(self, timeout: float = 30.0) -> None:
        """Release the engine (parallel finalizer threads, LLM worker)."""
        with self._engine_lock:
            self._closed = True
            self.ready = False
            engine, self.streaming_engine = self.streaming_engine, None
        if engine is None:
            return
        done = threading.Event()

        def work() -> None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001 — shutdown must not raise
                pass
            finally:
                done.set()

        threading.Thread(target=work, name="zipformer-close", daemon=True).start()
        if not done.wait(max(0.1, float(timeout))):
            raise TimeoutError(
                f"エンジンの解放が {timeout:.0f} 秒以内に終わりませんでした。"
            )


# File runs feed PCM much faster than real time, so the engine's default
# wall-clock cadence (one partial per 0.2 s of *wall*) re-decodes the whole
# open utterance after almost every chunk: O(length^2) work that dominated
# file RTF on slow CPUs (measured 7x the final decode). Use the audio clock
# with geometric growth instead: partial work stays <= ~1x the final decode.
_FILE_PARTIAL_INTERVAL_SEC = 1.5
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
    enable_voiceprint: bool | None = None,
    der_profile: bool | None = None,
    dictionary: str | Path | None = None,
    hotwords_score: float | None = None,
    text_options: dict | None = None,
) -> ZipformerRealtimePipeline:
    """Drop-in EngineHost pipeline_factory.

    ``enable_diarization``: ``True`` / ``False`` force; ``None`` follows
    ``ASR_CONFIG`` / ``ASR_ENABLE_DIARIZATION`` (unset → OFF; library and
    bench share this default).
    ``enable_voiceprint``: Phase 20 identification (native, or oed).
    ``der_profile``: Phase 20 meeting knobs (change 0.40 / absorb 0.08).
    """
    return ZipformerRealtimePipeline(
        device=device,
        root=install_root(),
        enable_diarization=enable_diarization,
        enable_voiceprint=enable_voiceprint,
        der_profile=der_profile,
        dictionary=dictionary,
        hotwords_score=hotwords_score,
        text_options=text_options,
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


def load_audio_channels_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Every channel at 16 kHz: (frames, channels) float32 (multichannel input,
    docs/MULTICHANNEL_PLAN.md). One channel, or a file soundfile cannot read:
    load_audio_mono_16k's 1-D array."""
    path = Path(path)
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception:  # noqa: BLE001 — FFmpeg containers etc.: mono as before
        return load_audio_mono_16k(path)
    if data.ndim != 2 or data.shape[1] < 2:
        return load_audio_mono_16k(path)
    chans = [data[:, k] if int(sr) == _TARGET_SR else _resample_mono(data[:, k], int(sr), _TARGET_SR)
             for k in range(data.shape[1])]
    n = min(len(c) for c in chans)
    pcm = np.ascontiguousarray(np.stack([c[:n] for c in chans], axis=1), dtype=np.float32)
    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    return pcm, {"source_rate": int(sr), "source_channels": int(data.shape[1]),
                 "resampled": int(sr) != _TARGET_SR, "format": path.suffix.lstrip(".").upper(), "path": str(path)}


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
