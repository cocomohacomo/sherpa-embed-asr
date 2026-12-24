"""ベンチマークアプリの状態（エンジンの読み込み・ファイル・リアルタイム・マイクテスト）。

HTTP の層から切り離してあり、テストでは偽のパイプラインと偽のマイクを渡す。
パイプラインで同時に動かせる文字起こしは 1 つなので、ファイルとリアルタイムは
排他にする（``BusyError``）。マイクテストはモデルを使わないので、読み込み中でも動く。
"""

from __future__ import annotations

import inspect
import logging
import math
import os
import shutil
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import asdict, dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from whisper_diarization_suite.audio.level import LevelMeter
from whisper_diarization_suite.benchmark.requirements import evaluate_requirements
from whisper_diarization_suite.diagnostics import Diagnostic
from whisper_diarization_suite.live import LiveTranscriber
from whisper_diarization_suite.pipeline import RealtimePipeline
from whisper_diarization_suite.protocols import CaptureStream
from whisper_diarization_suite.timing import StageTimes
from whisper_diarization_suite.turns import (
    MergedTurn,
    SpeakerTurnMerger,
    TurnOptions,
    merge_speaker_turns,
)
from whisper_diarization_suite.types import (
    FileCancelled,
    FileControl,
    TranscriptResult,
    TranscriptSegment,
    identification_counts,
)

_log = logging.getLogger(__name__)

# API 互換のため AUTO/GPU も受け付ける（どれも CPU ONNX Runtime で動く）。
DEVICES = ("AUTO", "GPU", "CPU")
# 状態の問い合わせがこの秒数途絶えたら、ブラウザを閉じたとみなしてマイクを止める。
IDLE_STOP_SECONDS = 60.0
# リアルタイムの状態を記録する間隔。
SAMPLE_SECONDS = 1.0
# 終了時の待ち方。溜まった音声の処理は少しだけ待ち、残りは捨てて止める（パイプラインの
# close() が中断する）。読み込み中は長く待たない。
_FINISH_GRACE_SECONDS = 10.0
_FINISH_RECORD_SECONDS = 10.0
CLOSE_TIMEOUT_SECONDS = 30.0
_CLOSE_WHILE_LOADING_SECONDS = 2.0
# 警告の表示に残す件数。
MAX_EVENTS = 200
# 長時間・長期の起動でもメモリが増え続けないように:
# ライブの状況記録は点数を上限で抑え（超えたら隣どうしを最大値でまとめて解像度を半分に）、
# 実行履歴の本文（発話・まとめ・全文・状況記録）は最近の分だけ持つ（古い分は数値の要約だけ残す）。
MAX_TIMELINE_POINTS = 3600
MAX_FULL_RUNS = 20
_RUN_BULK_KEYS = ("segments", "turns", "text", "timeline")
# リアルタイムの判定: 遅れがこれを超えたら「追いついていない」。
LAG_LIMIT_SECONDS = 30.0
# 事前の声紋登録（マイク）の推奨秒数。
ENROLL_SECONDS = 20.0
# 画面から変えられる発話のまとめ方（TurnOptions の項目）と、秒の上限。
_TURN_NUMBERS = ("max_gap_seconds", "max_turn_seconds", "backchannel_seconds")
# saved turn options of an older default (gap 3 s / turn 60 s) are not taken
TURN_OPTIONS_REV = 2
_TURN_FLAGS = ("merge_unknown", "absorb_backchannel")
_TURN_MAX_SECONDS = 3600.0


class BusyError(RuntimeError):
    """別の処理の最中で始められない（HTTP では 409）。"""


PipelineFactory = Callable[[str], RealtimePipeline]
StreamFactory = Callable[[int | str | None], CaptureStream]


def default_pipeline_factory(
    device: str,
    *,
    enable_diarization: bool | None = None,
    enable_voiceprint: bool | None = None,
    der_profile: bool | None = None,
    text_options: dict | None = None,
) -> RealtimePipeline:
    """sherpa-embed-asr 既定: JA Zipformer (CPU ONNX Runtime).

    Phase 20 の声紋 / 会議向け閾値もキーワードで渡す（画面の切替用）。
    """
    # Import from distro benchmark root (sibling of whisper_diarization_suite/).
    from zipformer_pipeline import zipformer_pipeline_factory

    return zipformer_pipeline_factory(
        device,
        enable_diarization=enable_diarization,
        enable_voiceprint=enable_voiceprint,
        der_profile=der_profile,
        text_options=text_options,
    )


def default_stream_factory(device: int | str | None) -> CaptureStream:
    """マイクテスト用に、つなぎ直しをしない素の取り込みを開く。"""
    from whisper_diarization_suite.audio.capture import MicrophoneStream

    return MicrophoneStream(device=device)


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _attach_identification(
    run: dict[str, Any], segments: Sequence[TranscriptSegment]
) -> None:
    """Copy speaker / voiceprint counts onto a file or live run dict."""
    run.update(identification_counts(segments))


# LabelingSession::Suggest's minimum piece length. Rows shorter than this
# are not offered as "worth naming".
_SUGGEST_MIN_SEC = 1.0
_SUGGEST_LIMIT = 3


def _row_field(row: Any, name: str, default: Any = None) -> Any:
    """A field of a segment object or of the dict the page already holds."""
    if isinstance(row, Mapping):
        return row.get(name, default)
    return getattr(row, name, default)


def _row_span(row: Any) -> tuple[float, float]:
    """Speech span of a row (falls back to the transcript times)."""
    t0 = _row_field(row, "speech_t0")
    t1 = _row_field(row, "speech_t1")
    if t0 is None or t1 is None:
        t0 = _row_field(row, "start", _row_field(row, "t0", 0.0))
        t1 = _row_field(row, "end", _row_field(row, "t1", 0.0))
    try:
        return float(t0 or 0.0), float(t1 or 0.0)
    except (TypeError, ValueError):
        return 0.0, 0.0


def _snapshot_rows(rows: Sequence[Any]) -> list[Any]:
    """Copy the rows the screen already holds.

    A file or live worker mutates segment fields in place. The poll reads
    them after it has released the host lock, so the copy is taken while
    the lock is still held.
    """
    out: list[Any] = []
    for row in rows or []:
        if isinstance(row, Mapping):
            out.append(dict(row))
            continue
        to_dict = getattr(row, "to_dict", None)
        out.append(to_dict() if callable(to_dict) else row)
    return out


def suggest_from_rows(rows: Sequence[Any], k: int = _SUGGEST_LIMIT) -> list[dict[str, Any]]:
    """Utterances worth naming, composed from rows the screen already has.

    The engine's ``Suggest`` reads the labeler under the same lock the
    finalizer holds, so a poll that asks for it stalls the transcript.
    This uses only the fields already copied onto each row (speaker,
    status, confidence, length). One row per speaker, highest score first.
    A row the user already named (``speaker_by == "user"``) is skipped.
    Cluster ids and dismissed pieces live only in the engine, so the
    grouping key is the speaker id.
    """
    limit = max(0, int(k))
    if limit == 0:
        return []
    scored: list[tuple[float, float, str, dict[str, Any]]] = []
    mass: dict[str, float] = {}
    prepared: list[tuple[str, float, float, Any]] = []
    for index, row in enumerate(rows or []):
        t0, t1 = _row_span(row)
        dur = t1 - t0
        if dur <= 0.0:
            continue
        key = str(_row_field(row, "engine_speaker") or _row_field(row, "speaker") or "")
        if not key:
            key = f"#{index}"
        mass[key] = mass.get(key, 0.0) + dur
        if str(_row_field(row, "speaker_by") or "") == "user":
            continue
        if dur < _SUGGEST_MIN_SEC:
            continue
        prepared.append((key, dur, t0, row))
    for key, dur, t0, row in prepared:
        try:
            conf = float(_row_field(row, "speaker_confidence") or 0.0)
        except (TypeError, ValueError):
            conf = 0.0
        conf = min(1.0, max(0.0, conf))
        uncertainty = 1.0 - conf
        status = str(_row_field(row, "speaker_status") or "")
        if status == "identified":
            uncertainty *= 0.25
            why = "check_identification"
        elif status == "unknown":
            uncertainty = max(uncertainty, 0.5)
            why = "new_voice"
        else:
            why = "unidentifiable"
        novelty = 1.0 if key.startswith("#") else 1.0 + math.log1p(mass.get(key, 0.0))
        score = min(dur, 6.0) / 6.0 * uncertainty * novelty
        who = _row_field(row, "speaker_name") or _row_field(row, "speaker") or None
        t1 = t0 + dur
        scored.append((score, t0, key, {
            "t0": t0,
            "t1": t1,
            "speaker": None if who in (None, "") else str(who),
            "why": why,
            "score": round(score, 4),
        }))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for _score, _t0, key, row in scored:
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
        if len(out) >= limit:
            break
    return out


def _stages(times: StageTimes) -> dict[str, float]:
    """Flatten StageTimes for JSON/UI (skip nested dicts like ``extras``)."""
    data: dict[str, float] = {}
    for key, value in asdict(times).items():
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)):
            data[key] = round(float(value), 3)
        # Nested bags (e.g. extras: dict) are not stage seconds — omit.
    data["rtf"] = round(float(times.rtf), 3)
    return data


class _VersionedRows:
    """A list of row dicts sent as changes (the bench's transcript, poll by poll).

    ``update`` compares the rows as they are now with the last ones; a row
    that is new or different gets the next version. ``patch(since)`` gives
    the rows changed after ``since`` with their index, and the length (rows
    past it are gone). The page keeps its copy and applies the patch: a
    poll of a long meeting carries the new and the edited lines only, not
    the whole transcript (2.5 MB for an hour, four times a second)."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.vers: list[int] = []
        self.ver = 0

    def update(self, rows: list[dict[str, Any]]) -> None:
        for i, row in enumerate(rows):
            if i < len(self.rows):
                if self.rows[i] != row:
                    self.ver += 1
                    self.rows[i], self.vers[i] = row, self.ver
            else:
                self.ver += 1
                self.rows.append(row)
                self.vers.append(self.ver)
        if len(rows) < len(self.rows):
            self.ver += 1
            del self.rows[len(rows):]
            del self.vers[len(rows):]

    def patch(self, since: int) -> dict[str, Any]:
        if since > self.ver:
            since = 0  # the page holds another job's rows
        return {"ver": self.ver, "len": len(self.rows),
                "rows": [[i, r] for i, (r, v) in enumerate(zip(self.rows, self.vers)) if v > since]}


@dataclass
class _FileJob:
    name: str
    state: str = "running"  # running / done / failed / cancelled
    started: float = field(default_factory=time.monotonic)
    error: str | None = None
    run: dict[str, Any] | None = None
    # Streaming preview while ``state == "running"`` (partial + finals so far).
    segments: list[TranscriptSegment] = field(default_factory=list)
    partial_text: str = ""
    partial_t0: float | None = None
    partial_t1: float | None = None
    # provisional lines (one per utterance heard and not yet final)
    partials: list = field(default_factory=list)
    # 中断・再開・停止・キャンセル（パイプラインが対応しているときだけ有効）。
    control: FileControl = field(default_factory=FileControl)
    controllable: bool = False
    position: float = 0.0
    duration: float = 0.0
    # the transcript as changes for the page (``state(have=...)``)
    uid: str = field(default_factory=lambda: os.urandom(6).hex())
    seg_rows: _VersionedRows = field(default_factory=_VersionedRows)
    turn_rows: _VersionedRows = field(default_factory=_VersionedRows)


@dataclass
class _Live:
    transcriber: LiveTranscriber
    device: int | str | None
    started_at: str
    started: float = field(default_factory=time.monotonic)
    ended: float | None = None
    state: str = "running"  # running / stopping / done / failed
    error: str | None = None
    segments: list[TranscriptSegment] = field(default_factory=list)
    max_lag: float = 0.0
    max_backlog: float = 0.0
    max_shedding: int = 0
    devices: list[str] = field(default_factory=list)
    timeline: list[dict[str, float]] = field(default_factory=list)
    record_dir: Path | None = None
    # 停止の後始末（溜まった音声の処理）をしているスレッド。close() はこれを待つ。
    finisher: threading.Thread | None = None


@dataclass
class _MicTest:
    device: int | str | None
    meter: LevelMeter
    stop: threading.Event = field(default_factory=threading.Event)
    error: str | None = None
    thread: threading.Thread | None = None


class EngineHost:
    """ベンチマークアプリの全状態。HTTP の各要求から呼ばれる（スレッド安全）。"""

    def __init__(
        self,
        *,
        pipeline_factory: PipelineFactory = default_pipeline_factory,
        stream_factory: StreamFactory = default_stream_factory,
        live_stream_factory: StreamFactory | None = None,
        system_info: Callable[[], dict[str, Any]] | None = None,
        idle_stop_seconds: float = IDLE_STOP_SECONDS,
        sample_rate: int = 16000,
        diarization: bool | None = None,
        voiceprint: bool | None = None,
        der_profile: bool | None = None,
        text_options: Mapping[str, Any] | None = None,
        settings: Any = None,
        sessions: Any = None,
    ) -> None:
        """``settings``: userdata.UserSettings — the screen's choices are saved
        there and the turn options / live hotwords come back from it.
        ``sessions``: sessions.SessionStore — every finished file / realtime
        run is saved there with its audio, edits included, and can be opened
        again after a restart (None: nothing is kept)."""
        if system_info is None:
            from whisper_diarization_suite.benchmark.sysinfo import collect_system_info

            system_info = collect_system_info
        self._pipeline_factory = pipeline_factory
        # 話者分離 ON / OFF（None = パイプライン任せ）。切り替えると読み直す。
        self._diarization = diarization
        self._voiceprint = voiceprint
        self._der_profile = der_profile
        # 正文化 / 文脈補正 / 語の再投入 / 欠落ガード (C++ engine's text worker);
        # None = the pipeline's defaults (正文化 on, the rest off)
        self._text_options: dict | None = dict(text_options) if text_options else None
        self._settings = settings
        self._sessions = sessions
        # the saved transcript of the shown file / realtime result (its id)
        self._session_ids: dict[str, str | None] = {"file": None, "live": None}
        self._session_timers: dict[str, threading.Timer] = {}
        if self._voiceprint:
            self._diarization = True
        self._stream_factory = stream_factory
        # None ならマイク（LiveTranscriber が開く）。テストでは偽の音源を渡す。
        self._live_stream_factory = live_stream_factory
        if live_stream_factory is None and os.environ.get("ASR_BENCH_LIVE_WAV"):
            # checks without a microphone: the live tab plays this WAV in real time
            from whisper_diarization_suite.audio.capture import WavFileStream

            wav = os.environ["ASR_BENCH_LIVE_WAV"]
            speed = float(os.environ.get("ASR_BENCH_LIVE_SPEED", "1") or 1)
            self._live_stream_factory = lambda device: WavFileStream(wav, speed)
        self._system_info = system_info
        self._idle_stop_seconds = idle_stop_seconds
        self._sample_rate = sample_rate
        self._lock = threading.RLock()
        # Last voiceprint profile list. Refreshed only while nothing is
        # transcribing: a running file holds the engine lock that lists them.
        self._voiceprint_profiles: list[dict[str, Any]] = []
        self._pipeline: RealtimePipeline | None = None
        self._device = "AUTO"
        self._loading: Future[float] | None = None
        # パイプラインを作り直している最中（閉じてから start_warmup() まで）。
        self._switching = False
        self._load_started = 0.0
        self._load_error: str | None = None
        self._load_seconds: float | None = None
        self._warmup_breakdown: dict[str, float] = {}
        self._loads: list[dict[str, Any]] = []
        self._file: _FileJob | None = None
        self._file_thread: threading.Thread | None = None
        self._live: _Live | None = None
        self._mictest: _MicTest | None = None
        self._runs: list[dict[str, Any]] = []
        # 発話のまとめ方。変えると、記録済みの結果の発話も区間から作り直す。
        self._turn_options = TurnOptions()
        saved_turns = settings.get("turn_options") if settings is not None else None
        if isinstance(saved_turns, dict) and settings.get("turn_options_rev") != TURN_OPTIONS_REV:
            # saved when 3 s / 60 s split the same speaker's lines by default:
            # the new default (no limit) wins over those two
            saved_turns = {k: v for k, v in saved_turns.items() if k not in ("max_gap_seconds", "max_turn_seconds")}
        if isinstance(saved_turns, dict):
            try:
                known = {k: v for k, v in saved_turns.items() if k in _TURN_NUMBERS or k in _TURN_FLAGS}
                self._turn_options = _turn_options(self._turn_options, known)
            except (TypeError, ValueError):
                pass  # 古い・壊れた値は既定に戻す
        self._events: list[dict[str, Any]] = []
        self._event_serial = 0
        self._system: dict[str, Any] | None = None
        self._last_seen = time.monotonic()
        self._closed = threading.Event()
        # close() を始めたら真（新しい読み込みを断る）。released は close() の結果。
        self._closing = False
        self._released: bool | None = None
        self._close_lock = threading.Lock()  # close() を同時に 2 回走らせない
        self._temp = Path(tempfile.mkdtemp(prefix="wds-benchmark-"))
        # 確定文の ▶ 再生に使う 16 kHz の WAV（file: 直近のファイル、live: 直近のリアルタイム）
        self._playback: dict[str, Path | None] = {"file": None, "live": None}
        self._watchdog = threading.Thread(target=self._watch, name="wds-bench-watchdog", daemon=True)
        self._watchdog.start()

    # --- 利用者の設定（userdata.py） ------------------------------------------------

    def _save_settings(self, **values: Any) -> None:
        if self._settings is not None:
            self._settings.update(**values)

    def _save_engine_switches(self) -> None:
        self._save_settings(diarization=self._diarization, voiceprint=self._voiceprint,
                            der_profile=self._der_profile)

    def _save_hotwords(self, pipeline: Any) -> None:
        """会議中の用語（手で入れた語＋訂正から学んだ語）を保存する。"""
        if self._settings is None:
            return
        fn = getattr(pipeline, "hotwords", None)
        try:
            state = fn() if callable(fn) else {}
        except Exception:  # noqa: BLE001 - 保存できなくても操作は成功
            return
        if not isinstance(state, dict) or "terms" not in state:
            return
        terms = [str(t) for t in list(state.get("terms") or []) + list(state.get("rejected") or [])]
        self._save_settings(hotwords=list(dict.fromkeys(terms)))

    def _restore_hotwords(self, pipeline: Any) -> None:
        terms = self._settings.get("hotwords") if self._settings is not None else None
        fn = getattr(pipeline, "set_hotwords", None)
        if not terms or not isinstance(terms, list) or not callable(fn):
            return
        try:
            fn([str(t)[:64] for t in terms[:500]])
        except Exception as exc:  # noqa: BLE001 - 用語が戻らなくても文字起こしはできる
            self._event("hotwords", f"保存していた会議中の用語を戻せませんでした: {exc}", "benchmark")

    # --- 環境 ------------------------------------------------------------------

    def system(self, *, refresh: bool = False) -> dict[str, Any]:
        with self._lock:
            cached = self._system
        if cached is not None and not refresh:
            return cached
        info = dict(self._system_info())
        if os.environ.get("ASR_BENCH_LIVE_WAV"):  # the WAV plays as the microphone (checks)
            wav = os.path.basename(os.environ["ASR_BENCH_LIVE_WAV"])
            info["audio"] = {"available": True, "devices": [{"index": 0, "name": f"WAV: {wav}", "channels": 1,
                                                            "is_default": True}]}
        info["requirements"] = evaluate_requirements(info)
        with self._lock:
            self._system = info
        return info

    @property
    def temp_dir(self) -> Path:
        """アップロードと録音を置く一時フォルダ（終了時に消す）。"""
        return self._temp

    # --- 用語辞書（sherpa-embed-asr Phase 18） -----------------------------------------

    def dictionary_state(self) -> dict[str, Any]:
        """読み込み済みエンジンの辞書の状態（パス・件数・エラー）。"""
        with self._lock:
            pipeline = self._pipeline
        info = dict(getattr(pipeline, "dictionary_info", None) or {"enabled": False, "path": None, "error": None})
        try:
            from zipformer_pipeline import resolve_dictionary
            from whisper_diarization_suite.paths import install_root

            pending, score = resolve_dictionary(install_root())
            info["pending_path"] = str(pending) if pending else None
            info["hotwords_score"] = score
            # Text shown in the dictionary editor (in use, else the pending one).
            shown = info.get("path") or info["pending_path"]
            info["content"] = None
            if shown and Path(shown).is_file() and Path(shown).stat().st_size <= 1024 * 1024:
                info["content"] = Path(shown).read_text(encoding="utf-8-sig")
                info["format"] = Path(shown).suffix.lstrip(".").lower() or "auto"
        except ImportError:
            info["unsupported"] = True
        return info

    def set_dictionary(
        self,
        content: str | None,
        hotwords_score: float | None = None,
        fmt: str = "auto",
    ) -> dict[str, Any]:
        """辞書（JSON / CSV / TSV の本文）を検証して保存し、エンジンを読み直す。

        ``content=None`` で解除。``fmt`` は auto / json / csv / tsv。
        """
        try:
            from zipformer_pipeline import set_dictionary
        except ImportError as exc:
            raise ValueError("このエンジンは用語辞書に対応していません。") from exc
        path: Path | None = None
        entries = 0
        if content is not None:
            try:
                from sherpa_embed_asr.textpost import TermDictionary, parse_dictionary

                fmt = (fmt or "auto").lower()
                if fmt == "auto":
                    fmt = "json" if content.lstrip("\ufeff").lstrip()[:1] in ("[", "{") else "csv"
                parsed = parse_dictionary(content, fmt, "辞書")
                TermDictionary.from_entries(parsed)
            except Exception as exc:  # noqa: BLE001 - 形式の誤りを画面に返す
                raise ValueError(f"辞書の形式が正しくありません: {exc}") from exc
            if not parsed:
                raise ValueError("辞書に用語がありません（1 行に 1 語、または JSON / CSV で指定してください）。")
            entries = len(parsed)
            if self._settings is not None:
                path = self._settings.save_dictionary(content, fmt)
            else:
                for old in self._temp.glob("terms.*"):
                    old.unlink(missing_ok=True)
                path = self._temp / f"terms.{fmt}"
                path.write_text(content, encoding="utf-8")
        elif self._settings is not None:
            self._settings.remove_dictionary_files()
        if hotwords_score is not None and not (0.0 <= float(hotwords_score) <= 10.0):
            raise ValueError("ホットワードの強さは 0〜10 です。")
        set_dictionary(path, hotwords_score)
        self._save_settings(dictionary={"path": str(path) if path else None, "cleared": path is None,
                                        "hotwords_score": hotwords_score})
        self.load(self._device)
        return {"ok": True, "path": str(path) if path else None, "entries": entries}

    # --- エンジンの読み込み ---------------------------------------------------------

    def load(self, device: str = "AUTO") -> None:
        """パイプラインを作り直して読み込みを始める（すぐ戻る）。"""
        device = device.upper()
        if device not in DEVICES:
            raise ValueError(f"デバイスは {' / '.join(DEVICES)} のどれかです。")
        with self._lock:
            if self._closing:
                raise BusyError("終了しています。")
            self._refuse_if_transcribing()
            if self._switching or (self._loading is not None and not self._loading.done()):
                raise BusyError("モデルを読み込んでいます。終わってから切り替えてください。")
            old, self._pipeline = self._pipeline, None
            self._switching = True
            self._device = device
            self._load_error = None
            self._load_seconds = None
            self._warmup_breakdown = {}
            self._load_started = time.monotonic()
        self._save_settings(device=device)
        try:
            self._switch(old, device)
        finally:
            with self._lock:
                self._switching = False

    @property
    def diarization_switchable(self) -> bool:
        return _accepts(self._pipeline_factory, "enable_diarization")

    def set_diarization(self, on: bool) -> dict[str, Any]:
        """話者分離を ON / OFF にしてエンジンを読み直す（すぐ戻る。読み込みは裏で進む）。"""
        if not self.diarization_switchable:
            raise BusyError("このエンジンは話者分離の切り替えに対応していません。")
        with self._lock:
            self._refuse_if_transcribing()
            if self._switching or (self._loading is not None and not self._loading.done()):
                raise BusyError("モデルを読み込んでいます。終わってから切り替えてください。")
            self._diarization = bool(on)
            if not on:
                self._voiceprint = False
            device = self._device
        self._save_engine_switches()
        self._event("diarization", "話者分離 " + ("ON" if on else "OFF") + " で読み直します。", "benchmark")
        self.load(device)
        return {"ok": True, "diarization": bool(on)}

    @property
    def voiceprint_switchable(self) -> bool:
        return _accepts(self._pipeline_factory, "enable_voiceprint")

    @property
    def der_profile_switchable(self) -> bool:
        return _accepts(self._pipeline_factory, "der_profile")

    def _current_engine_kind(self) -> str:
        pipeline = self._pipeline
        if pipeline is None:
            return ""
        return str(getattr(pipeline, "engine_kind", "") or "")

    def set_voiceprint(self, on: bool) -> dict[str, Any]:
        """声紋識別を ON / OFF にしてエンジンを読み直す。

        native のまま ``backend=native``。C++ ライブラリが無いときだけ
        Python / oed になる。
        """
        if not self.voiceprint_switchable:
            raise BusyError("このエンジンは声紋識別の切り替えに対応していません。")
        if on:
            try:
                from zipformer_pipeline import voiceprint_available

                avail = voiceprint_available()
            except Exception as exc:  # noqa: BLE001
                avail = {"ok": False, "reason": str(exc)}
            if not avail.get("ok"):
                raise BusyError(
                    "声紋識別を使えません"
                    + (f"（{avail.get('reason')}）" if avail.get("reason") else "。")
                    + " C++ ライブラリをビルドするか、隣接の"
                    " onnx-embed-diarization を入れてください。"
                )
        with self._lock:
            self._refuse_if_transcribing()
            if self._switching or (
                self._loading is not None and not self._loading.done()
            ):
                raise BusyError(
                    "モデルを読み込んでいます。終わってから切り替えてください。"
                )
            self._voiceprint = bool(on)
            if on:
                self._diarization = True
            device = self._device
        self._save_engine_switches()
        message = (
            "声紋識別を " + ("ON" if on else "OFF") + " にして読み直します。"
        )
        self._event("voiceprint", message, "benchmark")
        self.load(device)
        return {
            "ok": True,
            "voiceprint": bool(on),
            "diarization": bool(self._diarization),
        }

    @property
    def text_options_switchable(self) -> bool:
        return _accepts(self._pipeline_factory, "text_options")

    def set_text_options(self, options: Mapping[str, Any]) -> dict[str, Any]:
        """正文化などテキスト処理の ON / OFF を変えてエンジンを読み直す。"""
        if not self.text_options_switchable:
            raise BusyError("このエンジンはテキスト処理の切り替えに対応していません。")
        keys = ("seibunka", "correction", "session_terms", "deletion_guard", "other_languages", "speaker_ask",
                "input_mode")
        with self._lock:
            self._refuse_if_transcribing()
            if self._switching or (self._loading is not None and not self._loading.done()):
                raise BusyError("モデルを読み込んでいます。終わってから切り替えてください。")
            current = dict(self._text_options or {})
            for key in keys:
                if key in options:
                    current[key] = str(options[key]) if key == "input_mode" else bool(options[key])
            self._text_options = current
            device = self._device
        self._save_settings(text_options=current, text_options_rev=2)  # asr_bench.TEXT_OPTIONS_REV
        labels = {"seibunka": "正文化", "correction": "文脈補正", "session_terms": "語の再投入",
                  "deletion_guard": "欠落ガード", "other_languages": "他の言語", "speaker_ask": "話者の問い合わせ",
                  "input_mode": "複数チャンネル"}
        modes = {"auto": "自動", "mix": "混合", "separate": "話者ごとのマイク", "array": "近いマイクの音源分離"}
        summary = "・".join(f"{labels[k]} {modes.get(str(v), v) if k == 'input_mode' else ('ON' if v else 'OFF')}"
                           for k, v in current.items() if k in labels)
        self._event("textproc", f"テキスト処理（{summary}）で読み直します。", "benchmark")
        self.load(device)
        return {"ok": True, "text_options": current}

    def set_der_profile(self, on: bool) -> dict[str, Any]:
        """Phase 20 会議向け閾値（change 0.40 / absorb 0.08）で読み直す。"""
        if not self.der_profile_switchable:
            raise BusyError("このエンジンは会議向け閾値の切り替えに対応していません。")
        with self._lock:
            self._refuse_if_transcribing()
            if self._switching or (
                self._loading is not None and not self._loading.done()
            ):
                raise BusyError(
                    "モデルを読み込んでいます。終わってから切り替えてください。"
                )
            self._der_profile = bool(on)
            if on:
                self._diarization = True
            device = self._device
        self._save_engine_switches()
        self._event(
            "der_profile",
            "会議向け閾値を " + ("ON" if on else "OFF") + " にして読み直します。",
            "benchmark",
        )
        self.load(device)
        return {
            "ok": True,
            "der_profile": bool(on),
            "diarization": bool(self._diarization),
        }

    def _factory_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self._diarization is not None and _accepts(
            self._pipeline_factory, "enable_diarization"
        ):
            kwargs["enable_diarization"] = self._diarization
        if self._voiceprint is not None and _accepts(
            self._pipeline_factory, "enable_voiceprint"
        ):
            kwargs["enable_voiceprint"] = self._voiceprint
        if self._der_profile is not None and _accepts(
            self._pipeline_factory, "der_profile"
        ):
            kwargs["der_profile"] = self._der_profile
        if self._text_options is not None and _accepts(self._pipeline_factory, "text_options"):
            kwargs["text_options"] = dict(self._text_options)
        return kwargs

    def _switch(self, old: RealtimePipeline | None, device: str) -> None:
        if old is not None:
            old.close()
        started = self._load_started
        try:
            kwargs = self._factory_kwargs()
            if kwargs:
                pipeline = self._pipeline_factory(device, **kwargs)  # type: ignore[call-arg]
            else:
                pipeline = self._pipeline_factory(device)
        except Exception as exc:  # noqa: BLE001 - 欠落なども画面に出す
            with self._lock:
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._record_load(device, None, started)
            return
        pipeline.on_diagnostic = self._diagnostic
        with self._lock:
            if self._closing:
                # 作っている間に close() が始まった: 読み込まずに手放す。
                _close_quietly(pipeline, _CLOSE_WHILE_LOADING_SECONDS)
                return
            self._pipeline = pipeline
            try:
                self._loading = pipeline.start_warmup()
            except Exception as exc:  # noqa: BLE001 - 画面に出す
                self._load_error = f"{type(exc).__name__}: {exc}"
                self._record_load(device, None, started)
                return
            self._loading.add_done_callback(lambda future: self._loaded(pipeline, future))

    def _loaded(self, pipeline: RealtimePipeline, future: Future[float]) -> None:
        with self._lock:
            if pipeline is not self._pipeline:
                return
            error = (
                RuntimeError("読み込みが取り消されました。") if future.cancelled() else future.exception()
            )
            if error is not None:
                self._load_error = f"{type(error).__name__}: {error}"
            else:
                self._load_seconds = time.monotonic() - self._load_started
                self._warmup_breakdown = dict(getattr(pipeline, "warmup_breakdown", {}))
            self._record_load(self._device, pipeline, self._load_started)
        if error is None:
            self._restore_hotwords(pipeline)

    def _record_load(self, device: str, pipeline: RealtimePipeline | None, started: float) -> None:
        self._loads.append(
            {
                "at": _now(),
                "requested_device": device,
                "asr_device": None if pipeline is None or self._load_error else pipeline.asr_device,
                "seconds": None if self._load_error else round(time.monotonic() - started, 2),
                "breakdown": {key: round(value, 2) for key, value in self._warmup_breakdown.items()},
                "error": self._load_error,
            }
        )

    def _ready_pipeline(self) -> RealtimePipeline:
        pipeline = self._pipeline
        if pipeline is None:
            raise BusyError(self._load_error or "エンジンを読み込んでいません。")
        if not pipeline.ready:
            raise BusyError(self._load_error or "モデルを読み込んでいます。準備ができるまで待ってください。")
        return pipeline

    def _refuse_if_transcribing(self) -> None:
        if self._file is not None and self._file.state == "running":
            raise BusyError("ファイルを文字起こししています。")
        if self._live is not None and self._live.state in ("running", "stopping"):
            raise BusyError("リアルタイム文字起こしの最中です。停止してください。")

    # --- ファイル ----------------------------------------------------------------

    def start_file(self, path: Path, name: str, *, remove: bool = True) -> None:
        """音声ファイルを文字起こしする。

        ``remove`` が真なら終わったら消す（画面から受け取って一時フォルダに置いたもの）。
        コンソール版は利用者のファイルをそのまま渡すので偽にする。
        """
        with self._lock:
            try:
                self._refuse_if_transcribing()
                pipeline = self._ready_pipeline()
            except BaseException:
                if remove:
                    path.unlink(missing_ok=True)
                raise
            job = _FileJob(name=name)
            self._detach_session("file")  # edits of the new result must not reach the old one
            job.controllable = "control" in inspect.signature(pipeline.transcribe_file).parameters
            self._file = job
            thread = threading.Thread(
                target=self._run_file,
                args=(pipeline, job, path, remove),
                name="wds-bench-file",
                daemon=True,
            )
            self._file_thread = thread
        thread.start()

    def _file_progress(self, job: _FileJob, event: Mapping[str, Any]) -> None:
        """Apply one partial/final progress event onto the active file job."""
        kind = str(event.get("type") or "")
        with self._lock:
            if job is not self._file or job.state != "running":
                return
            if event.get("duration") is not None:
                job.position = float(event.get("position") or 0.0)
                job.duration = float(event.get("duration") or 0.0)
            if kind == "position":
                return
            segs = event.get("segments")
            if isinstance(segs, list):
                job.segments = list(segs)
            lines = event.get("partials")
            if isinstance(lines, list):
                # the pipeline's board: a final replaces only what it covers
                job.partials = [dict(x) for x in lines]
                job.partial_text = "".join(str(x.get("text") or "") for x in lines)
                job.partial_t0 = float(lines[-1]["t0"]) if lines else None
                job.partial_t1 = float(lines[-1]["t1"]) if lines else None
            elif kind == "partial":
                job.partial_text = str(event.get("partial_text") or event.get("text") or "")
                job.partial_t0 = float(event["t0"]) if event.get("t0") is not None else None
                job.partial_t1 = float(event["t1"]) if event.get("t1") is not None else None
                job.partials = ([{"text": job.partial_text, "t0": job.partial_t0, "t1": job.partial_t1}]
                                if job.partial_text else [])
            elif kind == "final":
                job.partial_text = ""
                job.partial_t0 = None
                job.partial_t1 = None
                job.partials = []

    def _run_file(self, pipeline: RealtimePipeline, job: _FileJob, path: Path, remove: bool = True) -> None:
        started_at = _now()
        play = threading.Thread(target=self._prepare_file_playback, args=(path,), name="wds-bench-play", daemon=True)
        play.start()
        try:
            transcribe = pipeline.transcribe_file

            def progress(ev: Mapping[str, Any]) -> None:
                self._file_progress(job, ev)

            # Prefer keyword when the pipeline advertises ``on_progress``.
            params = inspect.signature(transcribe).parameters
            kwargs: dict[str, Any] = {}
            if "on_progress" in params:
                kwargs["on_progress"] = progress
            if "control" in params:
                kwargs["control"] = job.control
            result = transcribe(path, **kwargs)  # type: ignore[call-arg]
        except FileCancelled as exc:
            with self._lock:
                job.state, job.error = "cancelled", f"{job.name}: {exc}"
                job.partial_text = ""
                job.partials = []
                job.segments = []
            self._event("file_cancelled", job.error or str(exc), "benchmark")
            return
        except Exception as exc:  # noqa: BLE001 - 失敗も画面とレポートに出す
            with self._lock:
                job.state, job.error = "failed", f"{type(exc).__name__}: {exc}"
                self._add_run(
                    {"kind": "file", "name": job.name, "started_at": started_at, "error": job.error}
                )
            return
        finally:
            play.join()  # 再生用の WAV を作り終えてから元のファイルを消す
            if remove:
                path.unlink(missing_ok=True)
        stats = pipeline.stats
        with self._lock:
            job.partial_text = ""
            job.partials = []
            job.partial_t0 = None
            job.partial_t1 = None
            job.segments = list(result.segments)
            job.run = {
                "kind": "file",
                "name": job.name,
                "started_at": started_at,
                "asr_device": pipeline.asr_device,
                "audio_seconds": round(result.audio_seconds, 2),
                "processing_seconds": round(result.processing_seconds, 2),
                "rtf": round(result.rtf, 3),
                "meets_realtime_budget": result.meets_realtime_budget,
                "stages": _stages(stats),
                "warnings": list(result.warnings),
                "stopped": bool(getattr(result, "stopped", False)),
                "num_speakers": 0,
                "total_audio_seconds": round(float(getattr(result, "total_audio_seconds", 0.0) or 0.0), 2),
                "segments": [segment.to_dict() for segment in result.segments],
                "turns": _turn_dicts(merge_speaker_turns(result.segments, self._turn_options)),
                "text": result.text,
            }
            _attach_identification(job.run, result.segments)
            job.run["latency"] = latency_summary(result.segments)
            rows = [dict(row) for row in job.run["segments"]]
            audio = self._playback.get("file")
        # Saved before the job is "done": until then no other run or saved
        # transcript can take its place, so the save belongs to this result.
        sid = self._session_create("file", job.name, rows, audio)
        with self._lock:
            job.state = "done"
            self._add_run(job.run)
            self._session_ids["file"] = sid
            if sid is not None:
                job.run["session_id"] = sid
            if job.run["segments"] != rows:  # corrected while it was being saved
                self._save_session_later("file")

    # --- 保存した文字起こし（sessions.py） --------------------------------------------

    def _session_create(self, kind: str, name: str, rows: list[dict], audio: Path | None) -> str | None:
        """Save a finished run (call without ``_lock``); its id, None when not saved."""
        store = self._sessions
        if store is None or not rows:
            return None
        try:
            return store.create(kind, name, rows, audio)
        except Exception as exc:  # noqa: BLE001 - 保存できなくても結果は画面にある
            self._event("session_error", f"文字起こしを保存できませんでした: {exc}", "benchmark")
            return None

    def _session_rows(self, kind: str) -> list[dict]:
        with self._lock:
            if kind == "file":
                job = self._file
                if job is None or job.run is None:
                    return []
                return [dict(r) for r in job.run.get("segments") or []]
            live = self._live
            if live is None:
                return []
            return [seg.to_dict() for seg in live.segments]

    def _detach_session(self, kind: str) -> None:
        """A new run replaces the shown result (call with ``_lock`` held): the
        pending save of the old one is written, later changes no longer go to it."""
        timer = self._session_timers.pop(kind, None)
        sid = self._session_ids.get(kind)
        self._session_ids[kind] = None
        if timer is not None and sid is not None:
            timer.cancel()
            rows = ([dict(r) for r in (self._file.run or {}).get("segments") or []]
                    if kind == "file" and self._file is not None
                    else [seg.to_dict() for seg in self._live.segments] if kind == "live" and self._live is not None
                    else [])
            if rows and self._sessions is not None:
                threading.Thread(target=self._sessions.update, args=(sid, rows), daemon=True).start()

    def _save_session_later(self, kind: str, delay: float = 0.8) -> None:
        """Save the shown result's lines a moment after a change (the engine's
        text events of an edit arrive just after it)."""
        if self._sessions is None or self._session_ids.get(kind) is None:
            return
        old = self._session_timers.pop(kind, None)
        if old is not None:
            old.cancel()
        timer = threading.Timer(delay, self._save_session_now, args=(kind,))
        timer.daemon = True
        self._session_timers[kind] = timer
        timer.start()

    def _save_session_now(self, kind: str) -> None:
        store, sid = self._sessions, self._session_ids.get(kind)
        if store is None or sid is None:
            return
        rows = self._session_rows(kind)
        if not rows:
            return
        try:
            store.update(sid, rows)
        except Exception as exc:  # noqa: BLE001
            logging.getLogger(__name__).info("session %s not saved: %s", sid, exc)

    def flush_sessions(self) -> None:
        """Write pending saves now (shutdown)."""
        for kind, timer in list(self._session_timers.items()):
            timer.cancel()
            self._save_session_now(kind)
        self._session_timers.clear()

    def sessions(self) -> dict[str, Any]:
        store = self._sessions
        if store is None:
            return {"available": False, "sessions": []}
        with self._lock:
            shown = dict(self._session_ids)
        return {"available": True, "sessions": store.list(), "shown": shown}

    def _reopened(self) -> _FileJob | None:
        job = self._file
        return job if job is not None and job.state == "done" and (job.run or {}).get("reopened") else None

    def open_session(self, sid: str) -> dict[str, Any]:
        """Show a saved transcript in the file tab again (edits and ▶ work)."""
        store = self._sessions
        if store is None:
            raise BusyError("文字起こしの保存は無効です（--no-user-settings）。")
        data = store.load(sid)
        segs = [_segment_from_saved(d) for d in data.get("segments") or []]
        play = None
        if data.get("audio_path"):
            try:  # the saved audio is sealed: ▶ plays a plain copy in the private temporary folder
                play = store.open_audio(sid, self._temp / "play-saved.wav")
            except OSError as exc:
                logging.getLogger(__name__).info("saved audio not opened: %s", exc)
        with self._lock:
            if self._file is not None and self._file.state == "running":
                raise BusyError("ファイルを処理中です。終わってから開いてください。")
            run: dict[str, Any] = {
                "kind": "file",
                "name": str(data.get("name") or sid),
                "started_at": f"saved:{sid}:{time.time():.3f}",
                "asr_device": "",
                "audio_seconds": float(data.get("audio_seconds") or 0.0),
                "processing_seconds": 0.0,
                "rtf": 0.0,
                "meets_realtime_budget": True,
                "stages": {},
                "warnings": [f"保存した文字起こしを開きました（{_saved_label(data)}）。"
                             + ("" if play else "音声は保存されていないため ▶ は使えません。")],
                "stopped": False,
                "num_speakers": 0,
                "total_audio_seconds": float(data.get("audio_seconds") or 0.0),
                "reopened": True,
                "session_id": sid,
                "session_kind": data.get("kind") or "file",
            }
            self._detach_session("file")
            job = _FileJob(name=run["name"], state="done")
            self._set_reopened_rows(job, run, segs)
            self._file = job
            self._playback["file"] = play
            self._session_ids["file"] = sid
        self._event("session_open", f"保存した文字起こしを開きました: {run['name']}", "benchmark")
        return {"ok": True, "id": sid}

    def _set_reopened_rows(self, job: _FileJob, run: dict[str, Any], segs: list[TranscriptSegment]) -> None:
        job.segments = list(segs)
        run["segments"] = [s.to_dict() for s in segs]
        run["turns"] = _turn_dicts(merge_speaker_turns(segs, self._turn_options))
        run["text"] = "".join(s.text for s in segs)
        _attach_identification(run, segs)
        job.run = run

    def delete_session(self, sid: str) -> dict[str, Any]:
        store = self._sessions
        if store is None:
            raise BusyError("文字起こしの保存は無効です。")
        with self._lock:
            for kind, cur in self._session_ids.items():
                if cur == sid:
                    self._session_ids[kind] = None
                    timer = self._session_timers.pop(kind, None)
                    if timer is not None:
                        timer.cancel()
            job = self._reopened()
            if job is not None and (job.run or {}).get("session_id") == sid:
                self._playback["file"] = None  # the audio goes with it
        store.delete(sid)
        self._event("session_delete", "保存した文字起こしを削除しました", "benchmark")
        return {"ok": True}

    def _reopened_feedback(self, method: str, *args: Any) -> dict[str, Any]:
        """Text and speaker corrections on a saved transcript opened again."""
        with self._lock:
            job = self._reopened()
            if job is None:
                raise BusyError("開き直した文字起こしがありません。")
            segs = [replace(s) for s in job.segments]

            def best(t0: float, t1: float) -> TranscriptSegment | None:
                hit, hit_ov = None, 0.0
                for seg in segs:
                    a = seg.speech_t0 if seg.speech_t0 is not None else seg.start
                    b = seg.speech_t1 if seg.speech_t1 is not None else seg.end
                    ov = min(float(t1), float(b)) - max(float(t0), float(a))
                    if ov > hit_ov:
                        hit, hit_ov = seg, ov
                return hit

            def ids(seg: TranscriptSegment) -> set[str]:
                return {x for x in (seg.engine_speaker, seg.speaker) if x}

            if method == "edit_final":
                t0, t1, text = float(args[0]), float(args[1]), str(args[2]).strip()
                seg = best(t0, t1)
                if seg is None:
                    raise ValueError("直す行が見つかりません。")
                if seg.raw_text is None:
                    seg.raw_text = seg.text
                seg.text, seg.edited, seg.suggestions, seg.choices = text, True, [], []
            elif method == "rename_speaker":
                eid, name = str(args[0]), str(args[1])
                for seg in segs:
                    if eid in ids(seg):
                        seg.speaker_name = name or None
                        seg.speaker = name or seg.engine_speaker or seg.speaker
                        seg.speaker_by = "user"
            elif method == "merge_speakers":
                src, into = str(args[0]), str(args[1])
                target = next((s for s in segs if into in ids(s)), None)
                for seg in segs:
                    if src in ids(seg):
                        seg.engine_speaker = into
                        seg.speaker = (target.speaker if target is not None else into)
                        seg.speaker_name = None if target is None else target.speaker_name
                        seg.speaker_by = "user"
            elif method == "move_segment":
                seg = best(float(args[0]), float(args[1]))
                if seg is None:
                    raise ValueError("移す行が見つかりません。")
                into = args[2]
                if not into:
                    used = {x for s in segs for x in ids(s)}
                    n = 0
                    while f"spk_{n}" in used:
                        n += 1
                    into = f"spk_{n}"
                target = next((s for s in segs if into in ids(s) and s is not seg), None)
                seg.engine_speaker = str(into)
                seg.speaker = target.speaker if target is not None else str(into)
                seg.speaker_name = None if target is None else target.speaker_name
                seg.speaker_by = "user"
            elif method == "choose_homophone":
                # the saved choice: its place in the text when the run was saved
                cid, text = int(args[0]), str(args[1])
                seg = next((s for s in segs for c in (s.choices or []) if int(c.get("id", -1)) == cid), None)
                if seg is None:
                    raise ValueError("選択肢が見つかりません。")
                c = next(c for c in seg.choices if int(c.get("id", -1)) == cid)
                at, ln = int(c.get("at", 0)), int(c.get("len", 0))
                if seg.raw_text is None:
                    seg.raw_text = seg.text
                if seg.text[at:at + ln] == str(c.get("current", seg.text[at:at + ln])):
                    seg.text = seg.text[:at] + text + seg.text[at + ln:]
                    shift = len(text) - ln
                    rest = []
                    for o in seg.choices:
                        if o is c:
                            continue
                        o = dict(o)
                        if int(o.get("at", 0)) > at:
                            o["at"] = int(o.get("at", 0)) + shift
                        rest.append(o)
                    seg.choices = rest
                else:
                    seg.choices = [o for o in seg.choices if o is not c]
                seg.edited = True
            else:
                raise BusyError("開き直した文字起こしでは、この操作はできません（文の修正と話者の名前・移動・統合ができます）。")
            self._set_reopened_rows(job, job.run or {}, segs)
            payload = self._file_voiceprint_payload(dict(job.run or {}))
        return {"reopened": True, "added": [], "file": payload}

    # --- 確定文の再生（▶） ---------------------------------------------------------

    def _prepare_file_playback(self, path: Path) -> None:
        """ファイルを 16 kHz・16 bit の WAV にして一時フォルダに置く（文字起こしと並行）。"""
        with self._lock:
            self._playback["file"] = None
        dest = self._temp / "play-file.wav"
        try:
            pcm = _load_16k(path)
            write_wav(dest, pcm)
        except Exception as exc:  # noqa: BLE001 - 再生できないだけ
            logging.getLogger(__name__).info("playback audio not prepared: %s", exc)
            return
        with self._lock:
            self._playback["file"] = dest

    def audio_clip(self, source: str, t0: float, t1: float, channel: int | None = None) -> bytes:
        """``[t0, t1]`` 秒の音声（WAV、16 kHz モノラル）。``channel`` は話者ごとのマイクの番号。"""
        if source not in ("file", "live"):
            raise ValueError("source は file か live です。")
        if not (math.isfinite(t0) and math.isfinite(t1)) or t1 <= t0 or t0 < 0:
            raise ValueError("再生する区間が正しくありません。")
        if t1 - t0 > 600:
            raise ValueError("再生は 10 分までです。")
        with self._lock:
            path = self._playback.get(source)
        if path is None or not Path(path).is_file():
            raise BusyError("この結果の音声はありません（ファイルは読み込み中か、リアルタイムは開始前です）。")
        return wav_clip(Path(path), t0, t1, channel)

    def _running_file(self) -> _FileJob:
        job = self._file
        if job is None or job.state != "running":
            raise BusyError("ファイルを文字起こししていません。")
        if not job.controllable:
            raise BusyError("このエンジンはファイル処理の中断・停止に対応していません。")
        return job

    def pause_file(self) -> None:
        """ファイル処理を一時停止する（再開すると続きから）。"""
        with self._lock:
            self._running_file().control.pause()

    def resume_file(self) -> None:
        with self._lock:
            self._running_file().control.resume()

    def stop_file(self) -> None:
        """ここまでで止める（処理した部分の結果を残す）。"""
        with self._lock:
            self._running_file().control.stop()

    def cancel_file(self) -> None:
        """取り消す（結果を残さない）。"""
        with self._lock:
            self._running_file().control.cancel()

    def relabel_file(self, num_speakers: int = 0) -> dict[str, Any]:
        """直前のファイル結果の話者を、声の特徴で振り直す（num_speakers 人。0 = 自動）。"""
        n = int(num_speakers or 0)
        if n < 0 or n > 64:
            raise ValueError("話者数は 0（自動）〜 64 で指定してください。")
        with self._lock:
            job = self._file
            if job is None or job.state != "done" or job.run is None:
                raise BusyError("振り直せるファイルの結果がありません。")
            self._refuse_if_transcribing()
            pipeline = self._ready_pipeline()
            relabel = getattr(pipeline, "relabel_file", None)
            if not callable(relabel):
                raise BusyError("このエンジンは話者の振り直しに対応していません。")
            try:
                segments = relabel(n)
            except RuntimeError as exc:
                raise BusyError(str(exc)) from exc
            job.segments = list(segments)
            run = job.run
            run["segments"] = [segment.to_dict() for segment in segments]
            run["turns"] = _turn_dicts(merge_speaker_turns(segments, self._turn_options))
            run["text"] = "".join(s.text for s in segments)
            run["num_speakers"] = n
            _attach_identification(run, segments)
            self._event(
                "file_relabel",
                f"話者を振り直しました（{'自動' if n == 0 else f'{n} 人指定'} → {run['speakers']} 人）",
                "benchmark",
            )
            return dict(run)

    def _voiceprint_from_pipeline(self, *, read_engine: bool = True) -> dict[str, Any]:
        """Voiceprint panel. ``read_engine`` false skips the calls that take
        the finalizer's lock (profile list and label suggestions)."""
        pipeline = self._pipeline
        fn = getattr(pipeline, "voiceprint_state", None)
        if not callable(fn):
            return {
                "enabled": bool(self._voiceprint),
                "available": False,
                "profiles": [],
                "suggestions": [],
            }
        try:
            params = inspect.signature(fn).parameters
            kwargs: dict[str, Any] = {}
            # The poll never asks the engine for suggestions: those take the
            # finalizer lock. They are composed from the rows already shown.
            if "read_engine" in params:
                kwargs["read_engine"] = read_engine
            if "suggest" in params:
                kwargs["suggest"] = False
            return fn(**kwargs) if kwargs else fn()
        except Exception as exc:  # noqa: BLE001 — UI still polls
            return {
                "enabled": bool(self._voiceprint),
                "available": False,
                "reason": str(exc),
                "profiles": [],
                "suggestions": [],
            }

    def _refresh_file_from_pipeline(
        self, pipeline: RealtimePipeline
    ) -> dict[str, Any] | None:
        shown = getattr(pipeline, "file_segments", None)
        if not callable(shown):
            return None
        segs = shown()
        if segs is None:
            return None
        job = self._file
        if job is None or (job.run or {}).get("reopened"):
            return None  # a saved transcript opened again: not the engine's file
        job.segments = list(segs)
        payload: dict[str, Any] = {
            "segments": [segment.to_dict() for segment in segs],
            "turns": _turn_dicts(
                merge_speaker_turns(segs, self._turn_options)
            ),
        }
        _attach_identification(payload, segs)
        run = job.run
        if run is not None:
            run["segments"] = payload["segments"]
            run["turns"] = payload["turns"]
            _attach_identification(run, segs)
            return dict(run)
        return payload

    def _file_voiceprint_payload(
        self, run: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "speakers": run.get("speakers"),
            "identified_segments": run.get("identified_segments"),
            "identified_speakers": run.get("identified_speakers"),
            "segments": run.get("segments"),
            "turns": run.get("turns"),
        }

    def label_speaker(
        self,
        t0: float,
        t1: float,
        speaker_id: str,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Name the piece overlapping ``[t0, t1]`` (Phase 20 voiceprint)."""
        sid = str(speaker_id or "").strip()
        if not sid:
            raise ValueError("話者の名前を入れてください。")
        with self._lock:
            pipeline = self._ready_pipeline()
            label = getattr(pipeline, "label_speaker", None)
            if not callable(label):
                raise BusyError("声紋の登録に対応していません。")
        try:
            result = label(t0, t1, sid, display_name)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        with self._lock:
            run = self._refresh_file_from_pipeline(pipeline)
            if run is not None:
                result["file"] = self._file_voiceprint_payload(run)
            self._event("voiceprint_label", f"声紋を登録しました（{sid}）", "benchmark")
        return result

    # ---- realtime feedback (docs/REALTIME_FEEDBACK.md) -------------------
    def _feedback(self, method: str, *args: Any, target: str | None = None) -> dict[str, Any]:
        """Speaker / hotword corrections on the C++ engine: any time, also while
        a live session or a file runs (the engine serializes them). A saved
        transcript opened again (``target`` "file") is changed here: the
        engine no longer knows its lines."""
        if target == "file" and self._reopened() is not None:
            result = self._reopened_feedback(method, *args)
            self._save_session_later("file")
            return result
        try:
            return self._feedback_engine(method, *args)
        finally:
            if method != "set_hotwords":
                self._save_session_later("file")
                self._save_session_later("live")

    def _feedback_engine(self, method: str, *args: Any) -> dict[str, Any]:
        with self._lock:
            pipeline = self._ready_pipeline()
            fn = getattr(pipeline, method, None)
            if not callable(fn):
                raise BusyError("この操作に対応していないエンジンです。")
        try:
            result = fn(*args)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        if method != "set_hotwords":
            with self._lock:
                run = self._refresh_file_from_pipeline(pipeline)
                if run is not None:
                    result["file"] = self._file_voiceprint_payload(run)
        return result

    def speakers(self) -> dict[str, Any]:
        pipeline = self._pipeline
        fn = getattr(pipeline, "speakers", None) if pipeline is not None and pipeline.ready else None
        return {"speakers": fn() if callable(fn) else []}

    def rename_speaker(self, engine_id: str, name: str, target: str | None = None) -> dict[str, Any]:
        if not engine_id:
            raise ValueError("話者を選んでください。")
        return self._feedback("rename_speaker", engine_id, name.strip(), target=target)

    def merge_speakers(self, from_id: str, into_id: str, target: str | None = None) -> dict[str, Any]:
        if not from_id or not into_id or from_id == into_id:
            raise ValueError("まとめる 2 人を選んでください。")
        return self._feedback("merge_speakers", from_id, into_id, target=target)

    def move_segment(self, t0: float, t1: float, into_id: str | None, target: str | None = None) -> dict[str, Any]:
        return self._feedback("move_segment", t0, t1, into_id or None, target=target)

    def speaker_requests(self) -> dict[str, Any]:
        """「話者を聞いて決める」: the engine's next question (none when off)."""
        pipeline = self._pipeline
        fn = getattr(pipeline, "label_requests", None) if pipeline is not None and pipeline.ready else None
        on = bool((getattr(pipeline, "text_options", None) or self._text_options or {}).get("speaker_ask"))
        return {"on": on, "requests": fn(1) if callable(fn) and on else []}

    def answer_speaker(self, t0: float, t1: float, into_id: str | None, name: str = "") -> dict[str, Any]:
        if not into_id and not name.strip():
            raise ValueError("新しい人の名前を入れてください。")
        return self._feedback("answer_speaker", t0, t1, into_id or None, name)

    def edit_final(self, t0: float, t1: float, text: str, learn: bool = True,
                   target: str | None = None) -> dict[str, Any]:
        if not str(text or "").strip():
            raise ValueError("空の文にはできません。")
        if len(text) > 2000:
            raise ValueError("文が長すぎます。")
        result = self._feedback("edit_final", t0, t1, text, learn, target=target)
        if learn and not result.get("reopened"):
            self._save_hotwords(self._pipeline)
        return result

    def choose_homophone(self, choice_id: int, text: str, target: str | None = None) -> dict[str, Any]:
        if not str(text or "").strip():
            raise ValueError("空の表記は選べません。")
        if len(str(text)) > 64:
            raise ValueError("表記が長すぎます。")
        return self._feedback("choose_homophone", int(choice_id), str(text), target=target)

    def reopened_target(self, target: str | None) -> bool:
        """The file tab shows a saved transcript opened again: its lines are not
        the engine's (voiceprint / relabel / question operations do not apply)."""
        return target == "file" and self._reopened() is not None

    def hotwords(self) -> dict[str, Any]:
        pipeline = self._pipeline
        fn = getattr(pipeline, "hotwords", None) if pipeline is not None and pipeline.ready else None
        return fn() if callable(fn) else {"available": False}

    def set_hotwords(self, terms: list[str]) -> dict[str, Any]:
        if len(terms) > 500:
            raise ValueError("用語は 500 個までにしてください。")
        result = self._feedback("set_hotwords", [str(t)[:64] for t in terms])
        self._save_hotwords(self._pipeline)
        return result

    def reject_speaker(
        self, t0: float, t1: float, speaker_id: str
    ) -> dict[str, Any]:
        """This piece is not ``speaker_id``."""
        with self._lock:
            pipeline = self._ready_pipeline()
            reject = getattr(pipeline, "reject_speaker", None)
            if not callable(reject):
                raise BusyError("声紋の訂正に対応していません。")
        try:
            result = reject(t0, t1, speaker_id)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        with self._lock:
            run = self._refresh_file_from_pipeline(pipeline)
            if run is not None:
                result["file"] = self._file_voiceprint_payload(run)
        return result

    def unlabel_speaker(self, t0: float, t1: float) -> dict[str, Any]:
        """Drop the user name on the piece overlapping ``[t0, t1]``."""
        with self._lock:
            pipeline = self._ready_pipeline()
            unlabel = getattr(pipeline, "unlabel_speaker", None)
            if not callable(unlabel):
                raise BusyError("声紋の取り消しに対応していません。")
        try:
            result = unlabel(t0, t1)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        with self._lock:
            run = self._refresh_file_from_pipeline(pipeline)
            if run is not None:
                result["file"] = self._file_voiceprint_payload(run)
        return result

    def delete_voiceprint(self, speaker_id: str) -> dict[str, Any]:
        """登録した声紋を 1 人分だけ抹消する（DB ファイルからもすぐ消す）。"""
        with self._lock:
            pipeline = self._ready_pipeline()
            delete = getattr(pipeline, "delete_voiceprint", None)
            if not callable(delete):
                raise BusyError("声紋の削除に対応していません。")
        try:
            result = delete(speaker_id)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        self._event("voiceprint_delete", f"声紋を抹消しました（{speaker_id}）", "benchmark")
        return result

    def save_voiceprints(self) -> dict[str, Any]:
        """Persist enrolled voiceprints to disk."""
        with self._lock:
            pipeline = self._ready_pipeline()
            save = getattr(pipeline, "save_voiceprints", None)
            if not callable(save):
                raise BusyError("声紋の保存に対応していません。")
        try:
            return save()
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc

    def enroll_file(
        self,
        path: Path,
        speaker_id: str,
        display_name: str | None = None,
        *,
        remove: bool = False,
    ) -> dict[str, Any]:
        """Pre-enroll from an audio file (allowed during file / live ASR)."""
        sid = str(speaker_id or "").strip()
        if not sid:
            raise ValueError("話者の名前を入れてください。")
        with self._lock:
            pipeline = self._ready_pipeline()
            enroll = getattr(pipeline, "enroll_file", None)
            if not callable(enroll):
                raise BusyError("声紋の事前登録に対応していません。")
        try:
            result = enroll(path, sid, display_name or sid)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        finally:
            if remove:
                path.unlink(missing_ok=True)
        self._event(
            "voiceprint_enroll",
            f"声紋を事前登録しました（{sid}）",
            "benchmark",
        )
        return result

    def enroll_from_mic(
        self,
        speaker_id: str,
        *,
        seconds: float = ENROLL_SECONDS,
        device: int | str | None = None,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        """Record ``seconds`` of mic audio and pre-enroll that speaker."""
        sid = str(speaker_id or "").strip()
        if not sid:
            raise ValueError("話者の名前を入れてください。")
        sec = float(seconds)
        if sec < 0.5:
            raise ValueError("登録時間は 0.5 秒以上にしてください。")
        self.stop_mictest()
        with self._lock:
            if self._live is not None and self._live.state in (
                "running",
                "stopping",
            ):
                raise BusyError(
                    "リアルタイムの最中はマイク登録できません。"
                )
            pipeline = self._ready_pipeline()
            enroll = getattr(pipeline, "enroll_speaker", None)
            if not callable(enroll):
                raise BusyError("声紋の事前登録に対応していません。")
            stream = self._stream_factory(device)
        import numpy as np

        chunks: list[Any] = []
        stream.__enter__()
        try:
            stop = threading.Event()
            deadline = time.monotonic() + sec
            for frame in stream.frames(stop):
                chunks.append(
                    np.asarray(frame, dtype=np.float32).reshape(-1)
                )
                if time.monotonic() >= deadline:
                    stop.set()
                    break
        finally:
            try:
                stream.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                _log.warning("マイクを閉じられない: %r", exc)
        if not chunks:
            raise BusyError("マイクから音声を取れませんでした。")
        pcm = np.concatenate(chunks)
        try:
            result = enroll(pcm, sid, display_name or sid)
        except RuntimeError as exc:
            raise BusyError(str(exc)) from exc
        self._event(
            "voiceprint_enroll",
            f"マイクから声紋を事前登録しました（{sid}）",
            "benchmark",
        )
        return result

    # --- リアルタイム --------------------------------------------------------------

    def start_live(self, device: int | str | None = None, *, record: bool = False) -> None:
        # マイクテストは同じマイクを開いているので、先に止める。
        self.stop_mictest()
        with self._lock:
            self._refuse_if_transcribing()
            pipeline = self._ready_pipeline()
            record_dir: Path | None = None
            if record:
                stamp = time.strftime("%Y%m%d-%H%M%S")
                record_dir = self._temp / f"live-{stamp}-{len(self._runs)}"
                record_dir.mkdir()
            holder: dict[str, _Live] = {}
            stream = None if self._live_stream_factory is None else self._live_stream_factory(device)
            # Clear file-job StageTimes before the capture thread starts so a
            # quick stop cannot publish stale RTF>1 from the previous file.
            prepare = getattr(pipeline, "prepare_live", None)
            if callable(prepare):
                prepare()
            channels = 1
            pick = getattr(pipeline, "live_channels", None)
            if callable(pick) and stream is None:
                try:
                    from whisper_diarization_suite.audio.capture import list_input_devices

                    devs = list_input_devices()
                    dev = next((d for d in devs if device is not None and (d.get("index") == device or d.get("name") == device)),
                               next((d for d in devs if d.get("is_default")), None))
                    channels = pick(int((dev or {}).get("channels", 1)))
                except Exception:  # noqa: BLE001 — no device list: one channel as before
                    channels = 1
            transcriber = LiveTranscriber(
                pipeline,
                device=device,
                channels=channels,
                # 確定文の ▶ 再生用に、録音しないときも一時フォルダに残す（終了時に消す）
                record_path=self._temp / "play-live.wav" if record_dir is None else record_dir / "mic.wav",
                journal_path=None if record_dir is None else record_dir / "mic.jsonl",
                on_segment=lambda segment: self._live_segment(holder, segment),
                on_capture_lost=lambda reason: self._event("capture_lost", reason, "capture"),
                on_record_failed=lambda reason: self._event("record_failed", reason + "（文字起こしは続けます）", "benchmark"),
                record_min_free_mb=500.0,
                on_capture_restored=lambda name: self._event("capture_restored", name, "capture"),
                on_capture_end=lambda: self._event(
                    "capture_end", "マイクが止まりました。停止して結果を確定してください。", "capture"
                ),
                stream=stream,
            )
            transcriber.start()  # 開けなければ CaptureError（HTTP で 400 にする）
            live = _Live(transcriber, device, _now(), record_dir=record_dir)
            self._detach_session("live")
            self._playback["live"] = self._temp / "play-live.wav" if record_dir is None else record_dir / "mic.wav"
            holder["live"] = live
            self._live = live
            self._last_seen = time.monotonic()
        threading.Thread(target=self._sample_live, args=(live,), name="wds-bench-live", daemon=True).start()

    def _live_segment(self, holder: dict[str, _Live], segment: TranscriptSegment) -> None:
        with self._lock:
            live = holder.get("live")
            if live is not None:
                live.segments.append(segment)

    def _sample_live(self, live: _Live) -> None:
        pipeline = self._pipeline
        while live.state == "running" and not self._closed.is_set():
            self._sample(live, pipeline)
            time.sleep(SAMPLE_SECONDS)

    def _sample(self, live: _Live, pipeline: RealtimePipeline | None) -> None:
        try:
            status = live.transcriber.status()
        except Exception:  # noqa: BLE001 - 止めた直後など
            return
        lag = 0.0 if pipeline is None else float(pipeline.realtime_lag_seconds)
        shedding = 0 if pipeline is None else int(pipeline.shedding_level)
        with self._lock:
            live.max_lag = max(live.max_lag, lag)
            live.max_backlog = max(live.max_backlog, status.backlog_seconds)
            live.max_shedding = max(live.max_shedding, shedding)
            if status.asr_device not in live.devices:
                live.devices.append(status.asr_device)
            _append_timeline(
                live.timeline,
                {
                    "t": round(time.monotonic() - live.started, 1),
                    "lag": round(lag, 2),
                    "backlog": round(status.backlog_seconds, 2),
                    "shedding": shedding,
                },
            )

    def pause_live(self) -> None:
        self._running_live().transcriber.pause()

    def resume_live(self) -> None:
        self._running_live().transcriber.resume()

    def stop_live(self) -> None:
        """取り込みを止め、溜まった音声を別スレッドで処理し切る（すぐ戻る）。"""
        with self._lock:
            live = self._running_live()
            live.state = "stopping"
            if live.ended is None:
                live.ended = time.monotonic()
            live.finisher = threading.Thread(
                target=self._finish_live, args=(live,), name="wds-bench-stop", daemon=True
            )
        live.finisher.start()

    def _running_live(self) -> _Live:
        live = self._live
        if live is None or live.state != "running":
            raise BusyError("リアルタイム文字起こしは動いていません。")
        return live

    def _finish_live(self, live: _Live) -> None:
        pipeline = self._pipeline
        error: str | None = None
        try:
            live.transcriber.stop()
        except Exception as exc:  # noqa: BLE001 - 途中までの区間と記録は残す
            error = f"{type(exc).__name__}: {exc}"
        # Safety net: EngineHost.prepare_live may run before the capture
        # thread; if that thread dies before LiveTranscriber.finalize, restore
        # file-path emit_partials here so the next file job still streams UI.
        if pipeline is not None:
            finalize = getattr(pipeline, "finalize_live_stats", None)
            if callable(finalize):
                try:
                    finalize()
                except Exception:  # noqa: BLE001 - 結果確定を優先
                    pass
        result: TranscriptResult | None
        try:
            result = live.transcriber.result()
        except Exception:  # noqa: BLE001
            result = None
        stats = None if pipeline is None else pipeline.stats
        with self._lock:
            rows = [segment.to_dict() for segment in live.segments]
            audio = self._playback.get("live")
        # saved before the run counts as stopped, as in _run_file
        sid = self._session_create("live", "リアルタイム " + time.strftime("%Y-%m-%d %H:%M"), rows, audio)
        with self._lock:
            if live.ended is None:
                live.ended = time.monotonic()
            live.state, live.error = ("failed" if error else "done"), error
            self._session_ids["live"] = sid
            heard = live.transcriber.heard_seconds
            compute_rtf = None if stats is None else round(stats.rtf, 3)
            dropped = 0.0 if pipeline is None else round(pipeline.dropped_audio_seconds, 2)
            verdict = live_verdict(
                compute_rtf=compute_rtf,
                max_lag=live.max_lag,
                max_shedding=live.max_shedding,
                dropped_seconds=dropped,
            )
            self._add_run(
                {
                    "kind": "live",
                    "started_at": live.started_at,
                    "device": live.device,
                    "heard_seconds": round(heard, 2),
                    "paused_seconds": round(live.transcriber.paused_seconds, 2),
                    "asr_devices": list(live.devices),
                    "compute_rtf": compute_rtf,
                    "max_lag_seconds": round(live.max_lag, 2),
                    "max_backlog_seconds": round(live.max_backlog, 2),
                    "max_shedding_level": live.max_shedding,
                    "dropped_seconds": dropped,
                    "verdict": verdict,
                    "stages": None if stats is None else _stages(stats),
                    "timeline": list(live.timeline),
                    "warnings": [] if result is None else list(result.warnings),
                    "error": error,
                    "segments": [segment.to_dict() for segment in live.segments],
                    "turns": _turn_dicts(merge_speaker_turns(live.segments, self._turn_options)),
                    "text": "" if result is None else result.text,
                }
            )
            _attach_identification(self._runs[-1], live.segments)
            # 正文 / corrections of the last finals come from the text worker
            # after the stop: save them too (nothing when the run was not saved)
            self._save_session_later("live", delay=5.0)

    def live_state(self, since: int = 0, turn_since: int = 0) -> dict[str, Any]:
        """画面の問い合わせ（区間は ``since`` 番目から、発話は ``turn_since`` 番目から後だけ）。

        同じ話者が続く区間をまとめた発話は、最後の 1 つだけが伸びる。``turns_stable``
        はもう変わらない発話の数で、画面は次の問い合わせでそこから後を受け取り直す。
        """
        self.touch()
        with self._lock:
            live = self._live
            mictest = self._mictest
        level = None
        if mictest is not None:
            level = mictest.meter.level().to_dict()
        if live is None:
            return {"state": "idle", "level": level, "mictest": _mictest_state(mictest)}
        transcriber = live.transcriber
        pipeline = self._pipeline
        with self._lock:
            segments = [segment.to_dict() for segment in live.segments[max(0, since):]]
            total = len(live.segments)
            confirmed = list(live.segments)
            options = self._turn_options
            running = live.state in ("running", "stopping")
            ended_at = live.ended
            started_at = live.started
        status = None
        try:
            status = asdict(transcriber.status())
        except Exception:  # noqa: BLE001 - 閉じた後
            status = None
        if level is None and live.state == "running":
            level = transcriber.input_level.to_dict()
        channel_levels = []
        try:
            channel_levels = [lv.to_dict() for lv in transcriber.channel_levels]
        except Exception:  # noqa: BLE001
            channel_levels = []
        input_status = None
        st = getattr(transcriber, "_pipeline", None)
        if st is not None and hasattr(st, "input_status") and channel_levels:
            try:
                input_status = st.input_status()
            except Exception:  # noqa: BLE001
                input_status = None
        # 発話は確定した区間から毎回作り直す（まとめ方を途中で変えても揃う）。
        # 録音中は、まだ伸びうる発話から後を「未確定」として送り直す。
        turns, stable = _live_turns(confirmed, options, running=running)
        counts = identification_counts(confirmed)
        partials: list = []
        if pipeline is not None and live.state in ("running", "stopping"):
            fn = getattr(pipeline, "live_partials", None)
            if callable(fn):
                partials = list(fn())
            elif callable(getattr(pipeline, "live_partial", None)):
                one = pipeline.live_partial()
                partials = [one] if one else []
        return {
            "state": live.state,
            "error": live.error,
            "channel_levels": channel_levels,
            "input_status": input_status,
            "speakers": counts["speakers"],
            "identified_segments": counts["identified_segments"],
            "identified_speakers": counts["identified_speakers"],
            "elapsed_seconds": round(
                (ended_at if ended_at is not None else time.monotonic())
                - started_at,
                1,
            ),
            "heard_seconds": round(transcriber.heard_seconds, 1),
            "paused": transcriber.paused,
            "capturing": transcriber.capturing,
            "device": transcriber.describe(),
            "segments": segments,
            "next": total,
            "latency": latency_summary(confirmed),
            "turns": _turn_dicts(turns[max(0, turn_since):]),
            "turns_total": len(turns),
            "turns_stable": stable,
            "status": status,
            # Bumped when shown segments got corrected speaker labels: the
            # screen then fetches the transcript again from the start.
            "relabel_rev": 0 if pipeline is None else int(getattr(pipeline, "relabel_rev", 0) or 0),
            "lag_seconds": None if pipeline is None else round(pipeline.realtime_lag_seconds, 1),
            # the text still being heard: one provisional line per utterance
            # (shown at the newest end, each replaced by its final)
            "partials": partials,
            "partial": partials[-1] if partials else None,
            "shedding_level": None if pipeline is None else pipeline.shedding_level,
            "max_lag_seconds": round(live.max_lag, 1),
            "level": level,
            "mictest": _mictest_state(mictest),
            "recording": self.recording_files(),
        }

    def recording_files(self) -> dict[str, str]:
        """直近のリアルタイムで残した録音とジャーナル（名前 → パス）。"""
        live = self._live
        if live is None or live.record_dir is None or live.state not in ("done", "failed"):
            return {}
        return {
            path.name: str(path)
            for path in sorted(live.record_dir.iterdir())
            if path.is_file() and path.suffix in (".wav", ".jsonl")
        }

    # --- マイクテスト --------------------------------------------------------------

    def start_mictest(self, device: int | str | None = None) -> None:
        """文字起こしせずにマイクを開き、入力レベルだけを見る。"""
        with self._lock:
            if self._live is not None and self._live.state in ("running", "stopping"):
                raise BusyError("リアルタイム文字起こしの最中はマイクテストできません。")
            if self._mictest is not None:
                raise BusyError("マイクテストは動いています。")
            stream = self._stream_factory(device)
            stream.__enter__()  # 開けなければ CaptureError
            test = _MicTest(device, LevelMeter(self._sample_rate))
            thread = threading.Thread(
                target=self._run_mictest, args=(stream, test), name="wds-bench-mictest", daemon=True
            )
            test.thread = thread
            self._mictest = test
            self._last_seen = time.monotonic()
        thread.start()

    def _run_mictest(self, stream: CaptureStream, test: _MicTest) -> None:
        try:
            for frame in stream.frames(test.stop):
                test.meter.update(frame)
                if test.stop.is_set():
                    break
        except Exception as exc:  # noqa: BLE001 - 画面に出す
            test.error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                stream.__exit__(None, None, None)
            except Exception as exc:  # noqa: BLE001
                _log.warning("マイクを閉じられない: %r", exc)

    def stop_mictest(self) -> None:
        with self._lock:
            test, self._mictest = self._mictest, None
        if test is None:
            return
        test.stop.set()
        if test.thread is not None:
            test.thread.join(5.0)

    # --- 状態・警告・レポート -----------------------------------------------------------

    # --- 発話のまとめ方 ------------------------------------------------------------

    @property
    def turn_options(self) -> TurnOptions:
        with self._lock:
            return self._turn_options

    def set_turn_options(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """発話のまとめ方を変える（送られた項目だけ。不正なら ValueError）。

        元の区間は変えないので、記録済みの結果（ファイル・止めたリアルタイム）の
        発話も新しいまとめ方で作り直す。録音中の発話は次の問い合わせから変わる。
        """
        with self._lock:
            options = _turn_options(self._turn_options, values)
            self._turn_options = options
            self._save_settings(turn_options={k: v for k, v in asdict(options).items()
                                              if k in _TURN_NUMBERS or k in _TURN_FLAGS},
                                turn_options_rev=TURN_OPTIONS_REV)
            for run in self._runs:
                if "segments" in run:
                    segments = [TranscriptSegment.from_dict(item) for item in run["segments"]]
                    run["turns"] = _turn_dicts(merge_speaker_turns(segments, options))
            return asdict(options)

    def _add_run(self, run: dict[str, Any]) -> None:
        """実行履歴に足す（ロック内）。MAX_FULL_RUNS より古い分は本文を外して要約だけにする。"""
        self._runs.append(run)
        for old in self._runs[:-MAX_FULL_RUNS]:
            if any(key in old for key in _RUN_BULK_KEYS):
                for key in _RUN_BULK_KEYS:
                    old.pop(key, None)
                old["trimmed"] = True

    def touch(self) -> None:
        self._last_seen = time.monotonic()

    def last_seen(self) -> float:
        """``time.monotonic()`` of the page's last request."""
        return self._last_seen

    def page_closed(self) -> None:
        """The page's window closed (/api/bye). Not a request of a live page."""
        self._closed_at = time.monotonic()
        self._last_seen = min(self._last_seen, self._closed_at - 1e-3)

    def page_reopened(self) -> None:
        self._closed_at = None

    def closed_at(self) -> float | None:
        return getattr(self, "_closed_at", None)

    def busy(self) -> bool:
        """A file or a live session is being transcribed."""
        file_run = self._file is not None and self._file.state == "running"
        live_run = self._live is not None and self._live.state in ("running", "stopping")
        return file_run or live_run

    def state(self, have: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        """``have`` = the page's copy of the file transcript ({"job", "segments",
        "turns"} versions): the transcript then comes as changes since them
        (``file.transcript``), not in full."""
        self.touch()
        with self._lock:
            pipeline = self._pipeline
            loading = self._switching or (self._loading is not None and not self._loading.done())
            file_job = self._file
            live = self._live
            busy = None
            if file_job is not None and file_job.state == "running":
                busy = "file"
            elif live is not None and live.state in ("running", "stopping"):
                busy = "live"
            elif self._mictest is not None:
                busy = "mictest"
            payload = {
                "engine": {
                    "requested_device": self._device,
                    "asr_device": None if pipeline is None else pipeline.asr_device,
                    "loading": loading,
                    "ready": pipeline is not None and pipeline.ready and not loading,
                    "load_elapsed": round(time.monotonic() - self._load_started, 1) if loading else None,
                    "load_seconds": None if self._load_seconds is None else round(self._load_seconds, 2),
                    "breakdown": {key: round(value, 2) for key, value in self._warmup_breakdown.items()},
                    "error": self._load_error,
                    "diarization": self._diarization,
                    "diarization_switchable": self.diarization_switchable,
                    "voiceprint": self._voiceprint,
                    "voiceprint_switchable": self.voiceprint_switchable,
                    "der_profile": self._der_profile,
                    "der_profile_switchable": self.der_profile_switchable,
                    "text_options_switchable": self.text_options_switchable,
                    "text_options": None if pipeline is None else dict(getattr(pipeline, "text_options", {}) or {}),
                    "textproc": None if pipeline is None else dict(getattr(pipeline, "textproc_info", {}) or {}),
                    "engine_kind": None
                    if pipeline is None
                    else getattr(pipeline, "engine_kind", None),
                },
                "busy": busy,
                "file": None if file_job is None else self._file_state(file_job, have),
                "events": list(self._events[-50:]),
                "loads": [dict(load) for load in self._loads],
                "runs": [_run_summary(run) for run in self._runs],
                "turn_options": asdict(self._turn_options),
                "turn_defaults": asdict(TurnOptions()),
            }
            if busy == "live" and live is not None:
                shown_rows: Sequence[Any] = _snapshot_rows(live.segments)
            elif file_job is not None:
                shown_rows = _snapshot_rows(file_job.segments)
            elif live is not None:
                shown_rows = _snapshot_rows(live.segments)
            else:
                shown_rows = []
            transcribing = busy in ("file", "live")
            cached_profiles = [dict(row) for row in self._voiceprint_profiles]
        # Native voiceprint (WorkLock) must not run while holding ``_lock``:
        # a file/live callback takes ``_lock`` from the C++ worker, and that
        # worker already holds WorkLock — the two waits deadlock, hanging
        # transcription and making 終了 / Ctrl+C unusable.
        # While a run is in progress the finalizer holds that lock for the
        # whole utterance, so the poll must not read profiles or suggestions
        # from the engine either. Suggestions are composed from the rows
        # already copied above; profiles stay at the last idle read.
        vp = self._voiceprint_from_pipeline(read_engine=not transcribing)
        if transcribing:
            vp["profiles"] = cached_profiles
        else:
            fresh = [dict(row) for row in (vp.get("profiles") or [])]
            with self._lock:
                self._voiceprint_profiles = fresh
        vp["suggestions"] = suggest_from_rows(shown_rows)
        payload["engine"]["voiceprint_state"] = vp
        return payload

    def _file_state(self, job: _FileJob, have: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "name": job.name,
            "state": job.state,
            "elapsed_seconds": round(time.monotonic() - job.started, 1),
            "error": job.error,
            "controllable": job.controllable,
            "paused": job.state == "running" and job.control.paused,
            "stopping": job.state == "running" and job.control.ended,
            "position_seconds": round(job.position, 1),
            "duration_seconds": round(job.duration, 1),
        }
        # Live preview of committed finals + current partial (also useful mid-run).
        segs = list(job.segments)
        run = job.run
        finished = run is not None and job.state != "running"  # a run being saved is not shown as the result yet
        if run is not None:
            seg_rows, turn_rows = list(run.get("segments") or []), list(run.get("turns") or [])
        else:
            seg_rows = [segment.to_dict() for segment in segs]
            if job.state == "running":
                turns, _stable = _live_turns(segs, self._turn_options, running=True)
                turn_rows = _turn_dicts(turns)
            else:
                turn_rows = _turn_dicts(merge_speaker_turns(segs, self._turn_options))
        data["partial_text"] = job.partial_text
        data["partial"] = ({"text": job.partial_text, "t0": job.partial_t0, "t1": job.partial_t1}
                           if job.partial_text else None)
        data["partials"] = [dict(x) for x in job.partials] if job.state == "running" else []
        if job.state == "running":
            data["latency"] = latency_summary(segs)
        if have is not None:
            # the changes since the page's copy (the page rebuilds the lists)
            mine = str(have.get("job") or "") == job.uid
            job.seg_rows.update(seg_rows)
            job.turn_rows.update(turn_rows)
            data["transcript"] = {
                "job": job.uid,
                "segments": job.seg_rows.patch(int(have.get("segments") or 0) if mine else 0),
                "turns": job.turn_rows.patch(int(have.get("turns") or 0) if mine else 0),
            }
            if finished:
                data["result"] = {k: v for k, v in run.items() if k not in ("segments", "turns", "text")}
            return data
        # the whole transcript (pages and tools that do not send ``have``)
        if finished:
            data["result"] = run
        data["segments"] = [segment.to_dict() for segment in segs]
        data["text"] = "".join(s.text for s in segs) + (job.partial_text or "")
        if not finished:
            data["turns"] = turn_rows
        return data

    def _diagnostic(self, item: Diagnostic) -> None:
        self._event(item.code, item.message, item.source)

    def _event(self, code: str, message: str, source: str) -> None:
        with self._lock:
            self._event_serial += 1
            self._events.append(
                {"id": self._event_serial, "at": _now(), "code": code, "message": message, "source": source}
            )
            del self._events[:-MAX_EVENTS]

    def report(self, *, include_text: bool = False) -> dict[str, Any]:
        """複数の PC で比べるためのレポート。本文は ``include_text`` のときだけ入れる。"""
        from whisper_diarization_suite import __version__

        with self._lock:
            runs = [dict(run) for run in self._runs]
            loads = [dict(load) for load in self._loads]
            events = list(self._events)
            turn_options = asdict(self._turn_options)
        if not include_text:
            for run in runs:
                run.pop("text", None)
                run.pop("segments", None)
                run.pop("turns", None)
        return {
            "report": "sherpa-embed-asr benchmark",
            "suite_ui": "whisper-diarization-suite (MIT, adapted)",
            "backend": "zipformer-ja",
            "version": __version__,
            "generated_at": _now(),
            "includes_text": include_text,
            "system": self.system(),
            "engine_loads": loads,
            "turn_options": turn_options,
            "runs": runs,
            "events": events,
        }

    # --- 終了 ------------------------------------------------------------------

    def _watch(self) -> None:
        """問い合わせが途絶えたら（ブラウザを閉じた）、マイクを止める。"""
        while not self._closed.wait(1.0):
            if time.monotonic() - self._last_seen < self._idle_stop_seconds:
                continue
            with self._lock:
                live, test = self._live, self._mictest
            if live is not None and live.state == "running":
                self._event("idle_stop", "画面からの問い合わせが途絶えたため、リアルタイムを停止した。", "benchmark")
                try:
                    self.stop_live()
                except BusyError:
                    pass
            if test is not None:
                self.stop_mictest()

    def close(self, timeout: float = CLOSE_TIMEOUT_SECONDS) -> bool:
        """マイクを止め、リアルタイムを止め、モデルを解放して一時フォルダを消す。

        戻り値は、モデルを解放できたか。偽なら、読み込みや推論が
        時間内に終わらなかった。``RealtimePipeline.close()`` の約束どおり、呼び出し側は
        プロセスを終える（``exit_if_not_released()``）。応答しない推論はプロセスの中から
        止められず、読み込みのスレッドは Python の終了処理が待つので、終われなくなる。

        リアルタイムの最中・停止の後始末の最中なら、溜まった音声の処理を
        ``_FINISH_GRACE_SECONDS`` だけ待ち、残りは捨てて止める（パイプラインの close() が
        中断する）。止めるまでの結果は記録に残る。2 回目以降は何もせず同じ結果を返す。
        """
        with self._close_lock:
            if self._released is None:
                self._released = self._close(timeout)
            return self._released

    def _close(self, timeout: float) -> bool:
        with self._lock:
            self._closing = True
            live = self._live
            file_job = self._file
        if file_job is not None and file_job.state == "running":
            file_job.control.cancel()  # 終了時は取り消す（一時停止中でも待たない）
        file_thread = self._file_thread
        if file_thread is not None and file_thread.is_alive():
            file_thread.join(min(5.0, timeout))
        self.stop_mictest()
        if live is not None and live.state == "running":
            try:
                self.stop_live()
            except BusyError:
                pass
        finisher = None if live is None else live.finisher
        if finisher is not None:
            finisher.join(_FINISH_GRACE_SECONDS)
        self._closed.set()
        with self._lock:
            pipeline, self._pipeline = self._pipeline, None
        released = True
        if pipeline is not None:
            wait = _CLOSE_WHILE_LOADING_SECONDS if pipeline.loading else timeout
            released = _close_quietly(pipeline, wait)
        if finisher is not None:
            # 中断で止まった後始末が、結果を記録し終えるのを待つ。
            finisher.join(_FINISH_RECORD_SECONDS)
        self.flush_sessions()  # edits not yet written
        shutil.rmtree(self._temp, ignore_errors=True)
        return released


def _accepts(factory: Callable[..., Any], name: str) -> bool:
    """factory がキーワード引数 ``name`` を受け取るか。"""
    try:
        params = inspect.signature(factory).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _close_quietly(pipeline: RealtimePipeline, timeout: float) -> bool:
    """パイプラインを閉じる。時間内に閉じられなければ偽（例外は出さない）。"""
    try:
        pipeline.close(timeout=timeout)
    except TimeoutError as exc:
        _log.warning("モデルを解放できない（%s 秒で終わらない）: %s", timeout, exc)
        return False
    except Exception as exc:  # noqa: BLE001 - 終了を止めない
        _log.warning("パイプラインを閉じられない: %r", exc)
        return False
    return True


def exit_if_not_released(released: bool) -> None:
    """``EngineHost.close()`` がモデルを解放できなかったら、プロセスを終える。

    読み込みや推論のスレッドが残ったままだと、Python の終了処理がそれを待ち続ける
    （モデル読み込み中なら数十秒）。出力を書き出してから、待たずに終える。
    """
    if released:
        return
    print(
        "モデルの読み込みか推論が時間内に終わらないため、待たずに終了します。",
        file=sys.stderr,
        flush=True,
    )
    sys.stdout.flush()
    logging.shutdown()
    os._exit(0)


def live_verdict(
    *,
    compute_rtf: float | None,
    max_lag: float,
    max_shedding: int,
    dropped_seconds: float,
) -> dict[str, Any]:
    """リアルタイムの結果から、この PC で実時間に追いつけたかを判定する。"""
    reasons: list[str] = []
    if compute_rtf is not None and compute_rtf > 1.0:
        reasons.append(f"処理が音声より遅い（RTF {compute_rtf:.2f}）")
    if max_lag > LAG_LIMIT_SECONDS:
        reasons.append(f"最大 {max_lag:.0f} 秒遅れた")
    if max_shedding > 0:
        reasons.append("縮退（部分処理や話者分離の省略）が入った")
    if dropped_seconds > 0:
        reasons.append(f"音声を {dropped_seconds:.1f} 秒取りこぼした")
    return {"ok": not reasons, "reasons": reasons}


def _mictest_state(test: _MicTest | None) -> dict[str, Any] | None:
    if test is None:
        return None
    return {"device": test.device, "error": test.error}


def _turn_dicts(turns: Sequence[MergedTurn]) -> list[dict[str, object]]:
    return [turn.to_dict() for turn in turns]


def _live_turns(
    segments: Sequence[TranscriptSegment],
    options: TurnOptions,
    *,
    running: bool,
) -> tuple[list[MergedTurn], int]:
    """確定した順の区間から発話を作り、もう変わらない発話の数と返す。

    録音中は最後の発話がまだ伸びうる（相槌をまたぐ設定では、その後ろに相槌の
    発話が並ぶこともある）ので、伸びうる発話の番号から後を未確定とする。
    """
    merger = SpeakerTurnMerger(options)
    for segment in segments:
        merger.add(segment)
    if not running:
        merger.close()
    index = merger.open_index
    return list(merger.turns), len(merger.turns) if index is None else index


def _turn_options(current: TurnOptions, values: Mapping[str, Any]) -> TurnOptions:
    """画面から送られた値で ``current`` を変えた設定（型と範囲を確かめる）。"""
    unknown = set(values) - set(_TURN_NUMBERS) - set(_TURN_FLAGS)
    if unknown:
        raise ValueError(f"知らない設定です: {', '.join(sorted(unknown))}")
    changes: dict[str, Any] = {}
    for name in _TURN_NUMBERS:
        if name not in values:
            continue
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} は数で指定してください。")
        if not math.isfinite(value) or not 0 <= value <= _TURN_MAX_SECONDS:
            raise ValueError(f"{name} は 0〜{_TURN_MAX_SECONDS:g} 秒です。")
        changes[name] = float(value)
    for name in _TURN_FLAGS:
        if name not in values:
            continue
        if not isinstance(values[name], bool):
            raise ValueError(f"{name} は true / false で指定してください。")
        changes[name] = values[name]
    return replace(current, **changes)


def _append_timeline(timeline: list[dict[str, float]], point: dict[str, float]) -> None:
    """状況記録に 1 点足す。MAX_TIMELINE_POINTS を超えたら隣どうしをまとめる
    （時刻は前の点、遅れ・滞留・間引き段階は大きい方: 山は消さない）。"""
    timeline.append(point)
    if len(timeline) <= MAX_TIMELINE_POINTS:
        return
    merged = []
    for i in range(0, len(timeline) - 1, 2):
        a, b = timeline[i], timeline[i + 1]
        merged.append({"t": a["t"], **{k: max(a[k], b[k]) for k in ("lag", "backlog", "shedding")}})
    if len(timeline) % 2:
        merged.append(timeline[-1])
    timeline[:] = merged


def _run_summary(run: dict[str, Any]) -> dict[str, Any]:
    """画面の一覧用（本文と区間と時系列を除く）。"""
    return {key: value for key, value in run.items() if key not in ("segments", "turns", "text", "timeline")}


# --- 再生用の WAV --------------------------------------------------------------

def _load_16k(path: Path):  # noqa: ANN202
    """16 kHz の PCM（モノラル (n,) か (n, C)）。"""
    try:
        from zipformer_pipeline import load_audio_channels_16k
    except ImportError:
        from sherpa_embed_asr.audio_io import read_audio

        data, sr = read_audio(path)
        if sr != 16000:
            raise ValueError(f"16 kHz 以外（{sr} Hz）は再生用に変換できません") from None
        return data
    pcm, _meta = load_audio_channels_16k(path)
    return pcm


def write_wav(path: Path, pcm) -> None:  # noqa: ANN001
    """16 kHz 16-bit WAV, written to a temp file and moved into place."""
    import numpy as np

    from sherpa_embed_asr import audio_io

    tmp = path.with_suffix(".tmp")
    audio_io.write_wav(tmp, np.asarray(pcm, dtype=np.float32), 16000)
    os.replace(tmp, path)


def wav_clip(path: Path, t0: float, t1: float, channel: int | None = None, pad: float = 0.15) -> bytes:
    """16 bit PCM の WAV から ``[t0 - pad, t1 + pad]`` を切り出してモノラルの WAV で返す。

    書き込み中（リアルタイム）のファイルも読めるよう、ヘッダの長さではなく
    ファイルの大きさから読める範囲を決める。"""
    import io
    import struct
    import wave

    import numpy as np

    with open(path, "rb") as f:
        head = f.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError("再生用の音声が壊れています。")
        channels = rate = bits = 0
        data_at = -1
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                break
            cid, size = hdr[:4], struct.unpack("<I", hdr[4:])[0]
            if cid == b"fmt ":
                fmt = f.read(size)
                channels, rate = struct.unpack("<HI", fmt[2:8])
                bits = struct.unpack("<H", fmt[14:16])[0]
            elif cid == b"data":
                data_at = f.tell()
                break
            else:
                f.seek(size + (size & 1), 1)
        if data_at < 0 or bits != 16 or channels < 1 or rate <= 0:
            raise ValueError("再生用の音声が壊れています。")
        frame = 2 * channels
        total = (os.path.getsize(path) - data_at) // frame
        a = max(0, int((t0 - pad) * rate))
        b = min(total, int((t1 + pad) * rate))
        if b <= a:
            raise BusyError("この区間の音声はまだありません。")
        f.seek(data_at + a * frame)
        raw = f.read((b - a) * frame)
    x = np.frombuffer(raw[: len(raw) // frame * frame], dtype="<i2").reshape(-1, channels)
    if channel is not None and 0 <= channel < channels:
        mono = x[:, channel].astype(np.int16)
    else:
        mono = x.mean(axis=1).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(mono.astype("<i2").tobytes())
    return out.getvalue()


def _segment_from_saved(d: Mapping[str, Any]) -> TranscriptSegment:
    """A saved line back as a segment (every field the screen uses)."""
    names = {f.name for f in fields(TranscriptSegment)}
    data = {k: v for k, v in d.items() if k in names}
    data["overlap_ranges"] = tuple(tuple(x) for x in (d.get("overlap_ranges") or ()))
    data.setdefault("start", 0.0)
    data.setdefault("end", 0.0)
    data.setdefault("text", "")
    return TranscriptSegment(**data)


def _saved_label(data: Mapping[str, Any]) -> str:
    kind = "リアルタイム" if data.get("kind") == "live" else "ファイル"
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(float(data.get("created") or 0)))
    return f"{kind}・{when}" + ("・編集あり" if data.get("edited") else "")


def latency_summary(segments: Sequence[TranscriptSegment]) -> dict[str, Any]:
    """The library's speed as the screen got it: seconds from the end of the
    speech (its audio fed) to the ASR text, and from that to its 正文
    (median / p90), and the lines still waiting for their 正文."""
    def q(values: list[float]) -> dict[str, float] | None:
        if not values:
            return None
        v = sorted(values)
        return {"median": round(v[len(v) // 2], 2), "p90": round(v[min(len(v) - 1, int(0.9 * len(v)))], 2),
                "n": len(v)}

    asr = [float(s.asr_lag) for s in segments if getattr(s, "asr_lag", None) is not None]
    text = [float(s.text_lag) for s in segments if getattr(s, "text_lag", None) is not None]
    return {"asr": q(asr), "text": q(text),
            "waiting": sum(1 for s in segments if getattr(s, "stage", "") == "asr")}
