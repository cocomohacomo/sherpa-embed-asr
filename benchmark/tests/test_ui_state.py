"""Web ベンチ画面の操作可否表。"""

from __future__ import annotations

import re

from whisper_diarization_suite.benchmark.page import PAGE
from whisper_diarization_suite.benchmark.ui_state import (
    CONTROL_NAMES,
    control_flags,
)


def _enabled(flags: dict, name: str) -> bool:
    return flags[name]["enabled"] is True


def test_control_names_are_complete() -> None:
    flags = control_flags()
    assert tuple(flags) == CONTROL_NAMES
    assert all("enabled" in flags[name] and "reason" in flags[name]
               for name in CONTROL_NAMES)


def test_loading_locks_start_and_switches() -> None:
    flags = control_flags(engine_loading=True, has_selected_file=True)
    assert not _enabled(flags, "file_start")
    assert not _enabled(flags, "engine_reload")
    assert not _enabled(flags, "engine_vp")
    assert not _enabled(flags, "dict_apply")
    assert _enabled(flags, "quit")
    assert _enabled(flags, "file_clear")


def test_ready_idle_allows_start_when_file_chosen() -> None:
    flags = control_flags(
        engine_ready=True,
        has_selected_file=True,
        voiceprint_on=True,
    )
    assert _enabled(flags, "file_start")
    assert not _enabled(flags, "file_pause")
    assert not _enabled(flags, "file_relabel")
    assert _enabled(flags, "engine_vp")
    assert _enabled(flags, "enroll_mic")


def test_enroll_requires_voiceprint() -> None:
    flags = control_flags(engine_ready=True, voiceprint_on=False)
    assert not _enabled(flags, "enroll_mic")
    assert not _enabled(flags, "enroll_file")


def test_file_running_enables_transport_only() -> None:
    flags = control_flags(
        engine_ready=True,
        busy="file",
        file_state="running",
        file_controllable=True,
        has_selected_file=True,
        has_file_result=True,
        mic_available=True,
    )
    assert not _enabled(flags, "file_start")
    assert _enabled(flags, "file_pause")
    assert _enabled(flags, "file_stop")
    assert _enabled(flags, "file_cancel")
    assert not _enabled(flags, "file_clear")
    assert not _enabled(flags, "file_relabel")
    assert not _enabled(flags, "live_start")
    assert not _enabled(flags, "mictest")
    assert not _enabled(flags, "engine_diar")
    assert not _enabled(flags, "dict_apply")
    assert not _enabled(flags, "enroll_mic")
    assert _enabled(flags, "quit")


def test_file_stopping_disables_transport() -> None:
    flags = control_flags(
        engine_ready=True,
        busy="file",
        file_state="running",
        file_controllable=True,
        file_stopping=True,
    )
    assert not _enabled(flags, "file_pause")
    assert not _enabled(flags, "file_stop")
    assert not _enabled(flags, "file_cancel")
    assert not _enabled(flags, "file_clear")


def test_live_stopping_disables_pause_and_stop() -> None:
    flags = control_flags(
        engine_ready=True,
        busy="live",
        live_state="stopping",
        mic_available=True,
    )
    assert not _enabled(flags, "live_start")
    assert not _enabled(flags, "live_pause")
    assert not _enabled(flags, "live_stop")
    assert not _enabled(flags, "live_clear")
    assert not _enabled(flags, "mictest")


def test_live_running_and_mictest_toggle() -> None:
    running = control_flags(
        engine_ready=True,
        busy="live",
        live_state="running",
        mic_available=True,
    )
    assert _enabled(running, "live_pause")
    assert _enabled(running, "live_stop")
    assert not _enabled(running, "live_clear")
    mictest = control_flags(
        engine_ready=True,
        busy="mictest",
        mic_available=True,
    )
    assert _enabled(mictest, "live_start")
    assert _enabled(mictest, "mictest")
    assert not _enabled(mictest, "file_start")


def test_enroll_locks_other_sessions() -> None:
    flags = control_flags(
        engine_ready=True,
        has_selected_file=True,
        mic_available=True,
        enroll_busy=True,
    )
    assert not _enabled(flags, "file_start")
    assert not _enabled(flags, "live_start")
    assert not _enabled(flags, "enroll_mic")
    assert _enabled(flags, "enroll_cancel")
    assert not _enabled(flags, "engine_vp")
    assert _enabled(flags, "quit")


def test_relabel_needs_result_and_idle() -> None:
    idle = control_flags(engine_ready=True, has_file_result=True)
    assert _enabled(idle, "file_relabel")
    busy = control_flags(
        engine_ready=True,
        busy="file",
        file_state="running",
        file_controllable=True,
        has_file_result=True,
    )
    assert not _enabled(busy, "file_relabel")


_API_PATHS = (
    "/api/system",
    "/api/state",
    "/api/dictionary",
    "/api/live",
    "/api/report",
    "/api/transcribe",
    "/api/voiceprint/enroll",
    "/api/turns/options",
    "/api/engine",
    "/api/diarization",
    "/api/voiceprint",
    "/api/der-profile",
    "/api/voiceprint/label",
    "/api/voiceprint/reject",
    "/api/voiceprint/unlabel",
    "/api/voiceprint/save",
    "/api/live/start",
    "/api/file/relabel",
    "/api/file/pause",
    "/api/file/resume",
    "/api/file/stop",
    "/api/file/cancel",
    "/api/live/pause",
    "/api/live/resume",
    "/api/live/stop",
    "/api/mictest/start",
    "/api/mictest/stop",
    "/api/shutdown",
)

_CONTROL_IDS = (
    "file-start",
    "file-pause",
    "file-stop",
    "file-cancel",
    "file-clear",
    "file-relabel",
    "live-start",
    "live-pause",
    "live-stop",
    "live-clear",
    "mictest",
    "engine-reload",
    "engine-diar",
    "engine-der",
    "engine-vp",
    "dict-apply",
    "dict-clear",
    "vp-enroll-file-btn",
    "vp-enroll-mic-btn",
    "vp-enroll-cancel",
    "quit",
)


def test_page_wires_every_control_and_api() -> None:
    for path in _API_PATHS:
        assert path in PAGE, path
    for control_id in _CONTROL_IDS:
        assert f'id="{control_id}"' in PAGE, control_id
    for name in CONTROL_NAMES:
        assert f"{name}:" in PAGE or f"{name} :" in PAGE
    assert "function controlFlags(" in PAGE
    assert "function applyControls(" in PAGE
    assert "function stopPolling(" in PAGE
    assert "function requestQuit(" in PAGE
    assert 'id="quit-yes"' in PAGE
    assert 'id="quit-no"' in PAGE
    assert "登録を中止" in PAGE
    assert 'id="toast"' in PAGE
    assert 'id="events-toggle"' in PAGE
    ids = set(re.findall(r'id="([^"]+)"', PAGE))
    used = set(re.findall(r'\$\("([^"]+)"\)', PAGE))
    missing = used - ids
    # turn form fields use name=, not id=
    missing -= {"file-result"}  # dataset only
    assert not missing, missing
