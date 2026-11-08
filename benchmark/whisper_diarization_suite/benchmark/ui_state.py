"""Web ベンチ画面の操作可否（engine × session × job）。

JavaScript の ``controlFlags()`` はこの表と一致させる。ホストは
``busy`` に ``file`` / ``live`` / ``mictest`` を出し、マイク 20 秒登録は
ブラウザ側の ``enroll_busy`` として重ねる。
"""

from __future__ import annotations

from typing import Any

CONTROL_NAMES: tuple[str, ...] = (
    "file_start",
    "file_pause",
    "file_stop",
    "file_cancel",
    "file_clear",
    "file_relabel",
    "live_start",
    "live_pause",
    "live_stop",
    "live_clear",
    "mictest",
    "engine_reload",
    "engine_diar",
    "engine_der",
    "engine_vp",
    "dict_apply",
    "dict_clear",
    "enroll_file",
    "enroll_mic",
    "enroll_cancel",
    "quit",
)

_LOCK_BUSY = frozenset({"file", "live"})


def _flag(enabled: bool, reason: str = "") -> dict[str, Any]:
    """操作子 1 つの可否。有効なら ``reason`` は空。"""
    return {"enabled": bool(enabled), "reason": "" if enabled else reason}


def control_flags(
    *,
    engine_ready: bool = False,
    engine_loading: bool = False,
    busy: str | None = None,
    file_state: str | None = None,
    file_controllable: bool = False,
    file_stopping: bool = False,
    live_state: str | None = None,
    diar_switchable: bool = True,
    der_switchable: bool = True,
    vp_switchable: bool = True,
    has_file_result: bool = False,
    has_selected_file: bool = False,
    mic_available: bool = True,
    enroll_busy: bool = False,
    voiceprint_on: bool = False,
) -> dict[str, dict[str, Any]]:
    """ボタン / チェックの disabled を一箇所で決める。

    ``busy`` はホストの値（``file`` / ``live`` / ``mictest``）。
    マイク事前登録中は ``enroll_busy=True`` を渡す。
    """
    session = "enroll" if enroll_busy else (busy or "idle")
    locked = session in _LOCK_BUSY or enroll_busy
    switching = locked or engine_loading
    file_running = (
        busy == "file"
        and file_state == "running"
        and file_controllable
        and not file_stopping
        and not enroll_busy
    )
    live_running = live_state == "running" and not enroll_busy
    can_start = engine_ready and not locked and not engine_loading
    switch_reason = (
        "事前登録が終わるまで待てません。"
        if enroll_busy
        else "処理中は切り替えられません。"
        if locked
        else "エンジンを読み込み中です。"
        if engine_loading
        else "このビルドでは切り替えられません。"
    )
    flags = {
        "file_start": _flag(
            can_start and has_selected_file,
            "ファイルを選んでください。"
            if not has_selected_file
            else "エンジンの準備完了を待っています。"
            if not engine_ready
            else "別の処理が終わるまで開始できません。",
        ),
        "file_pause": _flag(
            file_running, "処理中だけ一時停止できます。"
        ),
        "file_stop": _flag(
            file_running, "処理中だけ停止できます。"
        ),
        "file_cancel": _flag(
            file_running, "処理中だけ取り消せます。"
        ),
        "file_clear": _flag(
            busy != "file" and not enroll_busy,
            "処理中は結果を消せません。",
        ),
        "file_relabel": _flag(
            has_file_result and not switching,
            "結果が出てから、人数を指定して振り直せます。"
            if not has_file_result
            else "処理中は振り直せません。",
        ),
        "live_start": _flag(
            engine_ready
            and mic_available
            and not enroll_busy
            and (busy in (None, "mictest")),
            "マイクを使えません。"
            if not mic_available
            else "エンジンの準備完了を待っています。"
            if not engine_ready
            else "別の処理が終わるまで開始できません。",
        ),
        "live_pause": _flag(
            live_running, "録音中だけ一時停止できます。"
        ),
        "live_stop": _flag(
            live_running, "録音中だけ停止できます。"
        ),
        "live_clear": _flag(
            busy != "live" and not enroll_busy,
            "処理中は結果を消せません。",
        ),
        "mictest": _flag(
            mic_available
            and busy not in ("file", "live")
            and not enroll_busy,
            "マイクを使えません。"
            if not mic_available
            else "文字起こし中はマイクテストできません。",
        ),
        "engine_reload": _flag(
            not switching,
            switch_reason,
        ),
        "engine_diar": _flag(
            diar_switchable and not switching,
            switch_reason,
        ),
        "engine_der": _flag(
            der_switchable and not switching,
            switch_reason,
        ),
        "engine_vp": _flag(
            vp_switchable and not switching,
            switch_reason,
        ),
        "dict_apply": _flag(
            not switching,
            "処理中は辞書を適用できません。",
        ),
        "dict_clear": _flag(
            not switching,
            "処理中は辞書を解除できません。",
        ),
        "enroll_file": _flag(
            engine_ready and voiceprint_on and not switching,
            "声紋識別を ON にしてください。"
            if not voiceprint_on
            else "エンジンの準備完了を待っています。"
            if not engine_ready
            else "処理中は事前登録できません。",
        ),
        "enroll_mic": _flag(
            engine_ready and voiceprint_on and not switching,
            "声紋識別を ON にしてください。"
            if not voiceprint_on
            else "エンジンの準備完了を待っています。"
            if not engine_ready
            else "処理中は事前登録できません。",
        ),
        "enroll_cancel": _flag(
            enroll_busy, "マイク登録中だけ中止できます。"
        ),
        "quit": _flag(True),
    }
    missing = set(CONTROL_NAMES) - set(flags)
    extra = set(flags) - set(CONTROL_NAMES)
    if missing or extra:
        raise RuntimeError(f"control flag mismatch: {missing=} {extra=}")
    return flags
