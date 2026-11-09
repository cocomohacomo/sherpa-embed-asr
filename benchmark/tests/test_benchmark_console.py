"""ベンチマークアプリのコンソール版（wds bench）: メニュー・ファイル・マイク・レポート。"""

from __future__ import annotations

import io
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import test_benchmark as fake
from whisper_diarization_suite.benchmark import console
from whisper_diarization_suite.benchmark.console import ConsoleApp, clock, meter, turn_line
from whisper_diarization_suite.benchmark.engine import EngineHost


class _Keys:
    """``after`` 回は何も押さず、その後に ``key`` を 1 回押す。"""

    def __init__(self, after: int = 5, key: str = "\n") -> None:
        self.after = after
        self.key = key
        self.calls = 0

    def poll(self) -> str | None:
        self.calls += 1
        return self.key if self.calls == self.after else None


def _script(*answers: str) -> Callable[[str], str]:
    queue: Iterator[str] = iter(answers)

    def ask(prompt: str) -> str:
        try:
            return next(queue)
        except StopIteration:
            return "0"

    return ask


def _app(host: EngineHost, *answers: str, keys: _Keys | None = None, report_dir: Path | None = None) -> tuple[ConsoleApp, io.StringIO]:
    out = io.StringIO()
    app = ConsoleApp(host, ask=_script(*answers), out=out, keys=keys or _Keys(), report_dir=report_dir, interval=0.02)
    return app, out


@pytest.fixture
def host() -> Iterator[EngineHost]:
    engine = fake._host(idle_stop_seconds=float("inf"))
    try:
        yield engine
    finally:
        engine.close()


def test_menu_shows_requirements_then_quits(host: EngineHost) -> None:
    app, out = _app(host, "99", "1", "0")
    assert app.run("AUTO") == 0
    text = out.getvalue()
    assert "sherpa-embed-asr ベンチマーク（コンソール版）" in text
    assert "== 動作条件:" in text and "== この PC" in text
    assert "0〜9 の番号か d / v / p / n / x / e / E を入れてください。" in text
    assert "終了しています" in text


def test_file_transcription_keeps_the_users_file(host: EngineHost, tmp_path: Path) -> None:
    audio = fake._wav(tmp_path / "会議.wav", seconds=25.0)
    app, out = _app(host, "2", f'"{audio}"', "2", str(tmp_path / "無い.wav"), "0")
    assert app.run("AUTO") == 0
    text = out.getvalue()
    assert "== 結果: 会議.wav" in text and "RTF" in text and "ASR デバイス" in text
    assert "[00:00.0 - " in text  # 発話が出る
    assert audio.is_file()  # 利用者のファイルは消さない
    assert "ファイルがありません" in text


def test_mic_test_draws_a_meter(host: EngineHost) -> None:
    app, out = _app(host, keys=_Keys(after=15))
    app.mic_test()
    text = out.getvalue()
    assert "dBFS" in text and "[#" in text
    assert host.state()["busy"] is None  # 終わったらマイクを閉じる


def test_live_prints_turns_and_verdict(host: EngineHost) -> None:
    app, out = _app(host, keys=_Keys(after=30))
    app.live()  # 読み込む前は始めない
    assert "未読み込み" in out.getvalue()
    host.load("AUTO")
    app.live()
    text = out.getvalue()
    assert "リアルタイム文字起こし" in text
    assert "[00:00.0 - " in text
    assert "== 結果: 受け取った音声" in text
    assert "実時間に追いつきました" in text or "追いついていません" in text
    assert host.state()["runs"][-1]["kind"] == "live"


def test_choose_mic_and_switch_device(host: EngineHost) -> None:
    # 1つ目: マイク番号（Enter=既定）、2つ目: ASR 実行デバイス
    app, out = _app(host, "", "CPU")
    app.choose_mic()
    text = out.getvalue()
    # スタブ環境はマイク 0 件か 1 件。どちらでもメニューが落ちないこと。
    assert ("マイクを使えません" in text) or ("マイク:" in text) or ("0:" in text)
    app.switch_device()
    assert "準備完了" in out.getvalue()
    assert host.state()["engine"]["requested_device"] == "CPU"


def test_report_is_saved_without_text_by_default(host: EngineHost, tmp_path: Path) -> None:
    app, out = _app(host, "", report_dir=tmp_path)
    app.save_report()
    saved = list(tmp_path.glob("asr-bench-*.json"))
    assert len(saved) == 1
    report = json.loads(saved[0].read_text(encoding="utf-8"))
    assert report["includes_text"] is False and "requirements" in report["system"]
    assert "保存しました" in out.getvalue()


def test_display_helpers() -> None:
    assert clock(3725.25) == "1:02:05.2"
    assert clock(None) == "00:00.0"
    turn: dict[str, Any] = {"start": 1.0, "end": 2.5, "speaker": None, "text": "はい", "overlapped": True}
    assert turn_line(turn) == "[00:01.0 - 00:02.5] 話者なし: はい（重なり）"
    assert meter({"rms_dbfs": -30.0, "peak_dbfs": -10.0, "age_seconds": 0.1}).startswith("[" + "#" * 15 + "-" * 15 + "]")
    assert "音を待っています" in meter({"rms_dbfs": None, "age_seconds": None})


def test_cli_bench_opens_the_window_console_or_browser(monkeypatch) -> None:
    import sys
    import types

    cli = pytest.importorskip("whisper_diarization_suite.cli")
    from whisper_diarization_suite.benchmark import server

    calls: list[str] = []
    monkeypatch.setattr(console, "run_console", lambda device="AUTO", host=None: calls.append(f"console {device}") or 0)
    monkeypatch.setattr(server, "serve", lambda **kw: calls.append(f"web {kw['port']}") or 0)
    monkeypatch.setattr("whisper_diarization_suite.benchmark.serve", server.serve)
    gui = types.ModuleType("whisper_diarization_suite.benchmark.gui")
    gui.run_gui = lambda device="AUTO", host=None: calls.append(f"window {device}") or 0  # type: ignore[attr-defined]
    gui.GuiUnavailableError = RuntimeError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisper_diarization_suite.benchmark.gui", gui)
    assert cli.main(["bench", "--asr-device", "gpu"]) == 0
    assert cli.main(["bench", "--console"]) == 0
    assert cli.main(["bench", "--web", "--port", "9000"]) == 0
    assert cli.main(["web", "--no-browser"]) == 0
    # wxPython が無ければコンソール版にする
    monkeypatch.setitem(sys.modules, "whisper_diarization_suite.benchmark.gui", None)
    assert cli.main(["bench"]) == 0
    assert calls == ["window GPU", "console AUTO", "web 9000", "web 8765", "console AUTO"]


class _KeySequence:
    """``keys`` の順に 1 つずつ押す（None は押さない）。"""

    def __init__(self, keys: list[str | None]) -> None:
        self.keys = list(keys)

    def poll(self) -> str | None:
        return self.keys.pop(0) if self.keys else None


def test_live_stops_only_on_enter(host: EngineHost) -> None:
    host.load("AUTO")
    keys = _KeySequence([None] * 5 + ["x"] + [None] * 10 + ["\n"])
    out = io.StringIO()
    app = ConsoleApp(host, ask=_script(), out=out, keys=keys, interval=0.02)
    app.live()
    assert "== 結果: 受け取った音声" in out.getvalue()
    # x では止まらず、Enter まで続いた（押したキーを使い切っている）
    assert keys.keys == []


def test_menu_survives_unexpected_errors(host: EngineHost, monkeypatch) -> None:
    app, out = _app(host, "3", "0")
    monkeypatch.setattr(app, "mic_test", lambda: (_ for _ in ()).throw(RuntimeError("想定外")))
    app.run("AUTO")
    text = out.getvalue()
    assert "予期しない失敗です: RuntimeError: 想定外" in text and "終了しています" in text


def test_cli_falls_back_to_the_console_when_the_window_cannot_open(monkeypatch) -> None:
    import sys
    import types

    cli = pytest.importorskip("whisper_diarization_suite.cli")

    class Unavailable(RuntimeError):
        pass

    def broken(device: str = "AUTO", host: object = None) -> int:
        raise Unavailable("画面がありません")

    calls: list[str] = []
    gui = types.ModuleType("whisper_diarization_suite.benchmark.gui")
    gui.GuiUnavailableError = Unavailable  # type: ignore[attr-defined]
    gui.run_gui = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "whisper_diarization_suite.benchmark.gui", gui)
    monkeypatch.setattr(console, "run_console", lambda device="AUTO", host=None: calls.append(device) or 0)
    assert cli.main(["bench"]) == 0
    assert calls == ["AUTO"]
