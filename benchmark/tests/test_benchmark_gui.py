"""ベンチマークアプリのウィンドウ版（wxPython）: 偽のエンジンで実際に画面を動かす。

wxPython が無い環境と、画面の無い Linux（DISPLAY なし）では飛ばす。
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

from whisper_diarization_suite.benchmark.native import preload_engine_libraries

# アプリと同じ順で読み込む（wx が先だと、Windows で onnxruntime の DLL の初期化が失敗する）。
preload_engine_libraries()
wx = pytest.importorskip("wx")
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    pytest.skip("画面が無い（Xvfb などで DISPLAY を用意すると動く）", allow_module_level=True)

import test_benchmark as fake  # noqa: E402
from whisper_diarization_suite.benchmark.gui import BenchmarkFrame, wait_until  # noqa: E402


@pytest.fixture(scope="module")
def app() -> Iterator[object]:
    application = wx.App(False)
    yield application


@pytest.fixture
def frame(app: object, tmp_path: Path) -> Iterator[BenchmarkFrame]:
    host = fake._host(idle_stop_seconds=float("inf"))
    # タイマーは止めておき、待つ間に poll() を呼ぶ（Windows はメインループ無しでタイマーが届かない）
    window = BenchmarkFrame(host, poll_ms=50, report_dir=tmp_path)
    window.timer.Stop()
    alerts: list[str] = []
    window.alert = alerts.append
    window.test_alerts = alerts  # type: ignore[attr-defined]
    window.Show()
    yield window
    if window:
        window.Close(force=True)
        wx.Yield()


def test_window_shows_requirements_and_engine(frame: BenchmarkFrame) -> None:
    assert wait_until(frame=frame, condition=lambda: frame.checks_list.GetItemCount() > 0)
    assert wait_until(frame=frame, condition=lambda: "準備完了" in frame.engine_label.GetLabel())
    assert frame.notebook.GetPageCount() == 4
    assert frame.system_list.GetItemCount() > 0
    # 項目を選ぶと全文と対処が出る
    frame.checks_list.Select(0)
    assert wait_until(lambda: "必要:" in frame.check_detail.GetValue())


def test_file_tab_transcribes_and_switches_view(frame: BenchmarkFrame, tmp_path: Path) -> None:
    assert wait_until(frame=frame, condition=lambda: "準備完了" in frame.engine_label.GetLabel())
    audio = fake._wav(tmp_path / "会議.wav", seconds=25.0)
    frame.start_file(audio)
    assert wait_until(frame=frame, condition=lambda: "[00:00.0 - " in frame.file_text.GetValue())
    assert "RTF" in frame.file_summary.GetLabel() and "工程ごとの時間" in frame.file_summary.GetLabel()
    assert audio.is_file()
    frame.file_view.SetSelection(1)
    frame._show_file_text()
    assert "[00:00.0 - " in frame.file_text.GetValue()
    assert wait_until(frame=frame, condition=lambda: frame.runs_list.GetItemCount() == 1)


def test_live_tab_runs_and_reports_the_verdict(frame: BenchmarkFrame, tmp_path: Path) -> None:
    assert wait_until(frame=frame, condition=lambda: frame.start_button.IsEnabled())
    frame.start_live()
    assert wait_until(frame=frame, condition=lambda: "[00:00.0 - " in frame.live_text.GetValue())
    assert wait_until(frame=frame, condition=lambda: frame.stop_button.IsEnabled())
    frame.host.stop_live()
    assert wait_until(frame=frame, condition=lambda: "実時間" in frame.live_verdict.GetLabel())
    assert frame.test_alerts == []  # type: ignore[attr-defined]


def test_mic_test_moves_the_meter(frame: BenchmarkFrame) -> None:
    frame._on_mictest(None)  # type: ignore[arg-type]
    assert wait_until(frame=frame, condition=lambda: "dBFS" in frame.level_label.GetLabel() and frame.level_gauge.GetValue() > 0)
    assert wait_until(frame=frame, condition=lambda: frame.mictest_button.GetLabel() == "マイクテスト停止")
    frame._on_mictest(None)  # type: ignore[arg-type]
    assert wait_until(frame=frame, condition=lambda: frame.host.state()["busy"] is None)


def test_failures_are_reported_not_raised(frame: BenchmarkFrame, tmp_path: Path) -> None:
    frame.start_file(tmp_path / "無い.wav")  # 読み込み中か、ファイルが無い
    assert wait_until(frame=frame, condition=lambda: frame.test_alerts or "失敗" in frame.file_status.GetLabel())  # type: ignore[attr-defined]


def test_system_failure_is_shown(app: object, tmp_path: Path) -> None:
    def broken() -> dict[str, object]:
        raise OSError("読めない")

    host = fake._host(idle_stop_seconds=float("inf"), system_info=broken)
    window = BenchmarkFrame(host, poll_ms=50, report_dir=tmp_path)
    window.timer.Stop()
    try:
        assert wait_until(frame=window, condition=lambda: "取得できません: OSError: 読めない" in window.summary_label.GetLabel())
    finally:
        window.Close(force=True)
        wx.Yield()


def test_engine_libraries_still_load_after_the_window_module() -> None:
    """ウィンドウ版読込後も sherpa 同梱 ORT がピン留めされ、openvino 診断が読める。

    sherpa-embed-asr では pip ``onnxruntime`` を後から import しない（同名 DLL 先勝ちで
    sherpa_onnx/lib と衝突するため）。代わりに dll_guard のピンと sherpa_onnx を確認する。
    """
    import subprocess

    root = Path(__file__).resolve().parents[2]
    probe = (
        "import os, sys\n"
        "from pathlib import Path\n"
        f"root = Path(r'{root}')\n"
        "sys.path[:0] = [str(root/'benchmark'), str(root/'python'), str(root)]\n"
        "os.environ.setdefault('SHERPA_EMBED_ASR_ROOT', str(root))\n"
        "import whisper_diarization_suite.benchmark.gui  # noqa: F401\n"
        "from sherpa_embed_asr.dll_guard import audit_loaded_natives, last_isolation_status\n"
        "st = last_isolation_status()\n"
        "assert st.get('ort_pinned'), st\n"
        "import sherpa_onnx  # noqa: F401\n"
        "audit = audit_loaded_natives()\n"
        "orts = audit.get('onnxruntime_paths') or []\n"
        "assert len(orts) == 1 and 'sherpa_onnx' in orts[0].replace('\\\\','/'), orts\n"
        "assert not audit.get('providers_openvino'), audit\n"
        "import openvino\n"
        "print(openvino.Core().available_devices)\n"
        "print('ort_pinned', st.get('ort_pinned'))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=180,
        cwd=str(root),
    )
    assert completed.returncode == 0, completed.stderr[-2000:]


def test_report_save_failure_is_reported(frame: BenchmarkFrame, tmp_path: Path, monkeypatch) -> None:
    from whisper_diarization_suite.benchmark import gui

    class Dialog:
        def __init__(self, *args: object, **kwargs: object) -> None:
            pass

        def __enter__(self) -> "Dialog":
            return self

        def __exit__(self, *args: object) -> None:
            pass

        def ShowModal(self) -> int:  # noqa: N802 - wx の名前
            return wx.ID_OK

        def GetPath(self) -> str:  # noqa: N802 - wx の名前
            return str(tmp_path / "report.json")

    def denied(*args: object, **kwargs: object) -> Path:
        raise PermissionError(13, "アクセスが拒否されました", str(tmp_path / "report.json"))

    monkeypatch.setattr(gui.wx, "FileDialog", Dialog)
    monkeypatch.setattr(gui, "save_report", denied)
    frame._on_save_report(None)  # type: ignore[arg-type]
    assert any("アクセスが拒否されました" in alert for alert in frame.test_alerts)  # type: ignore[attr-defined]


def test_poll_failure_is_shown_once_and_recovers(frame: BenchmarkFrame, monkeypatch) -> None:
    real_state = frame.host.state
    calls = {"n": 0}

    def broken() -> dict[str, object]:
        calls["n"] += 1
        raise RuntimeError("壊れた")

    monkeypatch.setattr(frame.host, "state", broken)
    frame.poll()
    frame.poll()
    assert calls["n"] == 2  # 失敗しても次の問い合わせで試す
    assert "画面の更新に失敗しました: RuntimeError: 壊れた" in frame.engine_label.GetLabel()
    monkeypatch.setattr(frame.host, "state", real_state)
    assert wait_until(frame=frame, condition=lambda: "準備完了" in frame.engine_label.GetLabel())


def test_live_tab_receives_only_new_segments(frame: BenchmarkFrame, monkeypatch) -> None:
    assert wait_until(frame=frame, condition=lambda: frame.start_button.IsEnabled())
    asked: list[tuple[int, int]] = []
    real = frame.host.live_state

    def spy(since: int = 0, turn_since: int = 0) -> dict[str, object]:
        asked.append((since, turn_since))
        return real(since, turn_since)

    monkeypatch.setattr(frame.host, "live_state", spy)
    frame.start_live()
    assert wait_until(frame=frame, condition=lambda: "[00:00.0 - " in frame.live_text.GetValue())
    frame.host.stop_live()
    assert wait_until(frame=frame, condition=lambda: "実時間" in frame.live_verdict.GetLabel())
    assert "[00:10.0 - " in frame.live_text.GetValue()  # 停止で確定した残りも届く
    assert any(since > 0 for since, _ in asked)  # 2 回目からは増えた分だけ
    whole = real(0, 0)
    assert len(frame._live_segments) == len(whole["segments"])
    assert [t["text"] for t in frame._live_turns] == [t["text"] for t in whole["turns"]]
    frame.live_view.SetSelection(1)
    frame._show_live_text(False, True)
    assert frame.live_text.GetValue().count("\n") + 1 == len(whole["segments"])


def test_closing_the_window_releases_the_engine(app: object, tmp_path: Path) -> None:
    host = fake._host(idle_stop_seconds=float("inf"))
    window = BenchmarkFrame(host, poll_ms=50, report_dir=tmp_path)
    window.timer.Stop()
    assert wait_until(frame=window, condition=lambda: "準備完了" in window.engine_label.GetLabel())
    window.start_live()
    window.Close(force=True)
    wx.Yield()
    assert window.released is True
    assert host.report()["runs"][-1]["kind"] == "live"  # 録音中に閉じても結果は残る
    with pytest.raises(Exception, match="終了しています"):
        host.load("AUTO")
