"""ベンチマークアプリのウィンドウ版（wxPython）。サーバーを立てない。

``asr-bench``（配布フォルダでは ``asr-bench.cmd``）で開く。画面と同じプロセスの
``EngineHost`` を直接呼ぶので、HTTP もポートも使わない（ブラウザから ``127.0.0.1`` への
接続が止められた実行機でも動く）。wxPython が無い・開けないときはコンソール版にする。

重い処理（エンジンの読み込み・文字起こし・環境の収集）は ``EngineHost`` や別の
スレッドで動き、画面はタイマー（既定 0.2 秒）で状態を読み直すだけなので固まらない。
タブ:

- 環境: 動作条件（判定を色分け。選ぶと全文と対処）と、この PC の主な項目
- ファイル: ファイルを選んで文字起こし（RTF・工程ごとの時間・発話 / 区間）
- リアルタイム: マイクの選択・入力レベル・マイクテスト・開始 / 一時停止 / 停止・判定
- レポート: 実行の記録と、JSON の保存（本文は既定で含めない）
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from whisper_diarization_suite.benchmark.native import preload_engine_libraries

# wx より先に、エンジンのネイティブ ライブラリを読み込む（理由は native.py）。
preload_engine_libraries()

import wx  # noqa: E402

from whisper_diarization_suite.benchmark.console import (  # noqa: E402
    STATUS_LABELS,
    STATUS_ORDER,
    default_report_dir,
    default_report_name,
    describe_system,
    engine_text,
    level_warning,
    live_status,
    save_report,
    seconds_text,
    segment_line,
    stage_summary,
    turn_line,
)
from whisper_diarization_suite.benchmark.engine import (  # noqa: E402
    DEVICES,
    BusyError,
    EngineHost,
    exit_if_not_released,
)
from whisper_diarization_suite.errors import SuiteError  # noqa: E402

_log = logging.getLogger(__name__)

TITLE = "sherpa-embed-asr ベンチマーク"
POLL_MS = 200
# 入力レベルのメーターの範囲（dBFS）。
_METER_FLOOR = -60
# 判定の文字色。
_COLORS = {
    "ok": wx.Colour(20, 120, 60),
    "fail": wx.Colour(190, 30, 30),
    "warn": wx.Colour(170, 100, 0),
    "unknown": wx.Colour(110, 110, 110),
    "skip": wx.Colour(110, 110, 110),
}
_AUDIO_WILDCARD = (
    "音声ファイル (*.wav;*.flac;*.ogg;*.mp3;*.m4a;*.aac;*.aiff;*.caf)|"
    "*.wav;*.flac;*.ogg;*.oga;*.opus;*.mp3;*.m4a;*.mp4;*.aac;*.aiff;*.aif;*.caf;*.w64|"
    "すべてのファイル (*.*)|*.*"
)
_HANDLED = (SuiteError, BusyError, ValueError, OSError)


class BenchmarkFrame(wx.Frame):
    """ベンチマークアプリのウィンドウ。"""

    def __init__(
        self,
        host: EngineHost,
        *,
        device: str = "AUTO",
        report_dir: Path | None = None,
        poll_ms: int = POLL_MS,
    ) -> None:
        super().__init__(None, title=TITLE, size=wx.Size(1040, 760))
        self.host = host
        self.report_dir = report_dir
        # 失敗の知らせ方（テストではダイアログを開かずに記録する）。
        self.alert: Callable[[str], None] = lambda message: wx.MessageBox(
            message, TITLE, wx.OK | wx.ICON_WARNING, self
        )
        self._closing = False
        # close() の結果（モデルを解放できたか）。閉じる前は None。
        self.released: bool | None = None
        self._file_shown: str | None = None
        self._file_result: dict[str, Any] | None = None
        self._live_text = ""
        # リアルタイムの区間と発話の写し（問い合わせごとに増えた分だけ受け取る）。
        self._live_segments: list[dict[str, Any]] = []
        self._live_turns: list[dict[str, Any]] = []
        self._live_stable = 0
        self._live_paused = False
        self._live_reported: str | None = None
        self._mic_problem = ""
        self._poll_error: str | None = None
        self._quiet_since: float | None = None
        self._runs_shown = -1
        self._checks: list[dict[str, Any]] = []
        # 用語辞書の入力欄を利用者が書き換えたか（書き換え中は上書きしない）。
        self._dict_edited = False
        self._dict_ready: bool | None = None

        root = wx.Panel(self)
        self.engine_label = wx.StaticText(root, label="起動中…")
        # 製品は CPU 既定。OpenVINO EP opt-in 時のみ AUTO/GPU を出す。
        import os as _os

        _ov = _os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
        _choices = list(DEVICES) if _ov else ["CPU"]
        self.device_choice = wx.Choice(root, choices=_choices)
        _want = device.upper() if device.upper() in _choices else "CPU"
        self.device_choice.SetStringSelection(_want)
        self.device_choice.Enable(len(_choices) > 1)
        reload_button = wx.Button(root, label="読み直し")
        reload_button.Bind(wx.EVT_BUTTON, self._on_reload)
        self.diar_check = wx.CheckBox(root, label="話者分離")
        self.diar_check.SetToolTip("切り替えるとモデルを読み直します（処理中は切り替えられません）")
        self.diar_check.Bind(wx.EVT_CHECKBOX, self._on_diarization)
        self.der_check = wx.CheckBox(root, label="会議向け閾値")
        self.der_check.SetToolTip(
            "Phase 20 DER プロファイル（change 0.40 / absorb 0.08）。読み直します。"
        )
        self.der_check.Bind(wx.EVT_CHECKBOX, self._on_der_profile)
        self.vp_check = wx.CheckBox(root, label="声紋識別")
        self.vp_check.SetToolTip(
            "声紋を事前登録するか、文字起こし中の発話に名前を付けると次回から氏名で出ます。"
        )
        self.vp_check.Bind(wx.EVT_CHECKBOX, self._on_voiceprint)
        top = wx.BoxSizer(wx.HORIZONTAL)
        top.Add(self.engine_label, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        top.Add(wx.StaticText(root, label="ASR 実行"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        top.Add(self.device_choice, 0, wx.RIGHT, 6)
        top.Add(reload_button, 0, wx.RIGHT, 12)
        top.Add(self.diar_check, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        top.Add(self.der_check, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        top.Add(self.vp_check, 0, wx.ALIGN_CENTER_VERTICAL)

        self.notebook = wx.Notebook(root)
        self.notebook.AddPage(self._build_system(self.notebook), "環境")
        self.notebook.AddPage(self._build_file(self.notebook), "ファイル")
        self.notebook.AddPage(self._build_live(self.notebook), "リアルタイム")
        self.notebook.AddPage(self._build_dictionary(self.notebook), "用語辞書")
        self.notebook.AddPage(self._build_report(self.notebook), "レポート")

        outer = wx.BoxSizer(wx.VERTICAL)
        outer.Add(top, 0, wx.EXPAND | wx.ALL, 8)
        outer.Add(self.notebook, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)
        root.SetSizer(outer)

        self.Bind(wx.EVT_CLOSE, self._on_close)
        self.timer = wx.Timer(self)
        self.Bind(wx.EVT_TIMER, self._on_tick, self.timer)
        self._guard(lambda: self.host.load(self.device_choice.GetStringSelection()))
        self.refresh_system(refresh=False)
        self.timer.Start(poll_ms)

    # --- 画面の組み立て ------------------------------------------------------------------

    def _build_system(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        self.summary_label = wx.StaticText(page, label="この PC の動作条件を調べています…")
        refresh = wx.Button(page, label="再取得")
        refresh.Bind(wx.EVT_BUTTON, lambda _event: self.refresh_system(refresh=True))
        head = wx.BoxSizer(wx.HORIZONTAL)
        head.Add(self.summary_label, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        head.Add(refresh, 0)
        self.checks_list = wx.ListCtrl(page, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        for index, (title, width) in enumerate(
            (("判定", 80), ("区分", 50), ("項目", 150), ("必要なスペック", 300), ("この PC", 300))
        ):
            self.checks_list.InsertColumn(index, title, width=width)
        self.checks_list.Bind(wx.EVT_LIST_ITEM_SELECTED, self._on_check_selected)
        self.check_detail = wx.TextCtrl(page, style=wx.TE_MULTILINE | wx.TE_READONLY, size=wx.Size(-1, 80))
        self.check_detail.SetValue("項目を選ぶと、全文と対処が出ます。")
        self.system_list = wx.ListCtrl(page, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        self.system_list.InsertColumn(0, "項目", width=150)
        self.system_list.InsertColumn(1, "この PC", width=780)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(head, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(self.checks_list, 3, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(self.check_detail, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(wx.StaticText(page, label="この PC"), 0, wx.LEFT | wx.RIGHT, 8)
        sizer.Add(self.system_list, 2, wx.EXPAND | wx.ALL, 8)
        page.SetSizer(sizer)
        return page

    def _build_file(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        choose = wx.Button(page, label="ファイルを選んで文字起こし…")
        choose.Bind(wx.EVT_BUTTON, self._on_choose_file)
        self.file_status = wx.StaticText(
            page,
            label="WAV / FLAC / OGG / MP3 など（任意 Hz）を選ぶと、16 kHz に変換して RTF を測ります。",
        )
        self.file_pause_button = wx.Button(page, label="一時停止")
        self.file_stop_button = wx.Button(page, label="停止")
        self.file_cancel_button = wx.Button(page, label="キャンセル")
        self.file_pause_button.SetToolTip("続きは「再開」で")
        self.file_stop_button.SetToolTip("ここまでの結果を残して終える")
        self.file_cancel_button.SetToolTip("結果を残さずに取り消す")
        self.file_pause_button.Bind(wx.EVT_BUTTON, self._on_file_pause)
        self.file_stop_button.Bind(wx.EVT_BUTTON, lambda _event: self._guard(self.host.stop_file))
        self.file_cancel_button.Bind(wx.EVT_BUTTON, self._on_file_cancel)
        self._file_paused = False
        head = wx.BoxSizer(wx.HORIZONTAL)
        head.Add(choose, 0, wx.RIGHT, 8)
        for button in (self.file_pause_button, self.file_stop_button, self.file_cancel_button):
            button.Disable()
            head.Add(button, 0, wx.RIGHT, 4)
        head.Add(self.file_status, 1, wx.ALIGN_CENTER_VERTICAL | wx.LEFT, 4)
        self.file_summary = wx.StaticText(page, label="")
        relabel_row = wx.BoxSizer(wx.HORIZONTAL)
        relabel_row.Add(wx.StaticText(page, label="話者数を指定して振り直す（0 = 自動）:"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        self.file_num_speakers = wx.SpinCtrl(page, min=0, max=64, initial=2)
        relabel_row.Add(self.file_num_speakers, 0, wx.RIGHT, 4)
        self.file_relabel_button = wx.Button(page, label="振り直す")
        self.file_relabel_button.Bind(wx.EVT_BUTTON, self._on_file_relabel)
        relabel_row.Add(self.file_relabel_button, 0, wx.RIGHT, 8)
        self.file_speakers = wx.StaticText(page, label="")
        relabel_row.Add(self.file_speakers, 1, wx.ALIGN_CENTER_VERTICAL)
        vp_row = wx.BoxSizer(wx.HORIZONTAL)
        vp_row.Add(
            wx.StaticText(page, label="声紋の名前:"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.vp_name = wx.TextCtrl(page, size=wx.Size(160, -1))
        vp_row.Add(self.vp_name, 0, wx.RIGHT, 4)
        self.vp_label_button = wx.Button(page, label="直前の発話をこの人にする")
        self.vp_label_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_label)
        vp_row.Add(self.vp_label_button, 0, wx.RIGHT, 4)
        self.vp_reject_button = wx.Button(page, label="この人ではない")
        self.vp_reject_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_reject)
        vp_row.Add(self.vp_reject_button, 0, wx.RIGHT, 4)
        self.vp_unlabel_button = wx.Button(page, label="名前を外す")
        self.vp_unlabel_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_unlabel)
        vp_row.Add(self.vp_unlabel_button, 0, wx.RIGHT, 4)
        self.vp_save_button = wx.Button(page, label="声紋を保存")
        self.vp_save_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_save)
        vp_row.Add(self.vp_save_button, 0, wx.RIGHT, 8)
        self.vp_status = wx.StaticText(page, label="")
        vp_row.Add(self.vp_status, 1, wx.ALIGN_CENTER_VERTICAL)
        enroll_row = wx.BoxSizer(wx.HORIZONTAL)
        enroll_row.Add(
            wx.StaticText(page, label="事前登録:"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.vp_enroll_file_button = wx.Button(page, label="WAV から登録")
        self.vp_enroll_file_button.Bind(wx.EVT_BUTTON, self._on_enroll_file)
        enroll_row.Add(self.vp_enroll_file_button, 0, wx.RIGHT, 4)
        self.vp_enroll_mic_button = wx.Button(page, label="マイクで 20 秒登録")
        self.vp_enroll_mic_button.Bind(wx.EVT_BUTTON, self._on_enroll_mic)
        enroll_row.Add(self.vp_enroll_mic_button, 0, wx.RIGHT, 8)
        self.file_view = wx.RadioBox(page, label="表示", choices=["発話（話者ごとにまとめる）", "区間"])
        self.file_view.Bind(wx.EVT_RADIOBOX, lambda _event: self._show_file_text())
        self.file_text = wx.TextCtrl(page, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(head, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(self.file_summary, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(relabel_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(vp_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(enroll_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(self.file_view, 0, wx.ALL, 8)
        sizer.Add(self.file_text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)
        page.SetSizer(sizer)
        return page

    def _build_live(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        self.mic_choice = wx.Choice(page, choices=["既定のマイク"])
        self.mic_choice.SetSelection(0)
        self._mic_indexes: list[int | None] = [None]
        self.mictest_button = wx.Button(page, label="マイクテスト開始")
        self.mictest_button.Bind(wx.EVT_BUTTON, self._on_mictest)
        mic_row = wx.BoxSizer(wx.HORIZONTAL)
        mic_row.Add(wx.StaticText(page, label="マイク"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 6)
        mic_row.Add(self.mic_choice, 1, wx.RIGHT, 8)
        mic_row.Add(self.mictest_button, 0)

        self.level_gauge = wx.Gauge(page, range=-_METER_FLOOR, size=wx.Size(-1, 18))
        self.level_label = wx.StaticText(page, label="-- dBFS", size=wx.Size(260, -1))
        level_row = wx.BoxSizer(wx.HORIZONTAL)
        level_row.Add(self.level_gauge, 1, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 8)
        level_row.Add(self.level_label, 0, wx.ALIGN_CENTER_VERTICAL)
        self.level_warning = wx.StaticText(page, label="")
        self.level_warning.SetForegroundColour(_COLORS["warn"])

        self.start_button = wx.Button(page, label="開始")
        self.pause_button = wx.Button(page, label="一時停止")
        self.stop_button = wx.Button(page, label="停止")
        self.start_button.Bind(wx.EVT_BUTTON, self._on_live_start)
        self.pause_button.Bind(wx.EVT_BUTTON, self._on_live_pause)
        self.stop_button.Bind(wx.EVT_BUTTON, self._on_live_stop)
        self.pause_button.Disable()
        self.stop_button.Disable()
        buttons = wx.BoxSizer(wx.HORIZONTAL)
        for button in (self.start_button, self.pause_button, self.stop_button):
            buttons.Add(button, 0, wx.RIGHT, 6)
        self.live_status_label = wx.StaticText(page, label="開始すると、確定した文が下に出ます（1 窓 30 秒ごと）。")
        self.live_verdict = wx.StaticText(page, label="")
        self.live_view = wx.RadioBox(page, label="表示", choices=["発話（話者ごとにまとめる）", "区間"])
        self.live_view.Bind(wx.EVT_RADIOBOX, lambda _event: self._show_live_text(self._live_running(), True))
        self.live_text = wx.TextCtrl(page, style=wx.TE_MULTILINE | wx.TE_READONLY | wx.HSCROLL)
        live_vp = wx.BoxSizer(wx.HORIZONTAL)
        live_vp.Add(
            wx.StaticText(page, label="声紋の名前:"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.live_vp_name = wx.TextCtrl(page, size=wx.Size(160, -1))
        live_vp.Add(self.live_vp_name, 0, wx.RIGHT, 4)
        self.live_vp_label_button = wx.Button(page, label="直前の発話をこの人にする")
        self.live_vp_label_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_label)
        live_vp.Add(self.live_vp_label_button, 0, wx.RIGHT, 4)
        self.live_vp_reject_button = wx.Button(page, label="この人ではない")
        self.live_vp_reject_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_reject)
        live_vp.Add(self.live_vp_reject_button, 0, wx.RIGHT, 4)
        self.live_vp_unlabel_button = wx.Button(page, label="名前を外す")
        self.live_vp_unlabel_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_unlabel)
        live_vp.Add(self.live_vp_unlabel_button, 0, wx.RIGHT, 4)
        self.live_vp_save_button = wx.Button(page, label="声紋を保存")
        self.live_vp_save_button.Bind(wx.EVT_BUTTON, self._on_voiceprint_save)
        live_vp.Add(self.live_vp_save_button, 0, wx.RIGHT, 8)
        self.live_vp_status = wx.StaticText(page, label="")
        live_vp.Add(self.live_vp_status, 1, wx.ALIGN_CENTER_VERTICAL)
        live_enroll = wx.BoxSizer(wx.HORIZONTAL)
        live_enroll.Add(
            wx.StaticText(page, label="事前登録:"),
            0,
            wx.ALIGN_CENTER_VERTICAL | wx.RIGHT,
            4,
        )
        self.live_vp_enroll_file_button = wx.Button(page, label="WAV から登録")
        self.live_vp_enroll_file_button.Bind(wx.EVT_BUTTON, self._on_enroll_file)
        live_enroll.Add(self.live_vp_enroll_file_button, 0, wx.RIGHT, 4)
        self.live_vp_enroll_mic_button = wx.Button(page, label="マイクで 20 秒登録")
        self.live_vp_enroll_mic_button.Bind(wx.EVT_BUTTON, self._on_enroll_mic)
        live_enroll.Add(self.live_vp_enroll_mic_button, 0, wx.RIGHT, 8)
        self.live_speakers = wx.StaticText(page, label="")
        live_enroll.Add(self.live_speakers, 1, wx.ALIGN_CENTER_VERTICAL)

        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(mic_row, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(level_row, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(self.level_warning, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(buttons, 0, wx.ALL, 8)
        sizer.Add(self.live_status_label, 0, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(self.live_verdict, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(live_vp, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(live_enroll, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.TOP, 8)
        sizer.Add(self.live_view, 0, wx.ALL, 8)
        sizer.Add(self.live_text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)
        page.SetSizer(sizer)
        return page

    def _build_dictionary(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        help_text = wx.StaticText(
            page,
            label="固有名詞・専門用語を 1 行に 1 語書いて「適用」します（CSV: 用語,読み,別名1|別名2,重み。"
            "読み・別名・重みは省略可。JSON も可）。読み（ひらがな）を付けると、認識結果がかなで出たときに用語へ直します。",
        )
        help_text.Wrap(960)
        self.dict_text = wx.TextCtrl(page, style=wx.TE_MULTILINE | wx.HSCROLL)
        self.dict_text.SetHint("占星学,せんせいがく\n日向,ひなた\nクバネティス,くばねてぃす,クーバネティス|kube")
        self.dict_text.Bind(wx.EVT_TEXT, self._on_dict_text)
        self.dict_format = wx.Choice(page, choices=["自動判別", "CSV", "TSV", "JSON"])
        self.dict_format.SetSelection(0)
        self.dict_score = wx.TextCtrl(page, size=wx.Size(60, -1))
        self.dict_score.SetHint("既定")
        open_button = wx.Button(page, label="ファイルを開く…")
        open_button.Bind(wx.EVT_BUTTON, self._on_dict_open)
        apply_button = wx.Button(page, label="適用")
        apply_button.Bind(wx.EVT_BUTTON, lambda _event: self.apply_dictionary())
        clear_button = wx.Button(page, label="解除")
        clear_button.Bind(wx.EVT_BUTTON, lambda _event: self.clear_dictionary())
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(open_button, 0, wx.RIGHT, 12)
        row.Add(wx.StaticText(page, label="形式"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        row.Add(self.dict_format, 0, wx.RIGHT, 12)
        row.Add(wx.StaticText(page, label="ホットワードの強さ"), 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 4)
        row.Add(self.dict_score, 0, wx.RIGHT, 12)
        row.Add(apply_button, 0, wx.RIGHT, 6)
        row.Add(clear_button, 0)
        self.dict_status = wx.StaticText(page, label="読み込み中…")
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(help_text, 0, wx.EXPAND | wx.ALL, 8)
        sizer.Add(self.dict_text, 1, wx.EXPAND | wx.LEFT | wx.RIGHT, 8)
        sizer.Add(row, 0, wx.ALL, 8)
        sizer.Add(self.dict_status, 0, wx.EXPAND | wx.LEFT | wx.RIGHT | wx.BOTTOM, 8)
        page.SetSizer(sizer)
        return page

    def _build_report(self, parent: wx.Window) -> wx.Panel:
        page = wx.Panel(parent)
        self.runs_list = wx.ListCtrl(page, style=wx.LC_REPORT | wx.LC_SINGLE_SEL)
        for index, (title, width) in enumerate(
            (("開始", 140), ("種類", 110), ("ASR デバイス", 110), ("音声", 90), ("RTF", 70), ("判定", 420))
        ):
            self.runs_list.InsertColumn(index, title, width=width)
        self.include_text = wx.CheckBox(page, label="文字起こしの本文も含める")
        save = wx.Button(page, label="レポートを保存…")
        save.Bind(wx.EVT_BUTTON, self._on_save_report)
        row = wx.BoxSizer(wx.HORIZONTAL)
        row.Add(self.include_text, 0, wx.ALIGN_CENTER_VERTICAL | wx.RIGHT, 12)
        row.Add(save, 0)
        note = wx.StaticText(
            page,
            label="既定では本文を含めません（調査で会話の内容を持ち出さないため）。"
            "環境・動作条件・読み込み時間・RTF・工程ごとの時間・警告が入ります。",
        )
        sizer = wx.BoxSizer(wx.VERTICAL)
        sizer.Add(self.runs_list, 1, wx.EXPAND | wx.ALL, 8)
        sizer.Add(row, 0, wx.LEFT | wx.RIGHT, 8)
        sizer.Add(note, 0, wx.ALL, 8)
        page.SetSizer(sizer)
        return page

    # --- 環境 ---------------------------------------------------------------------

    def refresh_system(self, *, refresh: bool) -> None:
        """環境を別のスレッドで集め（OpenVINO の問い合わせに数秒かかる）、終わったら描く。"""
        self.summary_label.SetLabel("この PC の動作条件を調べています…")

        def work() -> None:
            try:
                info = self.host.system(refresh=refresh)
            except Exception as exc:  # noqa: BLE001 - 画面に出す
                # exc は except を出ると消えるので、文言にしてから渡す
                message = f"取得できません: {type(exc).__name__}: {exc}"
                self._call_after(lambda: self.summary_label.SetLabel(message))
                return
            self._call_after(lambda: self.show_system(info))

        threading.Thread(target=work, name="wds-bench-system", daemon=True).start()

    def show_system(self, info: dict[str, Any]) -> None:
        requirements = info.get("requirements") or {}
        overall = requirements.get("overall", "unknown")
        self.summary_label.SetLabel(requirements.get("summary", "判定できません"))
        self.summary_label.SetForegroundColour(_COLORS.get({"warn": "warn", "fail": "fail"}.get(overall, "ok")))
        self._checks = sorted(
            requirements.get("checks", []),
            key=lambda c: (STATUS_ORDER.get(c["status"], 9), not c["required"]),
        )
        self.checks_list.DeleteAllItems()
        for row, check in enumerate(self._checks):
            self.checks_list.InsertItem(row, STATUS_LABELS.get(check["status"], check["status"]))
            self.checks_list.SetItem(row, 1, "必須" if check["required"] else "推奨")
            self.checks_list.SetItem(row, 2, check["label"])
            self.checks_list.SetItem(row, 3, check["expected"])
            self.checks_list.SetItem(row, 4, check["actual"])
            self.checks_list.SetItemTextColour(row, _COLORS.get(check["status"], _COLORS["unknown"]))
        self.system_list.DeleteAllItems()
        for row, (key, value) in enumerate(describe_system(info)):
            self.system_list.InsertItem(row, key)
            self.system_list.SetItem(row, 1, value)
        self._show_mics(info.get("audio") or {})
        self.Layout()

    def _on_check_selected(self, event: wx.ListEvent) -> None:
        index = event.GetIndex()
        if not 0 <= index < len(self._checks):
            return
        check = self._checks[index]
        lines = [
            f"{check['label']}（{'必須' if check['required'] else '推奨'}・{STATUS_LABELS.get(check['status'], '')}）",
            f"必要: {check['expected']}",
            f"この PC: {check['actual']}",
        ]
        if check.get("advice"):
            lines.append(f"対処: {check['advice']}")
        self.check_detail.SetValue("\n".join(lines))

    def _show_mics(self, audio: dict[str, Any]) -> None:
        current = self._mic_indexes[self.mic_choice.GetSelection()] if self.mic_choice.GetSelection() >= 0 else None
        self._mic_indexes = [None]
        labels = ["既定のマイク"]
        for device in audio.get("devices") or []:
            self._mic_indexes.append(int(device["index"]))
            default = "（既定）" if device.get("is_default") else ""
            labels.append(f"{device['index']}: {device['name']} [{device.get('host_api', '')}]{default}")
        self.mic_choice.SetItems(labels)
        self.mic_choice.SetSelection(self._mic_indexes.index(current) if current in self._mic_indexes else 0)
        usable = audio.get("available") and not audio.get("error")
        self._mic_problem = "" if usable else f"マイクを使えません: {audio.get('reason') or audio.get('error') or '不明'}"
        self.level_warning.SetLabel(self._mic_problem)

    # --- 操作 ---------------------------------------------------------------------

    def _on_reload(self, _event: wx.CommandEvent) -> None:
        self._guard(lambda: self.host.load(self.device_choice.GetStringSelection()))

    def _on_choose_file(self, _event: wx.CommandEvent) -> None:
        with wx.FileDialog(
            self, "文字起こしする音声ファイル", wildcard=_AUDIO_WILDCARD, style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST
        ) as dialog:
            if dialog.ShowModal() != wx.ID_OK:
                return
            path = Path(dialog.GetPath())
        self.start_file(path)

    def start_file(self, path: Path) -> None:
        if self._guard(lambda: self.host.start_file(path, path.name, remove=False)):
            self._file_shown = None
            self.file_status.SetLabel(f"{path.name} を処理中…")

    def _on_diarization(self, _event: wx.CommandEvent) -> None:
        on = self.diar_check.GetValue()
        if not self._guard(lambda: self.host.set_diarization(on)):
            self.diar_check.SetValue(not on)

    def _on_der_profile(self, _event: wx.CommandEvent) -> None:
        on = self.der_check.GetValue()
        if not self._guard(lambda: self.host.set_der_profile(on)):
            self.der_check.SetValue(not on)

    def _on_voiceprint(self, _event: wx.CommandEvent) -> None:
        on = self.vp_check.GetValue()
        if not self._guard(lambda: self.host.set_voiceprint(on)):
            self.vp_check.SetValue(not on)

    def _last_speech_span(self) -> tuple[float, float] | None:
        segs: list[dict[str, Any]] = []
        if self._file_result:
            segs = list(self._file_result.get("segments") or [])
        if not segs:
            segs = list(self._live_segments)
        if not segs:
            return None
        last = segs[-1]
        t0 = float(last.get("speech_t0", last.get("start") or 0))
        t1 = float(last.get("speech_t1", last.get("end") or 0))
        return t0, t1

    def _apply_voiceprint_file(self, result: dict[str, Any]) -> None:
        run = result.get("file")
        if run and self._file_result:
            self._file_result["segments"] = run.get("segments")
            self._file_result["turns"] = run.get("turns")
            if run.get("speakers") is not None:
                self._file_result["speakers"] = run.get("speakers")
            if run.get("identified_segments") is not None:
                self._file_result["identified_segments"] = run.get(
                    "identified_segments"
                )
            self._show_speakers(self._file_result)
            self._show_file_text()

    def _vp_name_value(self) -> str:
        for widget in (self.live_vp_name, self.vp_name):
            text = widget.GetValue().strip()
            if text:
                return text
        return ""

    def _set_vp_status(self, text: str) -> None:
        self.vp_status.SetLabel(text)
        self.live_vp_status.SetLabel(text)

    def _refresh_voiceprint_views(self, result: dict[str, Any]) -> None:
        self._apply_voiceprint_file(result)
        job = self.host.state().get("file")
        if job and job.get("state") == "running":
            self._show_file_progress(job)
        self._live_segments = []
        self._live_turns = []
        self._live_stable = 0
        self._poll_live(force=True)

    def _on_voiceprint_label(self, _event: wx.CommandEvent) -> None:
        name = self._vp_name_value()
        if not name:
            self._set_vp_status("名前を入れてください")
            return
        span = self._last_speech_span()
        if span is None:
            self._set_vp_status("発話がありません")
            return
        t0, t1 = span
        holder: dict[str, Any] = {}
        if self._guard(
            lambda: holder.setdefault(
                "r", self.host.label_speaker(t0, t1, name, name)
            )
        ):
            self._refresh_voiceprint_views(holder.get("r") or {})
            self._set_vp_status(f"登録しました（{name}）")

    def _on_voiceprint_reject(self, _event: wx.CommandEvent) -> None:
        name = self._vp_name_value()
        if not name:
            self._set_vp_status("対象の名前を入れてください")
            return
        span = self._last_speech_span()
        if span is None:
            self._set_vp_status("発話がありません")
            return
        t0, t1 = span
        holder: dict[str, Any] = {}
        if self._guard(
            lambda: holder.setdefault(
                "r", self.host.reject_speaker(t0, t1, name)
            )
        ):
            self._refresh_voiceprint_views(holder.get("r") or {})
            self._set_vp_status(f"負例にしました（{name}）")

    def _on_voiceprint_unlabel(self, _event: wx.CommandEvent) -> None:
        span = self._last_speech_span()
        if span is None:
            self._set_vp_status("発話がありません")
            return
        t0, t1 = span
        holder: dict[str, Any] = {}
        if self._guard(
            lambda: holder.setdefault("r", self.host.unlabel_speaker(t0, t1))
        ):
            self._refresh_voiceprint_views(holder.get("r") or {})
            self._set_vp_status("名前を外しました")

    def _on_voiceprint_save(self, _event: wx.CommandEvent) -> None:
        holder: dict[str, Any] = {}
        if self._guard(
            lambda: holder.setdefault("r", self.host.save_voiceprints())
        ):
            saved = (holder.get("r") or {}).get("saved")
            self._set_vp_status(
                f"保存しました（{saved}）" if saved else "保存しました"
            )

    def _on_enroll_file(self, _event: wx.CommandEvent) -> None:
        name = self._vp_name_value()
        if not name:
            self._set_vp_status("名前を入れてください")
            return
        with wx.FileDialog(
            self,
            "声紋を登録する音声",
            wildcard=_AUDIO_WILDCARD,
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dialog:
            if dialog.ShowModal() != wx.ID_OK:
                return
            path = Path(dialog.GetPath())
        holder: dict[str, Any] = {}
        if self._guard(
            lambda: holder.setdefault(
                "r", self.host.enroll_file(path, name, name)
            )
        ):
            result = holder.get("r") or {}
            sec = result.get("seconds")
            extra = f"、{sec} 秒" if sec is not None else ""
            self._set_vp_status(f"事前登録しました（{name}{extra}）")

    def _on_enroll_mic(self, _event: wx.CommandEvent) -> None:
        name = self._vp_name_value()
        if not name:
            self._set_vp_status("名前を入れてください")
            return
        self._set_vp_status("マイクで 20 秒録音しています…")

        def work() -> None:
            try:
                result = self.host.enroll_from_mic(
                    name, seconds=20.0, device=self._mic()
                )
                sec = result.get("seconds")
                extra = f"、{sec} 秒" if sec is not None else ""
                msg = f"事前登録しました（{name}{extra}）"
                self._call_after(lambda: self._set_vp_status(msg))
            except _HANDLED as exc:
                message = str(exc)
                self._call_after(lambda: self.alert(message))
            except Exception as exc:  # noqa: BLE001
                message = f"{type(exc).__name__}: {exc}"
                self._call_after(lambda: self.alert(message))

        threading.Thread(
            target=work, name="wds-bench-enroll", daemon=True
        ).start()

    def _show_diarization(self, state: dict[str, Any]) -> None:
        engine = state.get("engine") or {}
        busy = state.get("busy")
        idle = busy not in ("file", "live") and not engine.get("loading")
        self.diar_check.SetValue(bool(engine.get("diarization")))
        self.diar_check.Enable(
            bool(engine.get("diarization_switchable")) and idle
        )
        self.der_check.SetValue(bool(engine.get("der_profile")))
        self.der_check.Enable(
            bool(engine.get("der_profile_switchable")) and idle
        )
        self.vp_check.SetValue(bool(engine.get("voiceprint")))
        self.vp_check.Enable(
            bool(engine.get("voiceprint_switchable")) and idle
        )
        vp_on = bool(engine.get("voiceprint"))
        for widget in (
            self.vp_name,
            self.vp_label_button,
            self.vp_reject_button,
            self.vp_unlabel_button,
            self.vp_save_button,
            self.vp_enroll_file_button,
            self.live_vp_name,
            self.live_vp_label_button,
            self.live_vp_reject_button,
            self.live_vp_unlabel_button,
            self.live_vp_save_button,
            self.live_vp_enroll_file_button,
        ):
            widget.Enable(vp_on)
        mic_ok = vp_on and busy != "live"
        self.vp_enroll_mic_button.Enable(mic_ok)
        self.live_vp_enroll_mic_button.Enable(mic_ok)
        if not engine.get("voiceprint"):
            self._set_vp_status("声紋識別が OFF です")

    def _on_file_relabel(self, _event: wx.CommandEvent) -> None:
        n = int(self.file_num_speakers.GetValue())
        holder: dict[str, Any] = {}
        if self._guard(lambda: holder.setdefault("run", self.host.relabel_file(n))):
            self._file_result = holder["run"]
            self._show_speakers(self._file_result)
            self._show_file_text()

    def _show_speakers(self, result: dict[str, Any]) -> None:
        n = result.get("speakers")
        k = int(result.get("num_speakers") or 0)
        identified = int(result.get("identified_segments") or 0)
        text = ""
        if n is not None:
            text = f"話者 {n} 人" + (f"（{k} 人指定）" if k else "（自動）")
            if identified:
                text += f"・声紋で確定 {identified} 区間"
        self.file_speakers.SetLabel(text)

    def _on_file_pause(self, _event: wx.CommandEvent) -> None:
        self._guard(self.host.resume_file if self._file_paused else self.host.pause_file)

    def _on_file_cancel(self, _event: wx.CommandEvent) -> None:
        if wx.MessageBox(
            "このファイルの文字起こしを取り消しますか？（結果は残りません）", "キャンセル", wx.YES_NO | wx.ICON_QUESTION, self
        ) == wx.YES:
            self._guard(self.host.cancel_file)

    def _file_buttons(self, job: dict[str, Any] | None) -> None:
        running = bool(job) and job.get("state") == "running" and job.get("controllable") and not job.get("stopping")
        self._file_paused = bool(running and job.get("paused"))
        for button in (self.file_pause_button, self.file_stop_button, self.file_cancel_button):
            button.Enable(bool(running))
        self.file_pause_button.SetLabel("再開" if self._file_paused else "一時停止")

    def _on_mictest(self, _event: wx.CommandEvent) -> None:
        if self.host.state()["busy"] == "mictest":
            self.host.stop_mictest()
        else:
            self._guard(lambda: self.host.start_mictest(self._mic()))
        self._quiet_since = None

    def _on_live_start(self, _event: wx.CommandEvent) -> None:
        self.start_live()

    def start_live(self) -> None:
        self.host.stop_mictest()  # 同じマイクを開いているので先に止める
        if self._guard(lambda: self.host.start_live(self._mic())):
            self._live_segments, self._live_turns, self._live_stable = [], [], 0
            self._live_text = ""
            self.live_text.SetValue("")
            self.live_verdict.SetLabel("")

    def _on_live_pause(self, _event: wx.CommandEvent) -> None:
        self._guard(self.host.resume_live if self._live_paused else self.host.pause_live)

    def _on_live_stop(self, _event: wx.CommandEvent) -> None:
        self._guard(self.host.stop_live)

    def _on_save_report(self, _event: wx.CommandEvent) -> None:
        folder = self.report_dir or default_report_dir()
        include = self.include_text.GetValue()
        name = default_report_name(self.host.report(include_text=False))
        with wx.FileDialog(
            self,
            "レポートの保存先",
            defaultDir=str(folder) if folder.is_dir() else str(Path.home()),
            defaultFile=name,
            wildcard="JSON (*.json)|*.json",
            style=wx.FD_SAVE | wx.FD_OVERWRITE_PROMPT,
        ) as dialog:
            if dialog.ShowModal() != wx.ID_OK:
                return
            target = Path(dialog.GetPath())
        saved: list[Path] = []
        if self._guard(lambda: saved.append(save_report(self.host, folder, include_text=include, path=target))):
            wx.MessageBox(f"保存しました:\n{saved[0]}", TITLE, wx.OK | wx.ICON_INFORMATION, self)

    def _mic(self) -> int | None:
        selection = self.mic_choice.GetSelection()
        return self._mic_indexes[selection] if 0 <= selection < len(self._mic_indexes) else None

    # --- 用語辞書 -------------------------------------------------------------------

    _DICT_FORMATS = ("auto", "csv", "tsv", "json")

    def _on_dict_text(self, _event: wx.CommandEvent) -> None:
        self._dict_edited = True

    def _on_dict_open(self, _event: wx.CommandEvent) -> None:
        with wx.FileDialog(
            self,
            "用語辞書",
            wildcard="辞書 (*.csv;*.tsv;*.json;*.txt)|*.csv;*.tsv;*.json;*.txt|すべて (*.*)|*.*",
            style=wx.FD_OPEN | wx.FD_FILE_MUST_EXIST,
        ) as dialog:
            if dialog.ShowModal() != wx.ID_OK:
                return
            path = Path(dialog.GetPath())
        try:
            text = path.read_text(encoding="utf-8-sig")
        except OSError as exc:
            self.alert(f"読めません: {exc}")
            return
        self.dict_text.ChangeValue(text)
        fmt = {".csv": "csv", ".tsv": "tsv", ".json": "json"}.get(path.suffix.lower(), "auto")
        self.dict_format.SetSelection(self._DICT_FORMATS.index(fmt))
        self._dict_edited = True

    def apply_dictionary(self) -> bool:
        """入力欄の辞書を適用する（エンジンを読み直す）。"""
        content = self.dict_text.GetValue()
        if not content.strip():
            self.alert("辞書が空です。用語を 1 行に 1 語書くか、ファイルを開いてください。")
            return False
        raw = self.dict_score.GetValue().strip()
        try:
            score = float(raw) if raw else None
        except ValueError:
            self.alert("ホットワードの強さは数で指定してください。")
            return False
        fmt = self._DICT_FORMATS[max(0, self.dict_format.GetSelection())]
        result: dict[str, Any] = {}

        def act() -> None:
            result.update(self.host.set_dictionary(content, score, fmt))

        if not self._guard(act):
            return False
        self._dict_edited = False
        self._dict_ready = None
        self.dict_status.SetLabel(f"{result.get('entries', 0)} 語を登録しました。エンジンを読み直しています…")
        return True

    def clear_dictionary(self) -> bool:
        if not self._guard(lambda: self.host.set_dictionary(None)):
            return False
        self.dict_text.ChangeValue("")
        self._dict_edited = False
        self._dict_ready = None
        return True

    def show_dictionary(self, info: dict[str, Any]) -> None:
        if info.get("unsupported"):
            self.dict_status.SetLabel("このエンジンは用語辞書に対応していません。")
            return
        if info.get("error"):
            self.dict_status.SetLabel(f"辞書を読めません: {info['error']}")
        elif info.get("enabled"):
            name = Path(str(info.get("path"))).name
            self.dict_status.SetLabel(
                f"使用中: {name}（用語 {info.get('terms')}・別名 {info.get('aliases')}・"
                f"読み {info.get('reading_keys', 0)}・ホットワード {info.get('hotwords')}）"
            )
        else:
            pending = info.get("pending_path")
            self.dict_status.SetLabel(f"次の読み込みで使う辞書: {pending}" if pending else "辞書なし")
        if not self._dict_edited and info.get("content") is not None:
            self.dict_text.ChangeValue(str(info["content"]))
            fmt = str(info.get("format") or "auto")
            self.dict_format.SetSelection(self._DICT_FORMATS.index(fmt) if fmt in self._DICT_FORMATS else 0)

    def _guard(self, action: Callable[[], object]) -> bool:
        """操作を行い、想定した失敗は知らせて偽を返す。"""
        try:
            action()
        except _HANDLED as exc:
            self.alert(str(exc))
            return False
        return True

    # --- 定期的な読み直し ---------------------------------------------------------------

    def _on_tick(self, _event: wx.TimerEvent | None = None) -> None:
        self.poll()

    def poll(self) -> None:
        """エンジンの状態を読み直して画面に出す（タイマーから呼ぶ。テストでは直接呼ぶ）。

        ここで例外が出ても 0.2 秒ごとに同じログを出し続けないよう、同じ失敗は 1 回だけ
        ログと上の帯に出し、次の問い合わせでまた試す。
        """
        if self._closing:
            return
        try:
            self._poll()
        except Exception as exc:  # noqa: BLE001 - 画面の更新で止めない
            message = f"{type(exc).__name__}: {exc}"
            if message != self._poll_error:
                self._poll_error = message
                _log.exception("画面の更新に失敗した")
                self.engine_label.SetLabel(f"画面の更新に失敗しました: {message}")
        else:
            self._poll_error = None

    def _poll(self) -> None:
        state = self.host.state()
        self.engine_label.SetLabel("エンジン: " + engine_text(state["engine"]))
        busy = state.get("busy")
        ready = bool(state["engine"].get("ready"))
        self.mictest_button.SetLabel("マイクテスト停止" if busy == "mictest" else "マイクテスト開始")
        self.mictest_button.Enable(busy in (None, "mictest"))
        self.start_button.Enable(ready and busy in (None, "mictest"))
        self._poll_file(state)
        self._show_diarization(state)
        self._poll_live()
        self._show_runs(state.get("runs") or [])
        if ready != self._dict_ready:  # 読み込みが終わるたびに辞書の状態を出し直す
            self._dict_ready = ready
            self.show_dictionary(self.host.dictionary_state())

    def _poll_file(self, state: dict[str, Any]) -> None:
        job = state.get("file")
        self._file_buttons(job)
        if not job:
            return
        if job["state"] == "cancelled":
            self.file_status.SetLabel(job.get("error") or f"{job['name']} を取り消しました。")
            return
        if job["state"] == "running":
            n = len(job.get("segments") or [])
            partial = str(job.get("partial_text") or "")
            extra = f"（確定 {n}）" if n else ""
            if partial:
                preview = partial if len(partial) <= 40 else partial[:37] + "…"
                extra += f"・…{preview}"
            what = "を一時停止中" if job.get("paused") else ("を止めています" if job.get("stopping") else "を処理中")
            if job.get("duration_seconds"):
                extra = f"・{job.get('position_seconds', 0):.0f} / {job['duration_seconds']:.0f} 秒" + extra
            self.file_status.SetLabel(
                f"{job['name']} {what}… {seconds_text(job.get('elapsed_seconds'))}{extra}"
            )
            self._show_file_progress(job)
            return
        if job["state"] == "failed":
            self.file_status.SetLabel(f"失敗しました: {job.get('error')}")
            return
        result = job.get("result") or {}
        key = f"{result.get('started_at')}{result.get('name')}"
        if key == self._file_shown:
            return
        self._file_shown = key
        self._file_result = result
        rtf = float(result.get("rtf") or 0.0)
        self.file_status.SetLabel(
            f"{job['name']} を途中で停止しました（{seconds_text(result.get('audio_seconds'))} / "
            f"{seconds_text(result.get('total_audio_seconds'))} を処理）。"
            if result.get("stopped")
            else f"{job['name']} の処理が終わりました。"
        )
        extra = []
        if result.get("speakers"):
            extra.append(f"話者 {result.get('speakers')} 人")
        if result.get("identified_segments"):
            extra.append(f"声紋で確定 {result.get('identified_segments')} 区間")
        lines = [
            f"音声 {seconds_text(result.get('audio_seconds'))}・処理 {seconds_text(result.get('processing_seconds'))}"
            f"・RTF {rtf:.2f}（{'実時間より速い' if rtf <= 1 else '実時間より遅い'}）・ASR デバイス {result.get('asr_device', '-')}"
            + (("・" + "・".join(extra)) if extra else ""),
        ]
        if result.get("stages"):
            lines.append("工程ごとの時間: " + stage_summary(result["stages"]))
        lines.extend(f"警告: {warning}" for warning in result.get("warnings") or [])
        self.file_summary.SetLabel("\n".join(lines))
        self.file_summary.Wrap(max(400, self.file_summary.GetParent().GetClientSize().width - 20))
        self._show_speakers(result)
        self._show_file_text()
        self.file_summary.GetParent().Layout()

    def _show_file_progress(self, job: dict[str, Any]) -> None:
        """Update the transcript pane with mid-run finals + partial."""
        if self.file_view.GetSelection() == 0:
            lines = [turn_line(turn) for turn in job.get("turns") or []]
        else:
            lines = [segment_line(segment) for segment in job.get("segments") or []]
        partial = str(job.get("partial_text") or "")
        if partial:
            lines.append(f"[…] 途中: {partial}")
        text = "\n".join(lines) if lines else "（処理中…）"
        if text != self.file_text.GetValue():
            self.file_text.SetValue(text)
            self.file_text.ShowPosition(self.file_text.GetLastPosition())

    def _show_file_text(self) -> None:
        result = self._file_result or {}
        if self.file_view.GetSelection() == 0:
            lines = [turn_line(turn) for turn in result.get("turns") or []]
        else:
            lines = [segment_line(segment) for segment in result.get("segments") or []]
        self.file_text.SetValue("\n".join(lines) if lines else "（文字は出ませんでした）")

    def _poll_live(self, force: bool = False) -> None:
        # 区間は増えた分だけ、発話はまだ伸びうるもの（turns_stable）から後を受け取り直す。
        state = self.host.live_state(len(self._live_segments), self._live_stable)
        level = state.get("level") or {}
        self._show_level(level)
        live = state.get("state")
        if live == "idle":
            self.pause_button.Disable()
            self.stop_button.Disable()
            return
        self._live_segments.extend(state.get("segments") or [])
        self._live_turns[self._live_stable :] = state.get("turns") or []
        self._live_stable = int(state.get("turns_stable") or 0)
        self._live_paused = bool(state.get("paused"))
        running = live == "running"
        self.pause_button.Enable(running)
        self.stop_button.Enable(running)
        self.pause_button.SetLabel("再開" if self._live_paused else "一時停止")
        labels = {"done": "停止しました", "failed": f"失敗しました: {state.get('error') or ''}"}
        self.live_status_label.SetLabel(labels.get(str(live), "") or live_status(state))
        speakers = state.get("speakers")
        identified = state.get("identified_segments")
        bits = []
        if speakers:
            bits.append(f"話者 {speakers} 人")
        if identified:
            bits.append(f"声紋で確定 {identified} 区間")
        self.live_speakers.SetLabel("・".join(bits))
        self._show_live_text(running, force)
        if live in ("done", "failed"):
            self._show_live_verdict()

    def _show_live_text(self, running: bool, force: bool) -> None:
        if self.live_view.GetSelection() == 0:
            lines = [
                turn_line(turn) + ("  …" if running and index >= self._live_stable else "")
                for index, turn in enumerate(self._live_turns)
            ]
        else:
            lines = [segment_line(segment) for segment in self._live_segments]
        text = "\n".join(lines)
        if force or text != self._live_text:
            self._live_text = text
            self.live_text.SetValue(text)
            self.live_text.ShowPosition(self.live_text.GetLastPosition())

    def _live_running(self) -> bool:
        return self.stop_button.IsEnabled()

    def _show_level(self, level: dict[str, Any]) -> None:
        rms = level.get("rms_dbfs")
        if rms is None or level.get("age_seconds") is None:
            self.level_gauge.SetValue(0)
            self.level_label.SetLabel("-- dBFS")
            self.level_warning.SetLabel(self._mic_problem)  # 前のテストの警告は残さない
            self._quiet_since = None
            return
        self.level_gauge.SetValue(int(min(-_METER_FLOOR, max(0.0, float(rms) - _METER_FLOOR))))
        peak = level.get("peak_dbfs")
        self.level_label.SetLabel(f"RMS {float(rms):.1f} dBFS / ピーク {float(peak if peak is not None else rms):.1f} dBFS")
        self._quiet_since, warning = level_warning(level, self._quiet_since)
        self.level_warning.SetLabel(warning)

    def _show_live_verdict(self) -> None:
        runs = [run for run in self.host.state()["runs"] if run.get("kind") == "live"]
        if not runs or runs[-1].get("started_at") == self._live_reported:
            return
        run = runs[-1]
        self._live_reported = run.get("started_at")
        verdict = run.get("verdict") or {}
        if verdict.get("ok"):
            text = (
                f"この PC は実時間に追いつきました（処理 RTF {run.get('compute_rtf', '-')}、"
                f"最大の遅れ {seconds_text(run.get('max_lag_seconds'))}）。"
            )
            color = _COLORS["ok"]
        else:
            text = "この PC では実時間に追いついていません: " + "、".join(verdict.get("reasons") or ["判定できません"])
            color = _COLORS["warn"]
        self.live_verdict.SetLabel(text)
        self.live_verdict.SetForegroundColour(color)

    def _show_runs(self, runs: list[dict[str, Any]]) -> None:
        if len(runs) == self._runs_shown:
            return
        self._runs_shown = len(runs)
        self.runs_list.DeleteAllItems()
        for row, run in enumerate(runs):
            if run.get("error"):
                verdict = "失敗: " + str(run["error"])
            elif run.get("kind") == "file":
                verdict = "実時間より速い" if float(run.get("rtf") or 0) <= 1 else "実時間より遅い"
            else:
                result = run.get("verdict") or {}
                verdict = "追いついた" if result.get("ok") else "追いつかない: " + "、".join(result.get("reasons") or [])
            started = str(run.get("started_at", ""))  # 2026-10-26T10:58:56+09:00 → 10-26 10:58:56
            self.runs_list.InsertItem(row, started[5:19].replace("T", " ") if len(started) >= 19 else started)
            self.runs_list.SetItem(row, 1, "ファイル" if run.get("kind") == "file" else "リアルタイム")
            self.runs_list.SetItem(row, 2, str(run.get("asr_device") or "→".join(run.get("asr_devices") or []) or "-"))
            self.runs_list.SetItem(row, 3, seconds_text(run.get("audio_seconds", run.get("heard_seconds"))))
            self.runs_list.SetItem(row, 4, str(run.get("rtf", run.get("compute_rtf", "-"))))
            self.runs_list.SetItem(row, 5, verdict)

    # --- 終了 ---------------------------------------------------------------------

    def _call_after(self, work: Callable[[], None]) -> None:
        """別のスレッドから描画を頼む。閉じた後（アプリが終わった後）なら捨てる。"""
        if self._closing:
            return
        try:
            wx.CallAfter(self._after, work)
        except Exception:  # noqa: BLE001 - 終了の間際は wx.App が無いことがある
            _log.debug("閉じた後の描画を捨てた", exc_info=True)

    def _after(self, work: Callable[[], None]) -> None:
        """別のスレッドから頼まれた描画（閉じた後なら何もしない）。"""
        if not self._closing:
            work()

    def _on_close(self, event: wx.CloseEvent) -> None:
        self._closing = True
        self.timer.Stop()
        with wx.BusyInfo("終了しています（マイクを止め、モデルを解放します）…", self):
            self.released = self.host.close()
        event.Skip()  # 既定の処理でウィンドウを壊す


class GuiUnavailableError(RuntimeError):
    """ウィンドウを開けない（画面が無いなど）。呼び出し側はコンソール版にする。"""


def run_gui(device: str = "AUTO", host: EngineHost | None = None) -> int:
    """ウィンドウ版を開いて、閉じるまで待つ（``wds bench``）。

    ウィンドウを開けなければ ``GuiUnavailableError``（エンジンは作る前なので何も残らない）。
    """
    if sys.platform == "win32":
        _enable_dpi_awareness()
    try:
        app = wx.App(False)
    except Exception as exc:  # noqa: BLE001 - 画面が無いなど、理由はさまざま
        raise GuiUnavailableError(f"{type(exc).__name__}: {exc}") from exc
    # 画面を見ていなくてもマイクを止めない（ブラウザ版の「閉じたら止める」は使わない）。
    engine = host or EngineHost(idle_stop_seconds=float("inf"))
    frame = BenchmarkFrame(engine, device=device)
    frame.Show()
    try:
        app.MainLoop()
    finally:
        # ウィンドウを閉じずに抜けた（例外など）ときも、マイクとモデルを手放す。
        released = frame.released if frame.released is not None else engine.close()
    exit_if_not_released(released)
    return 0


def _enable_dpi_awareness() -> None:
    """高 DPI の画面で文字がぼやけないようにする（失敗しても続ける）。"""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        pass


def wait_until(
    condition: Callable[[], bool],
    timeout: float = 20.0,
    step: float = 0.05,
    frame: BenchmarkFrame | None = None,
) -> bool:
    """イベントを回しながら ``condition`` を待つ（テスト用）。

    メインループを回さないテストでは、Windows だとタイマーが届かないので、
    ``frame`` を渡せばタイマーの代わりに ``poll()`` を呼ぶ。
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        wx.Yield()
        if frame is not None:
            frame.poll()
        if condition():
            return True
        time.sleep(step)
    return False
