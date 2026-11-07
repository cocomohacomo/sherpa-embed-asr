"""ベンチマークアプリのコンソール版（HTTP もブラウザも使わない）。

``asr-bench``（配布フォルダでは ``asr-bench-console.cmd``）で起動する。実行機によっては
ブラウザから ``127.0.0.1`` へのアクセスが止められているので、同じ
``EngineHost`` をコマンド プロンプトの中のメニューから操作する。

- 動作条件とこの PC（必要なスペックと不足するスペック）
- ファイルの文字起こし（RTF・ASR デバイス・工程ごとの時間・発話）
- マイクテスト（入力レベル）とリアルタイム文字起こし（遅れ・判定）
- ASR デバイスの切り替え、レポート（JSON）の保存

キー入力・出力・待ち時間は差し替えられるので、テストでは台本どおりに動かす。
"""

from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost, exit_if_not_released
from whisper_diarization_suite.errors import SuiteError

_log = logging.getLogger(__name__)

STATUS_LABELS = {"ok": "満たす", "fail": "不足", "warn": "推奨未満", "unknown": "不明", "skip": "対象外"}
STATUS_ORDER = {"fail": 0, "warn": 1, "unknown": 2, "ok": 3, "skip": 4}
_SHEDDING = ("なし", "部分処理を省略", "話者分離も省略")
# 工程ごとの時間の名前（ブラウザ版と同じ。秒でない項目は単位を付けない）。
STAGE_LABELS = {
    "asr": "ASR", "diarize": "話者分離", "diarize_wait": "話者分離の待ち", "vad": "VAD",
    "condition": "前処理", "polish": "整形", "segment": "切り出し", "partial": "途中表示", "total": "合計",
}
COUNT_LABELS = {"asr_calls": "ASR の回数", "slices": "切片の数", "partial_calls": "途中表示の回数"}
# メーターの幅（文字）と、表示する範囲（dBFS）。
_METER_WIDTH = 30
_METER_FLOOR = -60.0
# 無音とみなすレベルと、警告までの秒数。
_QUIET_DBFS = -60.0
_QUIET_SECONDS = 3.0


class KeyReader:
    """押されたキーを待たずに読む（Windows は msvcrt、ほかは Enter までの 1 行）。"""

    def poll(self) -> str | None:
        if sys.platform == "win32":
            import msvcrt

            if not msvcrt.kbhit():
                return None
            key = msvcrt.getwch()
            if key in ("\x00", "\xe0"):  # 矢印などの 2 文字目を捨てる
                msvcrt.getwch()
                return None
            return "\n" if key == "\r" else key.lower()
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0)
        if not ready:
            return None
        line = sys.stdin.readline()
        return line.strip().lower()[:1] or "\n"


class ConsoleApp:
    """メニューを出して、選ばれた操作を ``EngineHost`` で行う。"""

    def __init__(
        self,
        host: EngineHost,
        *,
        ask: Callable[[str], str] = input,
        out: TextIO | None = None,
        keys: KeyReader | None = None,
        report_dir: Path | None = None,
        interval: float = 0.2,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._host = host
        self._ask = ask
        self._out = out or sys.stdout
        self._keys = keys or KeyReader()
        self._report_dir = report_dir
        self._interval = interval
        self._sleep = sleep
        self._mic: int | None = None  # None は既定のマイク
        self._status_width = 0

    # --- 入口 ---------------------------------------------------------------------

    def run(self, device: str = "AUTO") -> int:
        self._say("sherpa-embed-asr ベンチマーク（コンソール版）")
        self._say("エンジンを読み込みながら、この PC の動作条件を調べます…")
        self._host.load(device)  # 読み込みは裏で進む（すぐ戻る）
        self.show_requirements(brief=True)
        actions: dict[str, tuple[str, Callable[[], None]]] = {
            "1": ("動作条件とこの PC", self.show_requirements),
            "2": ("ファイルを文字起こし（RTF を測る）", self.transcribe_file),
            "3": ("マイクテスト（入力レベル）", self.mic_test),
            "4": ("リアルタイム文字起こし", self.live),
            "5": ("マイクを選ぶ", self.choose_mic),
            "6": ("ASR 実行デバイスを切り替えて読み直す", self.switch_device),
            "7": ("レポートを保存", self.save_report),
            "8": ("用語辞書を指定 / 解除", self.choose_dictionary),
            "9": ("直前のファイルの話者を、人数を指定して振り直す", self.relabel_file),
            "d": ("話者分離 ON / OFF を切り替える（モデルを読み直す）", self.toggle_diarization),
            "v": ("声紋識別 ON / OFF（処理中の名前付けと事前登録）", self.toggle_voiceprint),
            "p": ("会議向け閾値 ON / OFF（読み直す）", self.toggle_der_profile),
            "n": ("直前の発話に声紋の名前を付ける（ファイル / リアルタイム処理中も可）", self.label_last),
            "x": ("直前の発話は、この人ではないと記録する", self.reject_last),
            "e": ("WAV から声紋を事前登録する", self.enroll_file),
            "E": ("マイクで 20 秒、声紋を事前登録する", self.enroll_mic),
        }
        while True:
            self._say("")
            self._say(f"エンジン: {self.engine_line()}")
            for key, (label, _) in actions.items():
                self._say(f"  {key}) {label}")
            self._say("  0) 終了")
            try:
                choice = self._ask("番号を入れて Enter: ").strip()
            except (EOFError, KeyboardInterrupt):
                choice = "0"
            if choice in ("0", "q"):
                self._say("終了しています（マイクを止め、モデルを解放します）…")
                return 0
            action = actions.get(choice)
            if action is None:
                self._say("0〜9 の番号か d / v / p / n / x / e / E を入れてください。")
                continue
            try:
                action[1]()
            except KeyboardInterrupt:
                self._end_status()
                try:
                    self._host.cancel_file()
                except BusyError:
                    pass
                try:
                    self._host.stop_live()
                except BusyError:
                    pass
                self._say("中断しました。")
            except (SuiteError, BusyError, ValueError, OSError) as exc:
                self._end_status()
                self._say(f"できませんでした: {exc}")
            except Exception as exc:  # noqa: BLE001 - 想定外でもメニューに戻る（終了は 0）
                self._end_status()
                _log.exception("ベンチマークの操作に失敗した")
                self._say(f"予期しない失敗です: {type(exc).__name__}: {exc}")

    # --- 動作条件 -------------------------------------------------------------------

    def show_requirements(self, brief: bool = False) -> None:
        info = self._host.system(refresh=not brief)
        requirements = info.get("requirements") or {}
        self._say("")
        self._say(f"== 動作条件: {requirements.get('summary', '判定できません')}")
        checks = sorted(
            requirements.get("checks", []),
            key=lambda c: (STATUS_ORDER.get(c["status"], 9), not c["required"]),
        )
        for check in checks:
            if brief and check["status"] in ("ok", "skip"):
                continue
            label = STATUS_LABELS.get(check["status"], check["status"])
            kind = "必須" if check["required"] else "推奨"
            self._say(f"  [{label}] {kind} {check['label']}")
            self._say(f"      必要: {check['expected']}")
            self._say(f"      この PC: {check['actual']}")
            if check.get("advice") and check["status"] not in ("ok", "skip"):
                self._say(f"      対処: {check['advice']}")
        if brief:
            if all(check["status"] in ("ok", "skip") for check in checks):
                self._say("  （すべて満たしています。一覧はメニューの 1）")
            return
        self._say("")
        self._say("== この PC")
        for key, value in describe_system(info):
            self._say(f"  {key}: {value}")

    # --- ファイル -------------------------------------------------------------------

    def transcribe_file(self) -> None:
        raw = self._ask("音声ファイルのパス（エクスプローラーからこの画面へドラッグしても入ります）: ")
        path = Path(raw.strip().strip('"').strip("'"))
        if not raw.strip():
            return
        if not path.is_file():
            self._say(f"ファイルがありません: {path}")
            return
        if not self._wait_ready():
            return
        self._host.start_file(path, path.name, remove=False)
        started = time.monotonic()
        job: dict[str, Any] = {}
        printed = 0
        last_partial = ""
        self._say("== 途中結果（確定区間は随時、…は暫定）")
        self._say("p で一時停止 / 再開、s で停止（ここまでの結果を残す）、c でキャンセル（結果を残さない）。")
        while True:
            key = self._keys.poll()
            try:
                if key == "p":
                    current = self._host.state()["file"] or {}
                    (self._host.resume_file if current.get("paused") else self._host.pause_file)()
                elif key == "s":
                    self._host.stop_file()
                elif key == "c":
                    self._host.cancel_file()
            except BusyError as exc:
                self._end_status()
                self._say(f"  {exc}")
            job = self._host.state()["file"] or {}
            segs = job.get("segments") or []
            for seg in segs[printed:]:
                self._end_status()
                self._say("  " + segment_line(seg))
            printed = len(segs)
            partial = str(job.get("partial_text") or "")
            if job.get("state") != "running":
                break
            if partial and partial != last_partial:
                last_partial = partial
                preview = partial if len(partial) <= 40 else partial[:37] + "…"
                self._status(
                    f"{path.name} 処理中… {time.monotonic() - started:.1f} 秒"
                    f" / …{preview}（Ctrl+C で画面だけ戻る）"
                )
            else:
                what = "を一時停止中" if job.get("paused") else ("を止めています" if job.get("stopping") else "を処理中")
                pos = ""
                if job.get("duration_seconds"):
                    pos = f"・{job.get('position_seconds', 0):.0f} / {job.get('duration_seconds'):.0f} 秒"
                self._status(
                    f"{path.name} {what}… {time.monotonic() - started:.1f} 秒{pos}"
                    f"（Ctrl+C で画面だけ戻る）"
                )
            self._sleep(self._interval)
        self._end_status()
        if job.get("state") == "failed":
            self._say(f"失敗しました: {job.get('error')}")
            return
        if job.get("state") == "cancelled":
            self._say(job.get("error") or "取り消しました。")
            return
        result = job.get("result") or {}
        rtf = float(result.get("rtf") or 0.0)
        self._say(f"== 結果: {path.name}")
        self._say(
            f"  音声 {seconds_text(result.get('audio_seconds'))}・処理 {seconds_text(result.get('processing_seconds'))}"
            f"・RTF {rtf:.2f}（{'実時間より速い' if rtf <= 1 else '実時間より遅い'}）"
            f"・ASR デバイス {result.get('asr_device', '-')}"
        )
        speakers = result.get("speakers")
        identified = result.get("identified_segments")
        extra = []
        if speakers:
            extra.append(f"話者 {speakers} 人")
        if identified:
            extra.append(f"声紋で確定 {identified} 区間")
        if extra:
            self._say("  " + "・".join(extra))
        for warning in result.get("warnings") or []:
            self._say(f"  警告: {warning}")
        stages = result.get("stages") or {}
        if stages:
            self._say("  工程ごとの時間: " + stage_summary(stages))
        self._say("== 発話（同じ話者が続く区間をまとめたもの）")
        turns = result.get("turns") or []
        for turn in turns:
            self._say("  " + turn_line(turn))
        if not turns:
            self._say("  （文字は出ませんでした）")

    def toggle_diarization(self) -> None:
        engine = self._host.state()["engine"]
        on = not bool(engine.get("diarization"))
        self._host.set_diarization(on)
        self._say(f"話者分離を {'ON' if on else 'OFF'} にして読み直しています…")
        self._wait_ready()

    def toggle_voiceprint(self) -> None:
        engine = self._host.state()["engine"]
        on = not bool(engine.get("voiceprint"))
        self._host.set_voiceprint(on)
        self._say(f"声紋識別を {'ON' if on else 'OFF'} にして読み直しています…")
        self._wait_ready()

    def toggle_der_profile(self) -> None:
        engine = self._host.state()["engine"]
        on = not bool(engine.get("der_profile"))
        self._host.set_der_profile(on)
        self._say(f"会議向け閾値を {'ON' if on else 'OFF'} にして読み直しています…")
        self._wait_ready()

    def label_last(self) -> None:
        """Name the last file or live segment (Phase 20 voiceprint)."""
        name = self._ask("表示名: ").strip()
        if not name:
            self._say("名前が空です。")
            return
        state = self._host.state()
        segs = []
        file_job = state.get("file") or {}
        live = None
        if file_job.get("segments"):
            segs = file_job.get("segments") or []
        else:
            try:
                live = self._host.live_state(0, 0)
                segs = live.get("segments") or []
            except Exception:  # noqa: BLE001
                segs = []
        if not segs:
            self._say("名前を付ける発話がありません。")
            return
        last = segs[-1]
        t0 = last.get("speech_t0", last.get("start", 0))
        t1 = last.get("speech_t1", last.get("end", 0))
        result = self._host.label_speaker(float(t0), float(t1), name, name)
        self._say(
            f"登録しました（{name}、relabel {result.get('relabel', 0)}）"
        )

    def reject_last(self) -> None:
        """直前の発話はこの人ではない（声紋の負例）。"""
        name = self._ask("この人ではない名前: ").strip()
        if not name:
            self._say("名前が空です。")
            return
        span = self._last_speech_span()
        if span is None:
            self._say("対象の発話がありません。")
            return
        t0, t1 = span
        result = self._host.reject_speaker(float(t0), float(t1), name)
        self._say(
            f"負例にしました（{name}、relabel {result.get('relabel', 0)}）"
        )

    def enroll_file(self) -> None:
        """Pre-enroll a speaker from a WAV / audio file."""
        path_text = self._ask("音声ファイルのパス: ").strip().strip('"')
        if not path_text:
            self._say("パスが空です。")
            return
        name = self._ask("表示名: ").strip()
        if not name:
            self._say("名前が空です。")
            return
        result = self._host.enroll_file(Path(path_text), name, name)
        sec = result.get("seconds")
        extra = f"、{sec} 秒" if sec is not None else ""
        self._say(f"事前登録しました（{name}{extra}）")

    def enroll_mic(self) -> None:
        """Record 20 s from the mic and pre-enroll."""
        name = self._ask("表示名: ").strip()
        if not name:
            self._say("名前が空です。")
            return
        self._say("マイクで 20 秒録音します。話してください…")
        result = self._host.enroll_from_mic(
            name, seconds=20.0, device=self._mic
        )
        sec = result.get("seconds")
        extra = f"、{sec} 秒" if sec is not None else ""
        self._say(f"事前登録しました（{name}{extra}）")

    def _last_speech_span(self) -> tuple[float, float] | None:
        segs: list[dict[str, Any]] = []
        file_job = self._host.state().get("file") or {}
        if file_job.get("segments"):
            segs = list(file_job.get("segments") or [])
        else:
            try:
                live = self._host.live_state(0, 0)
                segs = list(live.get("segments") or [])
            except Exception:  # noqa: BLE001
                segs = []
        if not segs:
            return None
        last = segs[-1]
        t0 = last.get("speech_t0", last.get("start", 0))
        t1 = last.get("speech_t1", last.get("end", 0))
        return float(t0), float(t1)

    def relabel_file(self) -> None:
        raw = self._ask("話者数（0 = 自動）: ").strip()
        try:
            n = int(raw or "0")
        except ValueError:
            self._say("数字を入れてください。")
            return
        run = self._host.relabel_file(n)
        self._say(f"== 話者を振り直しました（{'自動' if n == 0 else f'{n} 人指定'} → {run.get('speakers')} 人）")
        for turn in run.get("turns") or []:
            self._say("  " + turn_line(turn))

    # --- マイク ---------------------------------------------------------------------

    def choose_mic(self) -> None:
        audio = self._host.system().get("audio") or {}
        devices = audio.get("devices") or []
        if not devices:
            self._say(f"マイクを使えません: {audio.get('reason') or audio.get('error') or '不明'}")
            return
        for device in devices:
            mark = "（既定）" if device.get("is_default") else ""
            self._say(f"  {device['index']}: {device['name']} [{device.get('host_api', '')}]{mark}")
        raw = self._ask("マイクの番号（Enter で既定のマイク）: ").strip()
        if not raw:
            self._mic = None
        elif raw.isdigit() and any(device["index"] == int(raw) for device in devices):
            self._mic = int(raw)
        else:
            self._say("その番号のマイクはありません。")
            return
        self._say(f"マイク: {self._mic_name()}")

    def mic_test(self) -> None:
        self._say(f"マイクテスト（{self._mic_name()}）。文字起こしはしません。Enter で終わります。")
        self._host.start_mictest(self._mic)
        quiet_since: float | None = None
        try:
            while self._keys.poll() is None:
                state = self._host.live_state()
                level = state.get("level") or {}
                quiet_since, warning = level_warning(level, quiet_since)
                error = (state.get("mictest") or {}).get("error")
                if error:
                    self._end_status()
                    self._say(f"マイクが止まりました: {error}")
                    break
                self._status(meter(level) + (f"  {warning}" if warning else ""))
                self._sleep(self._interval)
        finally:
            self._host.stop_mictest()
            self._end_status()

    def live(self) -> None:
        if not self._wait_ready():
            return
        self._say(f"リアルタイム文字起こし（{self._mic_name()}）。確定した発話から順に出ます（1 窓 30 秒ごと）。")
        self._say("Enter で停止、p で一時停止 / 再開。")
        self._host.start_live(self._mic)
        printed = 0
        stopping = False
        try:
            while True:
                key = None if stopping else self._keys.poll()
                if key == "p":
                    state = self._host.live_state(10**9, 10**9)
                    (self._host.resume_live if state.get("paused") else self._host.pause_live)()
                elif key == "\n":  # ほかのキーは無視する（誤って止めない）
                    self._host.stop_live()
                    stopping = True
                state = self._host.live_state(10**9, printed)
                stable = int(state.get("turns_stable") or 0)
                for turn in (state.get("turns") or [])[: max(0, stable - printed)]:
                    self._end_status()
                    self._say("  " + turn_line(turn))
                printed = max(printed, stable)
                if state.get("state") in ("done", "failed"):
                    break
                self._status(live_status(state))
                self._sleep(self._interval)
        except KeyboardInterrupt:
            self._end_status()
            self._say("停止しています（残りを処理します）…")
            try:
                self._host.stop_live()
            except BusyError:
                pass
            while self._host.live_state().get("state") not in ("done", "failed"):
                self._sleep(self._interval)
            state = self._host.live_state(10**9, printed)
            for turn in state.get("turns") or []:
                self._say("  " + turn_line(turn))
        self._end_status()
        self._report_live(state)

    def _report_live(self, state: dict[str, Any]) -> None:
        if state.get("state") == "failed":
            self._say(f"失敗しました: {state.get('error')}")
        runs = [run for run in self._host.state()["runs"] if run.get("kind") == "live"]
        if not runs:
            return
        run = runs[-1]
        verdict = run.get("verdict") or {}
        self._say(
            f"== 結果: 受け取った音声 {seconds_text(run.get('heard_seconds'))}・処理 RTF {run.get('compute_rtf', '-')}"
            f"・最大の遅れ {seconds_text(run.get('max_lag_seconds'))}・取りこぼし {seconds_text(run.get('dropped_seconds'))}"
        )
        if verdict.get("ok"):
            self._say("  この PC は実時間に追いつきました。")
        elif verdict:
            self._say("  この PC では実時間に追いついていません: " + "、".join(verdict.get("reasons") or []))

    # --- エンジン・レポート -------------------------------------------------------------

    def switch_device(self) -> None:
        import os

        ov = os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
        choices = ("AUTO", "GPU", "CPU") if ov else ("CPU",)
        prompt = "ASR 実行（" + " / ".join(choices) + "）: "
        if not ov:
            self._say("製品既定は CPU。GPU/AUTO は SHERPA_ONNX_OPENVINO=1 のときのみ有効です。")
        raw = self._ask(prompt).strip().upper() or "CPU"
        if raw not in choices:
            self._say("、".join(choices) + " のどれかを入れてください。")
            return
        self._host.load(raw)  # 読み込みは裏で進む（すぐ戻る）
        self._wait_ready()

    def choose_dictionary(self) -> None:
        info = self._host.dictionary_state()
        if info.get("unsupported"):
            self._say("このエンジンは用語辞書に対応していません。")
            return
        if info.get("enabled"):
            self._say(f"使用中: {info.get('path')}（用語 {info.get('terms')}・ホットワード {info.get('hotwords')}）")
        raw = self._ask(
            "辞書ファイル（.json / .csv / .tsv）のパス、+ で直接入力（空 Enter で戻る、- で解除）: "
        ).strip().strip('"').strip("'")
        if not raw:
            return
        fmt = "auto"
        if raw == "-":
            content = None
        elif raw == "+":
            self._say("1 行に 1 語。CSV なら「用語,読み,別名1|別名2」。空行で終わり。")
            lines: list[str] = []
            while True:
                line = self._ask("> ")
                if not line.strip():
                    break
                lines.append(line)
            if not lines:
                return
            content = "\n".join(lines)
        else:
            path = Path(raw)
            if not path.is_file():
                self._say(f"ファイルがありません: {path}")
                return
            content = path.read_text(encoding="utf-8-sig")
            fmt = {".json": "json", ".csv": "csv", ".tsv": "tsv"}.get(path.suffix.lower(), "auto")
        score_raw = self._ask("ホットワードの強さ（空 Enter で 4、0 で置換のみ）: ").strip()
        try:
            score = float(score_raw) if score_raw else None
            self._host.set_dictionary(content, score, fmt)
        except ValueError as exc:
            self._say(str(exc))
            return
        if self._wait_ready():
            info = self._host.dictionary_state()
            self._say("辞書なし" if not info.get("enabled") else f"適用しました（用語 {info.get('terms')}・ホットワード {info.get('hotwords')}）")

    def save_report(self) -> None:
        include = self._ask("文字起こしの本文も含めますか？（y / Enter でいいえ）: ").strip().lower() == "y"
        path = save_report(self._host, self._report_dir or default_report_dir(), include_text=include)
        self._say(f"保存しました: {path}")
        if not include:
            self._say("（本文は含めていません。環境・読み込み時間・RTF・工程ごとの時間・警告が入ります）")

    def engine_line(self) -> str:
        return engine_text(self._host.state()["engine"])

    def _wait_ready(self) -> bool:
        """エンジンの読み込みを待つ。失敗したら偽。"""
        while True:
            engine = self._host.state()["engine"]
            if engine.get("ready"):
                self._end_status()
                self._say(f"エンジン: {self.engine_line()}")
                return True
            if not engine.get("loading"):
                self._end_status()
                self._say(f"エンジン: {self.engine_line()}（6 で読み込み直せます）")
                return False
            self._status(f"エンジン: {self.engine_line()}（Zipformer 読み込み中。Ctrl+C で戻る）")
            self._sleep(self._interval)

    def _mic_name(self) -> str:
        return "既定のマイク" if self._mic is None else f"マイク {self._mic}"

    # --- 出力 ---------------------------------------------------------------------

    def _say(self, text: str) -> None:
        self._out.write(text + "\n")
        self._out.flush()

    def _status(self, text: str) -> None:
        """同じ行を書き換える状態表示。"""
        padding = max(0, self._status_width - len(text))
        self._out.write("\r" + text + " " * padding)
        self._out.flush()
        self._status_width = len(text)

    def _end_status(self) -> None:
        if self._status_width:
            self._out.write("\r" + " " * self._status_width + "\r")
            self._out.flush()
            self._status_width = 0


# --- 表示の部品 -------------------------------------------------------------------


def describe_system(info: dict[str, Any]) -> list[tuple[str, str]]:
    """「この PC」の主な項目（コンソールに 1 行ずつ出す）。"""
    rows: list[tuple[str, str]] = []
    os_info = info.get("os") or {}
    cpu = info.get("cpu") or {}
    memory = info.get("memory") or {}
    rows.append(("OS", str(os_info.get("platform") or os_info.get("error") or "-")))
    rows.append(("コンピューター名", str(os_info.get("hostname") or "-")))
    rows.append(("CPU", f"{cpu.get('name') or '-'}（物理 {cpu.get('physical_cores') or '-'} / 論理 {cpu.get('logical_cores') or '-'}）"))
    rows.append(("メモリ", f"{_gib(memory.get('total_bytes'))}（空き {_gib(memory.get('available_bytes'))}）"))
    for index, adapter in enumerate(info.get("display_adapters") or [], start=1):
        if isinstance(adapter, dict):
            rows.append((f"ディスプレイ {index}", f"{adapter.get('name')}（ドライバ {adapter.get('driver_version') or '-'}、{adapter.get('driver_date') or '-'}）"))
    product = info.get("product") or {}
    if product:
        rows.append((
            "製品",
            f"{product.get('name') or 'sherpa-embed-asr'}（{product.get('asr') or 'zipformer-ja'}、"
            f"ASR {product.get('asr_default_device') or 'CPU'} 既定）",
        ))
        rows.append((
            "話者分離",
            "既定 OFF（--diarization で ON）"
            if product.get("diarization_default") is False
            else "-",
        ))
        rows.append((
            "声紋識別",
            "画面の v / 「声紋識別」で ON（登録した名前は会議をまたぐ）",
        ))
        rows.append((
            "会議向け閾値",
            "画面の p / 「会議向け閾値」で ON（change 0.40 / absorb 0.08）",
        ))
    openvino = info.get("openvino") or {}
    if openvino.get("error"):
        rows.append(("OpenVINO", str(openvino.get("error"))))
    elif not openvino.get("installed"):
        rows.append(("OpenVINO", str(openvino.get("reason") or "なし（CPU 既定）")))
    else:
        devices = openvino.get("devices") or []
        if not devices:
            version = openvino.get("version") or ""
            rows.append(("OpenVINO", f"あり{(' ' + version) if version else ''}（デバイスなし）"))
        else:
            for device in devices:
                rows.append(
                    (
                        f"OpenVINO {device.get('device')}",
                        str(device.get("full_device_name") or "あり"),
                    )
                )
        if product.get("openvino_ep_opt_in"):
            rows.append(("OpenVINO EP", "opt-in 有効（SHERPA_ONNX_OPENVINO=1）"))
        else:
            rows.append(("OpenVINO EP", "未有効（CPU 既定）"))
    onnxruntime = info.get("onnxruntime") or {}
    if onnxruntime.get("installed"):
        rows.append(("ONNX Runtime", ", ".join(onnxruntime.get("providers") or [])))
    python = info.get("python") or {}
    rows.append(("Python", f"{python.get('version') or '-'}{'（同梱）' if python.get('embedded') else ''}"))
    bundle = info.get("bundle") or {}
    paths = bundle.get("paths") or {}
    if paths.get("install_root"):
        rows.append(("配布フォルダ", str(paths["install_root"])))
    if paths.get("zipformer_model_dir"):
        rows.append(("Zipformer モデル", str(paths["zipformer_model_dir"])))
    if paths.get("vad_model"):
        rows.append(("VAD モデル", str(paths["vad_model"])))
    audio = info.get("audio") or {}
    rows.append(("マイク", f"{len(audio.get('devices') or [])} 個" if audio.get("available") else str(audio.get("reason") or "-")))
    return rows


def engine_kind_label(kind: Any) -> str:
    """``native`` → ``C++``、``python`` → ``Python``。"""
    if kind == "native":
        return "C++"
    if kind == "python":
        return "Python"
    return ""


def engine_flags(engine: dict[str, Any]) -> list[str]:
    """準備完了時の 1 行に付ける旗（実装・話者分離・閾値・声紋）。"""
    flags: list[str] = []
    kind = engine_kind_label(engine.get("engine_kind"))
    if kind:
        flags.append(kind)
    dia = engine.get("diarization")
    if dia is True:
        flags.append("話者分離 ON")
    elif dia is False:
        flags.append("話者分離 OFF")
    if engine.get("der_profile"):
        flags.append("会議向け閾値 ON")
    if engine.get("voiceprint"):
        flags.append("声紋 ON")
    return flags


def describe_engine(engine: dict[str, Any]) -> list[tuple[str, str]]:
    """環境タブ向けのいまのエンジン設定。"""
    kind = engine_kind_label(engine.get("engine_kind")) or "–"
    if engine.get("engine_kind") == "native":
        kind = "C++（native）"
    vp = engine.get("voiceprint_state") or {}
    profiles = vp.get("profiles") or []
    if not engine.get("voiceprint"):
        vp_text = "OFF"
    elif vp.get("available") is False and vp.get("reason"):
        vp_text = f"ON（使えていません: {vp.get('reason')}）"
    else:
        n = len(profiles)
        vp_text = f"ON（登録 {n} 人）"
    der = (
        "ON（change 0.40 / absorb 0.08）"
        if engine.get("der_profile")
        else "OFF"
    )
    return [
        ("実装", kind),
        ("話者分離", "ON" if engine.get("diarization") else "OFF"),
        ("会議向け閾値", der),
        ("声紋識別", vp_text),
    ]


def engine_text(engine: dict[str, Any]) -> str:
    """エンジンの状態の 1 行（``EngineHost.state()["engine"]`` から）。"""
    if engine.get("error"):
        return f"読み込みに失敗しました: {engine['error']}"
    if engine.get("loading"):
        return f"読み込み中（{engine.get('requested_device')}、{seconds_text(engine.get('load_elapsed'))}）"
    if engine.get("ready"):
        flags = engine_flags(engine)
        tail = ("、" + "、".join(flags)) if flags else ""
        return (
            f"準備完了（ASR: {engine.get('asr_device')}、"
            f"読み込み {seconds_text(engine.get('load_seconds'))}{tail}）"
        )
    return "未読み込み"


def stage_summary(stages: dict[str, Any]) -> str:
    """工程ごとの時間（``ASR 1.2 秒、話者分離 0.4 秒、…、ASR の回数 3``）。"""
    parts = [f"{label} {seconds_text(stages[key])}" for key, label in STAGE_LABELS.items() if key in stages]
    parts += [f"{label} {int(stages[key])}" for key, label in COUNT_LABELS.items() if key in stages]
    return "、".join(parts)


def save_report(host: EngineHost, folder: Path, *, include_text: bool = False, path: Path | None = None) -> Path:
    """レポートを ``folder/asr-bench-<PC 名>-<日時>.json``（または ``path``）に保存する。"""
    report = host.report(include_text=include_text)
    if path is None:
        path = folder / default_report_name(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def default_report_name(report: dict[str, Any]) -> str:
    host = str(((report.get("system") or {}).get("os") or {}).get("hostname") or "pc")
    return f"asr-bench-{_safe(host)}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.json"


def turn_line(turn: dict[str, Any]) -> str:
    speaker = turn.get("speaker_name") or turn.get("speaker") or "話者なし"
    status = turn.get("speaker_status") or ""
    mark = {"identified": "確定", "unidentifiable": "保留", "unknown": "不明"}.get(
        status, ""
    )
    if mark:
        speaker = f"{speaker}[{mark}]"
    overlap = "（重なり）" if turn.get("overlapped") else ""
    return f"[{clock(turn.get('start'))} - {clock(turn.get('end'))}] {speaker}: {turn.get('text', '')}{overlap}"


def meter(level: dict[str, Any]) -> str:
    """``[#######-----] RMS -23.4 dBFS / ピーク -10.2 dBFS``。"""
    rms = level.get("rms_dbfs")
    peak = level.get("peak_dbfs")
    if rms is None or level.get("age_seconds") is None:
        return "[" + "-" * _METER_WIDTH + "] 音を待っています…"
    filled = round(_METER_WIDTH * min(1.0, max(0.0, (float(rms) - _METER_FLOOR) / -_METER_FLOOR)))
    bar = "#" * filled + "-" * (_METER_WIDTH - filled)
    return f"[{bar}] RMS {float(rms):6.1f} dBFS / ピーク {float(peak or rms):6.1f} dBFS"


def live_status(state: dict[str, Any]) -> str:
    status = state.get("status") or {}
    shedding = state.get("shedding_level") or 0
    parts = [
        "一時停止中" if state.get("paused") else ("停止中…" if state.get("state") == "stopping" else "文字起こし中"),
        f"経過 {clock(state.get('elapsed_seconds'))}",
        f"遅れ {seconds_text(state.get('lag_seconds'))}",
        f"未処理 {seconds_text(status.get('backlog_seconds'))}",
        f"縮退 {_SHEDDING[shedding] if shedding < len(_SHEDDING) else shedding}",
    ]
    level = state.get("level") or {}
    if level.get("rms_dbfs") is not None and level.get("age_seconds") is not None:
        parts.append(f"入力 {float(level['rms_dbfs']):.0f} dBFS")
    speakers = state.get("speakers")
    if speakers:
        parts.append(f"話者 {speakers}")
    identified = state.get("identified_segments")
    if identified:
        parts.append(f"声紋確定 {identified}")
    return "  ".join(parts)


def clock(seconds: Any) -> str:
    value = max(0.0, float(seconds or 0.0))
    hours, rest = divmod(value, 3600)
    minutes, secs = divmod(rest, 60)
    text = f"{int(minutes):02d}:{secs:04.1f}"
    return f"{int(hours)}:{text}" if hours else text


def level_warning(level: dict[str, Any], quiet_since: float | None) -> tuple[float | None, str]:
    rms = level.get("rms_dbfs")
    peak = level.get("peak_dbfs")
    if level.get("age_seconds") is None or rms is None:
        return quiet_since, ""
    now = time.monotonic()
    if float(rms) < _QUIET_DBFS:
        quiet_since = quiet_since or now
        if now - quiet_since >= _QUIET_SECONDS:
            return quiet_since, "音がほとんど届いていません（マイクの選択と音量を確認）"
    else:
        quiet_since = None
    if peak is not None and float(peak) > -1.0:
        return quiet_since, "音割れしています（マイクの音量を下げる）"
    return quiet_since, ""


def seconds_text(value: Any) -> str:
    return "-" if value is None else f"{float(value):.1f} 秒"


def _gib(value: Any) -> str:
    return "-" if not value else f"{float(value) / 1024**3:.1f} GB"


def _safe(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_" else "_" for char in text)[:40] or "pc"


def segment_line(segment: dict[str, Any]) -> str:
    """区間 1 行（声紋の確定 / 保留 / 不明を turn_line と同じ印で）。"""
    return turn_line(segment)


def default_report_dir() -> Path:
    from whisper_diarization_suite.paths import install_root

    return install_root() / "reports"


def run_console(device: str = "AUTO", host: EngineHost | None = None) -> int:
    """コンソール版を動かす（``asr-bench --console``）。終わったらモデルを解放する。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(errors="replace")  # 端末の文字コードに無い文字で落ちない
            except (OSError, ValueError):
                pass
    # 画面を見ていなくてもマイクを止めない（ブラウザ版の「閉じたら止める」は使わない）。
    engine = host or EngineHost(idle_stop_seconds=float("inf"))
    try:
        return ConsoleApp(engine).run(device)
    finally:
        exit_if_not_released(engine.close())
