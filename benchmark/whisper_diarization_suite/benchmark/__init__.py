"""ベンチマーク（動作条件の確認・速度の計測・スペック調査）のための、ブラウザで使う簡易文字起こしアプリ。

``wds bench``（配布フォルダでは ``wds-bench.cmd``）はコンソール版（``console``）。
HTTP もブラウザも使わず、コマンド プロンプトのメニューで操作する。
``wds bench --web``（``wds-bench-web.cmd``）はブラウザ版で、``127.0.0.1`` で待ち受ける
（実行機によってはブラウザからの接続が止められている）。どちらも同じ ``EngineHost`` で、
環境の確認・ファイルの文字起こし・マイクのリアルタイム文字起こしを行い、
結果をレポート（JSON）に保存する。追加の依存は無い。
"""

from __future__ import annotations

from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost
from whisper_diarization_suite.benchmark.server import DEFAULT_PORT, make_server, serve
from whisper_diarization_suite.benchmark.sysinfo import collect_system_info

__all__ = [
    "DEFAULT_PORT",
    "BusyError",
    "EngineHost",
    "collect_system_info",
    "make_server",
    "serve",
]
