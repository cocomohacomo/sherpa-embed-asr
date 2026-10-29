"""ウィンドウ版で、wxPython より先にエンジンのネイティブ ライブラリを読み込む。

Windows では、同じ名前の DLL（``msvcp140.dll`` など）は、プロセスで最初に読まれた
1 つが使い回される。wxPython の wheel は自分用の少し古い Visual C++ ランタイムを
同梱しているので、wx を先に読むとそれが使われ、後から読む onnxruntime の DLL の
初期化が失敗する（``DLL load failed ... DLL initialization routine failed``）。
文字起こしライブラリと同じ順（エンジンが先）になるよう、wx の前に読み込んでおく。
ライブラリ本体はこのモジュールを使わない（ウィンドウ版だけの事情）。
"""

from __future__ import annotations

import importlib
import logging

_log = logging.getLogger(__name__)

# 新しい Visual C++ ランタイムを要るもの（読み込めない環境では飛ばす）。
ENGINE_LIBRARIES = ("onnxruntime", "openvino")


def preload_engine_libraries() -> list[str]:
    """読み込めたものの名前を返す。入っていないものは飛ばす（エンジンの読み込みで報告される）。"""
    loaded = []
    for name in ENGINE_LIBRARIES:
        try:
            importlib.import_module(name)
        except ImportError as exc:
            _log.debug("先に読み込めない: %s（%s）", name, exc)
            continue
        loaded.append(name)
    return loaded
