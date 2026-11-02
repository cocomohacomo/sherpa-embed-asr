"""ウィンドウ版で、wxPython より先にエンジンのネイティブ ライブラリを読み込む。

Windows では、同じ名前の DLL（``msvcp140.dll`` / ``onnxruntime.dll`` など）は、
プロセスで最初に読まれた 1 つが使い回される。wxPython の wheel は自分用の少し
古い Visual C++ ランタイムを同梱しているので、wx を先に読むとそれが使われ、
後から読む onnxruntime の DLL の初期化が失敗する
（``DLL load failed ... DLL initialization routine failed``）。

sherpa-embed-asr では pip の ``onnxruntime`` を先に import すると、
``sherpa_onnx/lib/onnxruntime.dll`` と名前衝突する。そのため:

1. ``dll_guard.ensure_native_isolation`` で同梱 ORT をフルパス先読み
2. その後に（任意で）``openvino`` を読む（診断用。OV EP は opt-in）

ライブラリ本体はこのモジュールを使わない（ウィンドウ版だけの事情）。
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from pathlib import Path

_log = logging.getLogger(__name__)

# pip onnxruntime は読まない（sherpa 同梱 ORT と衝突するため）。
ENGINE_LIBRARIES = ("openvino",)


def preload_engine_libraries() -> list[str]:
    """読み込めたものの名前を返す。入っていないものは飛ばす。"""
    loaded: list[str] = []
    # Repo python/ on path for dll_guard (bench embed may already have it).
    root = os.environ.get("SHERPA_EMBED_ASR_ROOT") or os.environ.get(
        "WDS_INSTALL_ROOT"
    )
    if root:
        py = str(Path(root) / "python")
        if py not in sys.path:
            sys.path.insert(0, py)
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        status = ensure_native_isolation()
        if status.get("ort_pinned"):
            loaded.append("sherpa_onnx.onnxruntime")
    except Exception as exc:  # noqa: BLE001
        _log.debug("dll_guard 失敗: %s", exc)

    for name in ENGINE_LIBRARIES:
        # OV EP opt-in 時は NuGet runtime を先に載せる側に任せ、ここでは飛ばす。
        if (
            name == "openvino"
            and os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
        ):
            continue
        if name == "openvino":
            # Non-ASCII profile: Core() needs ASCII preload before import.
            try:
                from sherpa_embed_asr.openvino_win import ensure_openvino_runtime

                ensure_openvino_runtime()
            except Exception as exc:  # noqa: BLE001
                _log.debug("openvino_win 失敗: %s", exc)
        try:
            importlib.import_module(name)
        except ImportError as exc:
            _log.debug("先に読み込めない: %s（%s）", name, exc)
            continue
        loaded.append(name)
    return loaded
