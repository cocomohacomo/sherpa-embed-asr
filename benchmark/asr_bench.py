#!/usr/bin/env python3
"""sherpa-embed-asr benchmark entry (suite UI + Zipformer pipeline_factory).

Surfaces (same as whisper-diarization-suite):
  default     window (wxPython) → falls back to console
  --console   console menus
  --web       browser on 127.0.0.1
"""

from __future__ import annotations

import argparse
import os
import tempfile
import sys
from pathlib import Path

_BENCH = Path(__file__).resolve().parent
_ROOT = _BENCH.parent
# Prefer this repo's suite embed over any other whisper_diarization_suite on path.
sys.path[:] = [
    p
    for p in sys.path
    if "whisper-suite" not in p.replace("\\", "/")
]
for _p in (_BENCH, _ROOT / "python", _ROOT):
    sys.path.insert(0, str(_p))

# Distro / local root for models + configs
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))
os.environ.setdefault("OPENVINO_DISABLE_TELEMETRY", "1")

# Engine: auto (default: the C++ engine through the C ABI when its library
# is found, else python), native, or python (SimulateStreamingAsr, the
# reference). --engine wins over ASR_ENGINE; resolved here because the DLL
# setup below depends on it, and written back so the pipeline agrees.
for _i, _a in enumerate(sys.argv):
    if _a.startswith("--engine="):
        os.environ["ASR_ENGINE"] = _a.split("=", 1)[1]
    elif _a == "--engine" and _i + 1 < len(sys.argv):
        os.environ["ASR_ENGINE"] = sys.argv[_i + 1]
# Voiceprint: the C++ engine identifies natively (IdentifyingClusterer);
# resolve_engine falls back to Python / oed only without the library.
if "--voiceprint" in sys.argv:
    os.environ["ASR_ENABLE_DIARIZATION"] = "1"
    os.environ["ASR_VOICEPRINT"] = "1"
if "--der-profile" in sys.argv:
    os.environ["ASR_ENABLE_DIARIZATION"] = "1"
    os.environ["ASR_DER_PROFILE"] = "1"
try:
    from sherpa_embed_asr.native_engine import resolve_engine

    _kind, _why = resolve_engine(os.environ.get("ASR_ENGINE"), _ROOT)
except Exception as _exc:  # noqa: BLE001 — never block startup here
    _kind, _why = "python", f"auto: {_exc}"
os.environ["ASR_ENGINE"] = _kind
os.environ["ASR_ENGINE_REASON"] = _why
_NATIVE = _kind == "native"

# Pin VC++ + sherpa_onnx/lib/onnxruntime.dll by full path BEFORE any
# import onnxruntime / openvino (suite lesson: first same-named DLL wins).
# Native engine: skip it — sherpa_embed_asr.dll loads its own sherpa-onnx /
# onnxruntime from its folder, and the wheel's ORT must not load first.
if not _NATIVE:
    try:
        from sherpa_embed_asr.dll_guard import ensure_native_isolation

        ensure_native_isolation()
    except Exception:  # noqa: BLE001 — never block startup on diagnostics
        pass

# Sherpa OpenVINO ORT is opt-in (SHERPA_ONNX_OPENVINO=1). Default is CPU ORT.
# Do not preload pip OpenVINO *before* NuGet OV EP — ABI mismatch shows a
# Windows "entry point not found" dialog on onnxruntime_providers_openvino.dll.
_ov_opt_in = os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
if _ov_opt_in:
    try:
        from sherpa_embed_asr.sherpa_openvino import ensure_sherpa_openvino

        ensure_sherpa_openvino()
    except Exception:  # noqa: BLE001 — optional until rebuild lands
        pass
else:
    # Suite diagnostics / host_info: ASCII preload of pip openvino (safe with
    # CPU-only sherpa ORT pinned above; no OV provider DLL beside ORT).
    # When openvino/libs is already on an ASCII path this is a cheap WinDLL
    # pin (no ~200MB cache mirror). Non-ASCII installs junction/copy lazily.
    try:
        from sherpa_embed_asr.openvino_win import ensure_openvino_runtime

        ensure_openvino_runtime()
    except Exception:  # noqa: BLE001 — optional; requirements UI still reports
        pass
    try:
        from sherpa_embed_asr.sherpa_openvino import ensure_sherpa_openvino

        ensure_sherpa_openvino()  # no-op unless env set
    except Exception:  # noqa: BLE001
        pass


def _log_path() -> Path:
    """With the settings in the user folder (userdata.py): %LOCALAPPDATA%\\sherpa-embed-asr on Windows."""
    try:
        from whisper_diarization_suite.benchmark.userdata import user_dir

        return user_dir() / "bench-web.log"
    except Exception:  # noqa: BLE001 - the log must open even if the folder cannot be made
        root = Path(tempfile.gettempdir()) / "sherpa-embed-asr"
        root.mkdir(parents=True, exist_ok=True)
        return root / "bench-web.log"


def _env_given(name: str) -> bool:
    return bool(os.environ.get(name, "").strip())


def _saved_bool(settings, key: str):  # noqa: ANN001, ANN202
    value = settings.get(key) if settings is not None else None
    return value if isinstance(value, bool) else None


def _windowless_output() -> None:
    """pythonw.exe has no console (sys.stdout / stderr are None): write the
    output to a log file instead."""
    try:
        log = open(_log_path(), "w", encoding="utf-8", buffering=1)  # noqa: SIM115 - lives as long as the process
    except OSError:
        return
    sys.stdout = log
    sys.stderr = log


def _show_error(message: str) -> None:
    """Windowless start: nobody sees the log, so a failure gets a message box."""
    text = f"ベンチマークアプリを起動できませんでした。\n\n{message}\n\nログ: {_log_path()}"
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, text, "sherpa-embed-asr ベンチマーク", 0x10)
            return
        except Exception:  # noqa: BLE001
            pass
    print(text, file=sys.stderr, flush=True)


def _session_store(settings, args):  # noqa: ANN001
    """文字起こしの保存先（ユーザーフォルダの sessions）。設定を使わないとき・
    --no-save-transcripts のときは保存しない。"""
    if settings is None or getattr(args, "no_save_transcripts", False):
        return None
    try:
        from whisper_diarization_suite.benchmark.sessions import SessionStore
        from whisper_diarization_suite.benchmark.userdata import user_dir

        return SessionStore(user_dir() / "sessions")
    except Exception as exc:  # noqa: BLE001 - 保存できなくても起動する
        print(f"文字起こしの保存先を使えません: {exc}", file=sys.stderr)
        return None


# 保存したテキスト処理の版。既定を変えた項目は古い版の保存値を使わない。
TEXT_OPTIONS_REV = 2


def _saved_text_options(settings, explicit: dict[str, bool]) -> dict | None:  # noqa: ANN001
    """前回画面で選んだテキスト処理（コマンドライン・環境変数で指定した項目は除く）。"""
    saved = settings.get("text_options") if settings is not None else None
    if not isinstance(saved, dict):
        return None
    out = {k: v for k, v in saved.items() if k in explicit and not explicit[k]}
    if settings.get("text_options_rev") != TEXT_OPTIONS_REV:
        # 欠落ガードは既定 OFF だった頃の保存値（OFF）を引き継がない（既定 ON に変更）
        out.pop("deletion_guard", None)
    return out or None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="asr-bench",
        description="sherpa-embed-asr benchmark (suite UI, Zipformer ASR)",
    )
    parser.add_argument("--console", action="store_true", help="コンソール版")
    parser.add_argument("--web", action="store_true", help="ブラウザ版 (127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--asr-device",
        choices=("auto", "GPU", "CPU", "AUTO", "gpu", "cpu"),
        default=None,
        help="ASR 実行デバイス（既定: 前回画面で選んだもの、無ければ CPU。GPU/AUTO は SHERPA_ONNX_OPENVINO=1 時）",
    )
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--windowless", action="store_true",
                        help="コンソールなし（pythonw.exe、ベンチマーク起動.cmd）: 出力はログファイルへ、"
                        "起動の失敗はメッセージボックス、画面を閉じて 5 分で終了")
    parser.add_argument(
        "--engine",
        choices=("auto", "native", "python"),
        default=os.environ.get("ASR_ENGINE", "auto").strip().lower() or "auto",
        help="認識エンジン: auto（既定。C++ ライブラリがあれば native、無ければ python）/ "
        "native（C++ ライブラリ）/ python（参照実装）。ASR_ENGINE と同じ",
    )
    parser.add_argument(
        "--diarization",
        action="store_true",
        help="話者ラベル ON（configs/asr_diarization.json）。ライブラリ既定は OFF",
    )
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="話者ラベル OFF（既定。asr_default.json / CER 比較用）",
    )
    parser.add_argument(
        "--voiceprint",
        action="store_true",
        help="Phase 20 声紋識別 ON（native。無いとき Python / oed。話者分離も ON）",
    )
    parser.add_argument(
        "--der-profile",
        action="store_true",
        help="Phase 20 会議向け閾値 ON（asr_diarization_der.json。話者分離も ON）",
    )
    parser.add_argument(
        "--dictionary",
        metavar="JSON",
        help="用語辞書（suite 形式 [{term, reading, aliases}]）。既定: ASR_DICTIONARY → configs/terms.json",
    )
    parser.add_argument(
        "--hotwords-score",
        type=float,
        default=None,
        help="辞書の用語をデコーダで優先する強さ（既定 4。用語の長さで自動調整、0 = 置換のみ）",
    )
    parser.add_argument("--no-seibunka", action="store_true",
                        help="正文化 OFF（既定 ON。C++ エンジン・llama.cpp・models/lfm・models/seibunka が必要）")
    parser.add_argument("--correction", action="store_true", help="文脈補正 ON（LFM2.5 で聞き直して選ぶ）")
    parser.add_argument("--session-terms", action="store_true", help="会議の語の再投入 ON（文脈補正を含む）")
    parser.add_argument("--deletion-guard", action="store_true", help="欠落ガード ON（既定 ON。句が消えた確定をデコードし直す）")
    parser.add_argument("--no-deletion-guard", action="store_true", help="欠落ガード OFF")
    parser.add_argument("--no-save-transcripts", action="store_true",
                        help="文字起こし（編集と音声）をユーザーフォルダに保存しない")
    parser.add_argument("--no-user-settings", action="store_true",
                        help="ユーザーフォルダの設定（前回の画面の選択）を読まず、保存もしない")
    args = parser.parse_args(argv)
    if args.windowless:
        _windowless_output()
    # 画面で変えた設定はユーザーフォルダに保存し、次の起動で戻す（userdata.py）。
    # コマンドライン・環境変数で指定したものはそちらが優先。
    settings = None
    if not args.no_user_settings:
        try:
            from whisper_diarization_suite.benchmark.userdata import UserSettings

            settings = UserSettings()
        except Exception as exc:  # noqa: BLE001 - 設定が読めなくても起動する
            print(f"ユーザーフォルダの設定を使えません: {exc}", file=sys.stderr)
    text_explicit = {"seibunka": args.no_seibunka or _env_given("ASR_SEIBUNKA"),
                     "correction": args.correction or _env_given("ASR_CORRECTION"),
                     "session_terms": args.session_terms or _env_given("ASR_SESSION_TERMS"),
                     "deletion_guard": args.deletion_guard or args.no_deletion_guard or _env_given("ASR_DELETION_GUARD"),
                     "input_mode": _env_given("ASR_INPUT_MODE")}
    # text worker settings → env (zipformer_pipeline.resolve_text_options); the
    # screen can change them later
    if args.no_seibunka:
        os.environ["ASR_SEIBUNKA"] = "0"
    if args.no_deletion_guard:
        os.environ["ASR_DELETION_GUARD"] = "0"
    for flag, env in ((args.correction, "ASR_CORRECTION"), (args.session_terms, "ASR_SESSION_TERMS"),
                      (args.deletion_guard, "ASR_DELETION_GUARD")):
        if flag:
            os.environ[env] = "1"

    saved_device = settings.get("device") if settings is not None else None
    device = str(args.asr_device or (saved_device if isinstance(saved_device, str) else None) or "CPU").upper()
    if device not in ("AUTO", "GPU", "CPU"):
        device = "CPU"
    from zipformer_pipeline import zipformer_pipeline_factory
    from whisper_diarization_suite.benchmark.engine import EngineHost

    # ライブラリ仕様に合わせ話者分離は既定 OFF。ON は --diarization か
    # ASR_ENABLE_DIARIZATION=1（ランチャが明示設定した場合を含む）。
    # Web 版だけ話者分離と声紋を既定 ON（--no-diarization で両方 OFF）。
    dia_explicit = (args.no_diarization or args.diarization or args.voiceprint or args.der_profile
                    or _env_given("ASR_ENABLE_DIARIZATION"))
    if not dia_explicit and _saved_bool(settings, "diarization") is not None:
        enable_dia = bool(_saved_bool(settings, "diarization"))
        os.environ["ASR_ENABLE_DIARIZATION"] = "1" if enable_dia else "0"
    elif args.no_diarization:
        enable_dia = False
        os.environ["ASR_ENABLE_DIARIZATION"] = "0"
    elif args.diarization or args.voiceprint or args.der_profile:
        enable_dia = True
        os.environ["ASR_ENABLE_DIARIZATION"] = "1"
    elif args.web:
        enable_dia = True
        os.environ["ASR_ENABLE_DIARIZATION"] = "1"
    else:
        enable_dia = os.environ.get("ASR_ENABLE_DIARIZATION", "").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
    enable_vp = bool(args.voiceprint) or os.environ.get(
        "ASR_VOICEPRINT", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    if args.web and not args.no_diarization and not enable_vp:
        enable_vp = True
    if args.web and args.no_diarization and not args.voiceprint:
        enable_vp = False
    enable_der = bool(args.der_profile) or os.environ.get(
        "ASR_DER_PROFILE", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    if not dia_explicit and not _env_given("ASR_VOICEPRINT") and _saved_bool(settings, "voiceprint") is not None:
        enable_vp = bool(_saved_bool(settings, "voiceprint")) and enable_dia
    if not dia_explicit and not _env_given("ASR_DER_PROFILE") and _saved_bool(settings, "der_profile") is not None:
        enable_der = bool(_saved_bool(settings, "der_profile")) and enable_dia
    if enable_vp:
        os.environ["ASR_VOICEPRINT"] = "1"
    if enable_der:
        os.environ["ASR_DER_PROFILE"] = "1"

    saved_dict = settings.get("dictionary") if settings is not None else None
    if args.dictionary or args.hotwords_score is not None:
        from zipformer_pipeline import set_dictionary

        # Runtime setting: the web / console screens can replace it later.
        set_dictionary(args.dictionary, args.hotwords_score)
    elif isinstance(saved_dict, dict) and not _env_given("ASR_DICTIONARY"):
        from zipformer_pipeline import set_dictionary

        score = saved_dict.get("hotwords_score")
        score = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        path = saved_dict.get("path")
        if path and Path(str(path)).is_file():
            set_dictionary(str(path), score)
        elif saved_dict.get("cleared"):
            set_dictionary(None, score)

    def _factory(
        dev: str,
        enable_diarization: bool | None = None,
        enable_voiceprint: bool | None = None,
        der_profile: bool | None = None,
        text_options: dict | None = None,
    ):
        on = enable_dia if enable_diarization is None else enable_diarization
        vp = enable_vp if enable_voiceprint is None else enable_voiceprint
        der = enable_der if der_profile is None else der_profile
        return zipformer_pipeline_factory(
            dev,
            enable_diarization=on,
            enable_voiceprint=vp,
            der_profile=der,
            text_options=text_options,
        )

    host = EngineHost(
        pipeline_factory=_factory,
        diarization=enable_dia,  # 画面から ON / OFF を切り替えられる（読み直し）
        voiceprint=enable_vp,
        der_profile=enable_der,
        idle_stop_seconds=float("inf") if args.console else 60.0,
        text_options=_saved_text_options(settings, text_explicit),
        settings=settings,
        sessions=_session_store(settings, args),
    )

    if args.web:
        from whisper_diarization_suite.benchmark import serve

        return serve(
            port=args.port,
            device=device,
            open_browser=not args.no_browser,
            host=host,
            exit_when_unattended=300.0 if args.windowless else 0.0,
        )

    if args.console:
        from whisper_diarization_suite.benchmark.console import run_console

        return run_console(device=device, host=host)

    # Window default; any failure to open it (no wxPython, no display,
    # GuiUnavailableError) falls back to the console.
    try:
        from whisper_diarization_suite.benchmark.gui import run_gui
    except ImportError as exc:
        print(
            f"ウィンドウ版を開けないので、コンソール版で開きます（wxPython: {exc}）。",
            file=sys.stderr,
        )
    else:
        try:
            return run_gui(device=device, host=host)
        except Exception as exc:  # noqa: BLE001 — GuiUnavailableError or wx init
            print(
                f"ウィンドウを開けないので、コンソール版で開きます（{exc}）。",
                file=sys.stderr,
            )
    from whisper_diarization_suite.benchmark.console import run_console

    return run_console(device=device, host=host)

if __name__ == "__main__":
    if "--windowless" not in sys.argv:
        raise SystemExit(main())
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except BaseException as exc:  # noqa: BLE001 - no console: say it in a message box
        import traceback

        traceback.print_exc()
        _show_error(f"{type(exc).__name__}: {exc}")
        raise SystemExit(1) from exc
