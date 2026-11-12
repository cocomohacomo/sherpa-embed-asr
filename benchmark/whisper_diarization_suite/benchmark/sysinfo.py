"""稼働 PC のスペックと、エンジンの動作環境を集める（標準ライブラリだけ）。

どの項目も、取れなければ ``None`` か ``error`` を入れて続ける。1 項目の
失敗で画面全体を止めない。psutil や wmic などの追加の依存・外部コマンドは使わない。
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.metadata
import importlib.util
import os
import platform
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

# バージョンを表示する配布物（Zipformer パス）。
PACKAGES = (
    "sherpa-onnx",
    "openvino",
    "onnxruntime",
    "numpy",
    "soundfile",
    "soxr",
    "sounddevice",
    "wxPython",
)
# OpenVINO のデバイスごとに読むプロパティ（無いものは飛ばす）。
_OV_PROPERTIES = (
    "FULL_DEVICE_NAME",
    "DEVICE_ARCHITECTURE",
    "DEVICE_TYPE",
    "GPU_DEVICE_TOTAL_MEM_SIZE",
    "GPU_EXECUTION_UNITS_COUNT",
    "OPTIMIZATION_CAPABILITIES",
)
# 「ディスプレイ アダプター」のデバイス クラス（ドライバの版を読む）。
_DISPLAY_CLASS = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"


def collect_system_info() -> dict[str, Any]:
    """画面とレポートに出す環境情報の全部。"""
    return {
        "product": _product_info(),
        "os": _guard(_os_info),
        "python": _guard(_python_info),
        "cpu": _guard(_cpu_info),
        "memory": _guard(_memory_info),
        "power": _guard(_power_info),
        "display_adapters": _guard(_display_adapters),
        "openvino": _guard(_openvino_info),
        "onnxruntime": _guard(_onnxruntime_info),
        "packages": _guard(_package_versions),
        "bundle": _guard(_bundle_info),
        "native_engine": _guard(_native_engine_found),
        "audio": _guard(_audio_info),
    }


def _product_info() -> dict[str, Any]:
    """sherpa-embed-asr 製品フラグ（Suite Whisper/GPU 前提と区別する）。"""
    ov_opt_in = os.environ.get("SHERPA_ONNX_OPENVINO", "").strip() == "1"
    return {
        "name": "sherpa-embed-asr",
        "asr": "zipformer-ja",
        "asr_default_device": "CPU",
        "openvino_ep_opt_in": ov_opt_in,
        "diarization_default": False,
        "asr_devices": (
            ["AUTO", "GPU", "CPU"] if ov_opt_in else ["CPU"]
        ),
    }


def _guard(work: Callable[[], Any]) -> Any:
    try:
        return work()
    except Exception as exc:  # noqa: BLE001 - 1 項目の失敗で全体を止めない
        return {"error": f"{type(exc).__name__}: {exc}"}


# --- OS / Python ------------------------------------------------------------


def _os_info() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "hostname": platform.node(),
    }


def _python_info() -> dict[str, Any]:
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        # 配布フォルダに同梱した embeddable Python か（``._pth`` が隣にある）。
        "embedded": _is_embedded_python(),
    }


# --- CPU / メモリ / 電源 -------------------------------------------------------


def _cpu_info() -> dict[str, Any]:
    return {
        "name": cpu_name(),
        "logical_cores": os.cpu_count(),
        "physical_cores": physical_cores(),
        "features": cpu_features(),
    }


# 見る命令（numpy の __cpu_features__ の名前 → 表示の名前）。
_CPU_FEATURES = {"AVX": "avx", "AVX2": "avx2", "AVX512F": "avx512f"}
# IsProcessorFeaturePresent の番号（winnt.h の PF_*_INSTRUCTIONS_AVAILABLE）。
_WINDOWS_FEATURES = {"avx": 39, "avx2": 40, "avx512f": 41}


def cpu_features() -> dict[str, bool | None]:
    """推論の速さに効く命令（AVX / AVX2 / AVX-512）。取れなければ None。

    numpy が CPUID で調べた結果を優先する（必須の依存なので、どの PC にもある）。
    Windows の ``IsProcessorFeaturePresent`` は古い Windows 10（1809 など）だと
    AVX2 のある CPU でも偽を返すので、真のときだけ信じる。
    """
    found = _numpy_cpu_features()
    if found is not None:
        return found
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        return {
            name: True if kernel32.IsProcessorFeaturePresent(code) else None
            for name, code in _WINDOWS_FEATURES.items()
        }
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("flags"):
                flags = set(line.split(":", 1)[1].split())
                return {name: name in flags for name in _WINDOWS_FEATURES}
    return {name: None for name in _WINDOWS_FEATURES}


def _numpy_cpu_features() -> dict[str, bool | None] | None:
    """numpy の実行時の CPU 判定（numpy 2 は ``numpy._core``、1.x は ``numpy.core``）。"""
    for module in ("numpy._core._multiarray_umath", "numpy.core._multiarray_umath"):
        try:
            features = getattr(importlib.import_module(module), "__cpu_features__", None)
        except ImportError:
            continue
        if isinstance(features, dict):
            return {name: bool(features[key]) if key in features else None for key, name in _CPU_FEATURES.items()}
    return None


def cpu_name() -> str | None:
    """CPU の製品名（例: ``13th Gen Intel(R) Core(TM) i5-1335U``）。"""
    if sys.platform == "win32":
        value = _registry_value(
            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString"
        )
        if value:
            return str(value).strip()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    return platform.processor() or None


def physical_cores() -> int | None:
    """物理コア数。取れなければ None。"""
    if sys.platform == "win32":
        return _windows_physical_cores()
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return None
    cores: set[tuple[str, str]] = set()
    package = core = ""
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines() + [""]:
        if not line.strip():
            if core:
                cores.add((package, core))
            package = core = ""
            continue
        key, _, value = line.partition(":")
        key = key.strip().lower()
        if key == "physical id":
            package = value.strip()
        elif key == "core id":
            core = value.strip()
    return len(cores) or None


def _windows_physical_cores() -> int | None:
    """``GetLogicalProcessorInformation`` の RelationProcessorCore を数える。"""

    class _Info(ctypes.Structure):
        # SYSTEM_LOGICAL_PROCESSOR_INFORMATION（x64 で 32 バイト）。
        _fields_ = [
            ("mask", ctypes.c_size_t),
            ("relationship", ctypes.c_int),
            ("reserved", ctypes.c_ulonglong * 2),
        ]

    kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
    size = ctypes.c_ulong(0)
    kernel32.GetLogicalProcessorInformation(None, ctypes.byref(size))
    if size.value == 0:
        return None
    count = size.value // ctypes.sizeof(_Info)
    buffer = (_Info * count)()
    if not kernel32.GetLogicalProcessorInformation(buffer, ctypes.byref(size)):
        return None
    return sum(1 for item in buffer if item.relationship == 0) or None


def _memory_info() -> dict[str, Any]:
    if sys.platform == "win32":
        return _windows_memory()
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            key, _, rest = line.partition(":")
            parts = rest.split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
        return {
            "total_bytes": values.get("MemTotal"),
            "available_bytes": values.get("MemAvailable"),
        }
    return {"total_bytes": None, "available_bytes": None}


def _windows_memory() -> dict[str, Any]:
    class _Status(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_ulong),
            ("load", ctypes.c_ulong),
            ("total_phys", ctypes.c_ulonglong),
            ("avail_phys", ctypes.c_ulonglong),
            ("total_page", ctypes.c_ulonglong),
            ("avail_page", ctypes.c_ulonglong),
            ("total_virtual", ctypes.c_ulonglong),
            ("avail_virtual", ctypes.c_ulonglong),
            ("avail_ext_virtual", ctypes.c_ulonglong),
        ]

    status = _Status()
    status.length = ctypes.sizeof(_Status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):  # type: ignore[attr-defined]
        return {"total_bytes": None, "available_bytes": None}
    return {
        "total_bytes": int(status.total_phys),
        "available_bytes": int(status.avail_phys),
        "load_percent": int(status.load),
    }


def _power_info() -> dict[str, Any] | None:
    """AC 電源かバッテリーか（ノート PC はバッテリーで GPU も遅くなる）。"""
    if sys.platform != "win32":
        return None

    class _Power(ctypes.Structure):
        _fields_ = [
            ("ac_line", ctypes.c_ubyte),
            ("battery_flag", ctypes.c_ubyte),
            ("battery_percent", ctypes.c_ubyte),
            ("saver", ctypes.c_ubyte),
            ("life_time", ctypes.c_ulong),
            ("full_life_time", ctypes.c_ulong),
        ]

    status = _Power()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):  # type: ignore[attr-defined]
        return None
    ac = {0: False, 1: True}.get(int(status.ac_line))
    percent = int(status.battery_percent)
    return {
        "ac_power": ac,
        "battery_percent": None if percent == 255 else percent,
        "battery_saver": bool(status.saver),
    }


# --- GPU（ドライバ・OpenVINO・ONNX Runtime） ------------------------------------


def _display_adapters() -> list[dict[str, Any]] | None:
    """ディスプレイ アダプターの名前とドライバの版（Windows のレジストリ）。

    OpenVINO が GPU を見ないとき、ドライバが古いかどうかをここで確かめる。
    """
    if sys.platform != "win32":
        return None
    import winreg

    adapters: list[dict[str, Any]] = []
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, _DISPLAY_CLASS) as root:
        index = 0
        while True:
            try:
                name = winreg.EnumKey(root, index)
            except OSError:
                break
            index += 1
            if not name.isdigit():
                continue
            try:
                with winreg.OpenKey(root, name) as key:
                    adapters.append(
                        {
                            "name": _query(key, "DriverDesc"),
                            "driver_version": _query(key, "DriverVersion"),
                            "driver_date": _query(key, "DriverDate"),
                            "provider": _query(key, "ProviderName"),
                        }
                    )
            except OSError:
                continue
    return [item for item in adapters if item["name"]]


def _query(key: Any, name: str) -> Any:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def _registry_value(path: str, name: str) -> Any:
    if sys.platform != "win32":
        return None
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, name)[0]
    except OSError:
        return None


def _openvino_info() -> dict[str, Any]:
    if importlib.util.find_spec("openvino") is None:
        # 製品 ASR は CPU 既定。未インストールは不足ではなく「この Python に無し」。
        reason = (
            "同梱 Python に openvino パッケージなし"
            "（システム pip にあっても別環境。ASR は CPU 既定で動作）"
            if _is_embedded_python()
            else "openvino パッケージなし（ASR は CPU 既定で動作）"
        )
        return {"installed": False, "devices": [], "reason": reason}
    # Windows + non-ASCII profile paths: Core() can throw empty RuntimeError
    # unless DLLs are preloaded from an ASCII cache (see openvino_win).
    try:
        from sherpa_embed_asr.openvino_win import probe_openvino_devices

        return probe_openvino_devices()
    except Exception as exc:  # noqa: BLE001 — fall back to direct Core()
        bootstrap_err = f"{type(exc).__name__}:{exc}"

    try:
        from openvino import Core

        core = Core()
        devices = []
        for device in core.available_devices:
            entry: dict[str, Any] = {"device": device}
            for prop in _OV_PROPERTIES:
                try:
                    value = core.get_property(device, prop)
                except Exception:  # noqa: BLE001 - デバイスに無いプロパティは飛ばす
                    continue
                entry[prop.lower()] = _plain(value)
            devices.append(entry)
        return {
            "installed": True,
            "devices": devices,
            "bootstrap_warning": bootstrap_err,
        }
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}:{exc}".rstrip(":") or "RuntimeError"
        return {
            "installed": True,
            "devices": [],
            "error": f"{msg}; bootstrap={bootstrap_err}",
        }


def _plain(value: Any) -> Any:
    """JSON にできる形へ（OpenVINO の列挙型やリストなど）。"""
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return str(value)


def _onnxruntime_info() -> dict[str, Any]:
    if importlib.util.find_spec("onnxruntime") is None:
        return {"installed": False}
    import onnxruntime

    return {
        "installed": True,
        "device": onnxruntime.get_device(),
        "providers": list(onnxruntime.get_available_providers()),
    }


# --- 配布物・音声 ---------------------------------------------------------------


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _native_engine_found() -> bool:
    """The C++ engine library is there (the bench then needs no sherpa-onnx wheel)."""
    from sherpa_embed_asr.native_engine import resolve_engine
    from whisper_diarization_suite.paths import install_root

    return resolve_engine(None, install_root())[0] == "native"


def _bundle_info() -> dict[str, Any]:
    from whisper_diarization_suite.embed import describe_bundle, validate_embed_bundle
    from whisper_diarization_suite.paths import install_root

    root = install_root()
    disk = shutil.disk_usage(root) if root.exists() else None
    return {
        "paths": describe_bundle(),
        "missing": validate_embed_bundle(None),
        "compile_caches": [],
        "disk_free_bytes": None if disk is None else disk.free,
    }


def _is_embedded_python() -> bool:
    """True when ``sys.executable`` is the distro embeddable CPython."""
    return any(Path(sys.executable).parent.glob("python*._pth"))


def _missing_sounddevice_reason() -> str:
    """Explain missing sounddevice with the running interpreter (embed mismatch)."""
    exe = sys.executable
    if _is_embedded_python():
        return (
            "sounddevice が同梱 Python に入っていません"
            f"（起動中: {exe}）。"
            "システム Python の pip にあっても別環境です。"
            "配布を作り直すか、この python.exe へ "
            "pip install sounddevice してください。"
        )
    return (
        "sounddevice がインストールされていません"
        f"（起動中: {exe}）。pip install sounddevice してください。"
    )


def _audio_info() -> dict[str, Any]:
    if importlib.util.find_spec("sounddevice") is None:
        return {
            "available": False,
            "reason": _missing_sounddevice_reason(),
            "devices": [],
        }
    from whisper_diarization_suite.audio.capture import list_input_devices

    try:
        devices = list_input_devices()
    except Exception as exc:  # noqa: BLE001 - PortAudio の失敗も表示に回す
        return {"available": False, "reason": str(exc), "devices": []}
    # list_input_devices() may return dicts (Zipformer shim) or objects (suite).
    normalized = []
    for device in devices:
        if isinstance(device, dict):
            normalized.append(
                {
                    "index": device.get("index"),
                    "name": device.get("name"),
                    "host_api": device.get("host_api"),
                    "channels": device.get("channels"),
                    "default_rate": device.get("default_samplerate")
                    or device.get("default_rate"),
                    "is_default": device.get("is_default", False),
                }
            )
        else:
            normalized.append(
                {
                    "index": device.index,
                    "name": device.name,
                    "host_api": getattr(device, "host_api", None),
                    "channels": device.channels,
                    "default_rate": device.default_rate,
                    "is_default": device.is_default,
                }
            )
    return {
        "available": bool(normalized),
        "reason": None if normalized else "録音できるデバイスがありません。",
        "devices": normalized,
    }
