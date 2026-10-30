"""動作条件の判定（集めた環境情報と、動かすのに要るスペックを突き合わせる）。

``collect_system_info()`` の結果だけを見る純粋な関数なので、テストでは
好きな環境を辞書で渡せる。項目ごとに次のどれかを付ける。

- ``ok``: 条件を満たす。
- ``fail``: 必須の条件を満たさない（動かない、または GPU が使えない）。
- ``warn``: 推奨の条件を満たさない（動くが、実時間に追いつかないことがある）。
- ``unknown``: 情報が取れず判定できない。
- ``skip``: この PC には当てはまらない（例: Intel GPU が無いのでドライバの版は見ない）。

``required`` が真の項目が ``fail`` なら全体も ``fail``。必要な値はこのモジュールの
定数に集めてあり、画面とレポートにはその文言をそのまま出す。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

# OpenVINO の GPU プラグインが要る Intel Graphics ドライバ（README「開発機で GPU を出させる」）。
# これより古いと openvino_intel_gpu_plugin.dll が error 127 で読めない。
MIN_INTEL_DRIVER = (31, 0, 101, 2145)
# asr-sherpa-lfm 目標機: i5-10310U / ~3.8 GB。OS 可視量で判定。
MIN_MEMORY_GIB = 3.2
# 読み込み時に空いていてほしいメモリ（Zipformer INT8 + VAD）。
MIN_AVAILABLE_GIB = 1.0
# リアルタイム向け物理コア数（推奨）。
MIN_PHYSICAL_CORES = 2
# コンパイルキャッシュと録音のためのディスクの空き。
MIN_DISK_FREE_GIB = 2.0
# Windows 10 の最初のビルド。
MIN_WINDOWS_BUILD = 10240
MIN_PYTHON = (3, 10)
# asr-sherpa-lfm Zipformer path（Whisper openvino-genai は不要）。
# openvino は推奨（製品既定 EP）だが、CPU ONNX フォールバック可のため必須にしない。
MIN_PACKAGES: dict[str, tuple[int, ...]] = {
    "sherpa-onnx": (1, 10),
    "numpy": (),
    "soundfile": (),
}
# 推奨パッケージ（不足は warn）。
RECOMMENDED_PACKAGES: dict[str, tuple[int, ...]] = {
    "openvino": (),
    "onnxruntime": (1, 17),
}
_GIB = 1024**3


@dataclass(frozen=True)
class Check:
    """動作条件の 1 項目。"""

    id: str
    label: str
    required: bool  # 真なら必須、偽なら推奨
    expected: str  # 必要なスペック（画面に出す文言）
    actual: str  # この PC の値
    status: str  # ok / fail / warn / unknown / skip
    advice: str = ""  # 満たさないときの対処

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_requirements(info: Mapping[str, Any]) -> dict[str, Any]:
    """環境情報から、動作条件の一覧と全体の判定を作る。"""
    checks = [
        _os(info),
        _python(info),
        _packages(info),
        _bundle(info),
        _memory(info),
        _intel_gpu(info),
        _driver(info),
        _openvino_gpu(info),
        _cpu_features(info),
        _cores(info),
        _available_memory(info),
        _disk(info),
        _microphone(info),
        _power(info),
    ]
    failed = [check for check in checks if check.status == "fail" and check.required]
    short = [check for check in checks if check.status in ("fail", "warn")]
    overall = "fail" if failed else "warn" if short else "ok"
    return {
        "overall": overall,
        "summary": _summary(failed, [check for check in short if check not in failed]),
        "missing_required": [check.label for check in failed],
        "shortfalls": [check.label for check in short],
        "checks": [check.to_dict() for check in checks],
    }


def _summary(failed: list[Check], below: list[Check]) -> str:
    if not failed and not below:
        return "動作に必要なスペックと推奨のスペックを満たしています。"
    parts = []
    if failed:
        parts.append("動作に必要なスペックが足りません: " + "、".join(check.label for check in failed) + "。")
    if below:
        lead = "推奨に届かない項目" if failed else "動きますが、推奨に届かない項目があります"
        parts.append(f"{lead}: " + "、".join(check.label for check in below) + "。")
    return "".join(parts)


# --- 個々の項目 ----------------------------------------------------------------


def _os(info: Mapping[str, Any]) -> Check:
    os_info = _part(info, "os")
    expected = "Windows 10 / 11（64 ビット）"
    if os_info is None:
        return Check("os", "OS", True, expected, "取得できません", "unknown")
    system = str(os_info.get("system") or "")
    machine = str(os_info.get("machine") or "")
    actual = str(os_info.get("platform") or f"{system} {machine}").strip()
    if system != "Windows":
        return Check(
            "os", "OS", True, expected, actual, "warn",
            "製品の対象は Windows です（この OS では開発・試験だけ）。",
        )
    if machine.upper() not in ("AMD64", "X86_64"):
        return Check("os", "OS", True, expected, actual, "fail", "64 ビット（x64）の Windows が要ります。")
    build = _windows_build(str(os_info.get("version") or ""))
    if build is not None and build < MIN_WINDOWS_BUILD:
        return Check("os", "OS", True, expected, actual, "fail", "Windows 10 以降へ更新してください。")
    return Check("os", "OS", True, expected, actual, "ok")


def _python(info: Mapping[str, Any]) -> Check:
    python = _part(info, "python")
    expected = "Python 3.10 以上（配布フォルダには 3.12 を同梱）"
    if python is None or not python.get("version"):
        return Check("python", "Python", True, expected, "取得できません", "unknown")
    version = str(python["version"])
    actual = version + ("（同梱）" if python.get("embedded") else "")
    if _version(version)[:2] < MIN_PYTHON:
        return Check("python", "Python", True, expected, actual, "fail", "配布フォルダの wds-bench.cmd から起動してください。")
    return Check("python", "Python", True, expected, actual, "ok")


def _packages(info: Mapping[str, Any]) -> Check:
    packages = _part(info, "packages")
    expected = "、".join(
        f"{name} {'.'.join(map(str, least))} 以上" if least else name for name, least in MIN_PACKAGES.items()
    )
    if packages is None:
        return Check("packages", "実行に要るパッケージ", True, expected, "取得できません", "unknown")
    problems = []
    for name, least in MIN_PACKAGES.items():
        found = packages.get(name)
        if not found:
            problems.append(f"{name} なし")
        elif least and _version(str(found)) < least:
            problems.append(f"{name} {found}（古い）")
    if problems:
        return Check(
            "packages", "実行に要るパッケージ", True, expected, "、".join(problems), "fail",
            "配布フォルダを作り直すか（scripts/build_dist.py）、pip install -e . を実行してください。",
        )
    actual = "、".join(f"{name} {packages.get(name)}" for name in MIN_PACKAGES)
    return Check("packages", "実行に要るパッケージ", True, expected, actual, "ok")


def _bundle(info: Mapping[str, Any]) -> Check:
    bundle = _part(info, "bundle")
    expected = "JA Zipformer INT8 と Silero VAD が models/ にある"
    if bundle is None:
        return Check("bundle", "モデルと配布物", True, expected, "取得できません", "unknown")
    missing = [str(item) for item in bundle.get("missing") or []]
    if missing:
        return Check(
            "bundle", "モデルと配布物", True, expected, "足りない: " + " / ".join(missing), "fail",
            "scripts/windows/fetch_models.ps1 を実行するか、配布セットの models/ を確認してください。",
        )
    return Check("bundle", "モデルと配布物", True, expected, "そろっています", "ok")


def _memory(info: Mapping[str, Any]) -> Check:
    memory = _part(info, "memory")
    expected = f"約 3.8 GB 機向け（OS から見える量で {MIN_MEMORY_GIB:g} GB 以上）"
    total = None if memory is None else memory.get("total_bytes")
    if not total:
        return Check("memory", "メモリ", True, expected, "取得できません", "unknown")
    actual = _gib(total)
    if total / _GIB < MIN_MEMORY_GIB:
        return Check(
            "memory", "メモリ", True, expected, actual, "fail",
            "低メモリ機向け設計です。他アプリを閉じてから再試行してください。",
        )
    return Check("memory", "メモリ", True, expected, actual, "ok")


def _intel_gpu(info: Mapping[str, Any]) -> Check:
    expected = "Intel の内蔵 GPU（Iris Xe / UHD / Arc）"
    adapters = info.get("display_adapters")
    if not isinstance(adapters, list):
        if _is_windows(info):
            return Check("gpu", "GPU", False, expected, "取得できません", "unknown")
        return Check("gpu", "GPU", False, expected, "Windows 以外では調べません", "skip")
    intel = _intel_adapters(adapters)
    if not intel:
        names = "、".join(str(item.get("name")) for item in adapters) or "なし"
        return Check(
            "gpu", "GPU", False, expected, names, "warn",
            "CPU で動きますが、実時間に追いつかないことがあります（ファイルの RTF で確かめてください）。",
        )
    return Check("gpu", "GPU", False, expected, "、".join(str(item.get("name")) for item in intel), "ok")


def _driver(info: Mapping[str, Any]) -> Check:
    least = ".".join(map(str, MIN_INTEL_DRIVER))
    expected = f"Intel Graphics ドライバ {least} 以上"
    label = "GPU ドライバ"
    adapters = info.get("display_adapters")
    intel = _intel_adapters(adapters) if isinstance(adapters, list) else []
    if not intel:
        return Check("gpu_driver", label, False, expected, "Intel GPU が無いので調べません", "skip")
    versions = [(str(item.get("driver_version") or ""), str(item.get("driver_date") or "")) for item in intel]
    actual = "、".join(f"{version or '不明'}（{date or '日付不明'}）" for version, date in versions)
    known = [_version(version) for version, _ in versions if version]
    if not known:
        return Check("gpu_driver", label, False, expected, actual, "unknown")
    if max(known) < MIN_INTEL_DRIVER:
        return Check(
            "gpu_driver", label, False, expected, actual, "warn",
            "古いドライバでは OpenVINO GPU が使えないことがあります（CPU ONNX フォールバック可）。",
        )
    return Check("gpu_driver", label, False, expected, actual, "ok")


def _openvino_gpu(info: Mapping[str, Any]) -> Check:
    expected = "OpenVINO が GPU を使える（デバイス一覧に GPU）"
    label = "OpenVINO の GPU"
    raw = info.get("openvino")
    openvino = _part(info, "openvino")
    if openvino is None:
        err = ""
        if isinstance(raw, Mapping):
            err = str(raw.get("error") or "")
        actual = f"取得できません: {err}" if err else "取得できません"
        advice = (
            "OpenVINO の初期化に失敗しています。ユーザー名に非 ASCII が含まれる環境では "
            "ASCII パスへの DLL プリロード（asr_sherpa_lfm.openvino_win）が必要です。"
            "それでも GPU が無いときは scripts/windows/enable_openvino_gpu_windows.py で "
            "OpenCL ICD 登録を確認してください。"
        )
        return Check("openvino_gpu", label, False, expected, actual, "unknown", advice)
    if not openvino.get("installed"):
        return Check("openvino_gpu", label, False, expected, "OpenVINO がありません", "fail")
    devices = [str(item.get("device")) for item in openvino.get("devices") or [] if isinstance(item, Mapping)]
    actual = "、".join(devices) or "なし"
    if any(device.startswith("GPU") for device in devices):
        return Check("openvino_gpu", label, False, expected, actual, "ok")
    adapters = info.get("display_adapters")
    intel = _intel_adapters(adapters) if isinstance(adapters, list) else []
    if intel:
        advice = (
            "Intel GPU はあるのに見えていません。ドライバを更新しても見えないときは、OpenCL の登録を"
            "確かめてください（scripts/windows/enable_openvino_gpu_windows.py）。それまでは CPU で動きます。"
        )
    else:
        advice = "CPU で動きます（実時間に追いつくかはファイルとリアルタイムで確かめてください）。"
    return Check("openvino_gpu", label, False, expected, actual, "warn", advice)


def _cpu_features(info: Mapping[str, Any]) -> Check:
    cpu = _part(info, "cpu")
    expected = "AVX2 に対応した x64 CPU"
    features = None if cpu is None else cpu.get("features")
    name = "" if cpu is None else str(cpu.get("name") or "")
    if not isinstance(features, Mapping) or features.get("avx2") is None:
        return Check("cpu", "CPU の命令", False, expected, name or "取得できません", "unknown")
    actual = f"{name}（AVX2 {'あり' if features.get('avx2') else 'なし'}）".strip()
    if not features.get("avx2"):
        return Check(
            "cpu", "CPU の命令", False, expected, actual, "warn",
            "AVX2 が無いと CPU での推論（話者分離、GPU が無いときの文字起こし）がかなり遅くなります。",
        )
    return Check("cpu", "CPU の命令", False, expected, actual, "ok")


def _cores(info: Mapping[str, Any]) -> Check:
    cpu = _part(info, "cpu")
    expected = f"物理 {MIN_PHYSICAL_CORES} コア以上"
    cores = None if cpu is None else cpu.get("physical_cores")
    logical = None if cpu is None else cpu.get("logical_cores")
    if not cores:
        return Check("cores", "CPU のコア数", False, expected, f"論理 {logical or '–'}", "unknown")
    actual = f"物理 {cores} / 論理 {logical or '–'}"
    if cores < MIN_PHYSICAL_CORES:
        return Check(
            "cores", "CPU のコア数", False, expected, actual, "warn",
            "リアルタイムでは文字起こしと話者分離が重なり、遅れが出やすくなります。",
        )
    return Check("cores", "CPU のコア数", False, expected, actual, "ok")


def _available_memory(info: Mapping[str, Any]) -> Check:
    memory = _part(info, "memory")
    expected = f"空き {MIN_AVAILABLE_GIB:g} GB 以上（調べたとき）"
    free = None if memory is None else memory.get("available_bytes")
    if free is None:
        return Check("memory_free", "メモリの空き", False, expected, "取得できません", "unknown")
    actual = _gib(free)
    if free / _GIB < MIN_AVAILABLE_GIB:
        return Check(
            "memory_free", "メモリの空き", False, expected, actual, "warn",
            "ほかのアプリ（ブラウザのタブなど）を閉じてから「再取得」してください。",
        )
    return Check("memory_free", "メモリの空き", False, expected, actual, "ok")


def _disk(info: Mapping[str, Any]) -> Check:
    bundle = _part(info, "bundle")
    expected = f"配布フォルダのドライブに空き {MIN_DISK_FREE_GIB:g} GB 以上"
    free = None if bundle is None else bundle.get("disk_free_bytes")
    if free is None:
        return Check("disk", "ディスクの空き", False, expected, "取得できません", "unknown")
    actual = _gib(free)
    if free / _GIB < MIN_DISK_FREE_GIB:
        return Check(
            "disk", "ディスクの空き", False, expected, actual, "warn",
            "GPU のコンパイルキャッシュを書けず、起動のたびに時間がかかることがあります。",
        )
    return Check("disk", "ディスクの空き", False, expected, actual, "ok")


def _microphone(info: Mapping[str, Any]) -> Check:
    audio = _part(info, "audio")
    expected = "録音できるマイクが 1 つ以上（リアルタイムに要る）"
    if audio is None:
        return Check("microphone", "マイク", False, expected, "取得できません", "unknown")
    devices = audio.get("devices") or []
    if not audio.get("available") or not devices:
        return Check(
            "microphone", "マイク", False, expected, str(audio.get("reason") or "なし"), "warn",
            "マイクをつなぎ、Windows のプライバシー設定でマイクへのアクセスを許可してください。",
        )
    return Check("microphone", "マイク", False, expected, f"{len(devices)} 個", "ok")


def _power(info: Mapping[str, Any]) -> Check:
    power = info.get("power")
    expected = "AC 電源につなぎ、省電力モードを切る"
    if not isinstance(power, Mapping) or "error" in power:
        return Check("power", "電源", False, expected, "調べません", "skip")
    battery = power.get("ac_power") is False
    saver = bool(power.get("battery_saver"))
    actual = ("バッテリー" if battery else "AC 電源" if power.get("ac_power") else "不明") + (
        "・省電力モード" if saver else ""
    )
    if battery or saver:
        return Check(
            "power", "電源", False, expected, actual, "warn",
            "バッテリーや省電力モードでは GPU と CPU が遅くなり、速さを正しく測れません。",
        )
    return Check("power", "電源", False, expected, actual, "ok")


# --- 補助 ---------------------------------------------------------------------


def _part(info: Mapping[str, Any], name: str) -> Mapping[str, Any] | None:
    """``info[name]``（取れなかった・エラーなら None）。"""
    value = info.get(name)
    if not isinstance(value, Mapping) or "error" in value:
        return None
    return value


def _is_windows(info: Mapping[str, Any]) -> bool:
    os_info = _part(info, "os")
    return os_info is not None and os_info.get("system") == "Windows"


def _intel_adapters(adapters: Any) -> list[Mapping[str, Any]]:
    if not isinstance(adapters, list):
        return []
    found = []
    for item in adapters:
        if not isinstance(item, Mapping):
            continue
        # ディスプレイ アダプターの一覧なので、Intel のものはどれも内蔵 GPU か Arc。
        text = f"{item.get('name') or ''} {item.get('provider') or ''}"
        if "intel" in text.lower():
            found.append(item)
    return found


def _version(text: str) -> tuple[int, ...]:
    """``31.0.101.2145`` や ``2025.1.0-18503`` の先頭の数字の並び。"""
    parts = []
    for piece in re.split(r"[.\-+]", text.strip()):
        match = re.match(r"\d+", piece)
        if not match:
            break
        parts.append(int(match.group()))
    return tuple(parts)


def _windows_build(version: str) -> int | None:
    """``platform.version()``（例 ``10.0.22631``）のビルド番号。"""
    numbers = _version(version)
    return numbers[2] if len(numbers) >= 3 else None


def _gib(value: float) -> str:
    return f"{value / _GIB:.1f} GB"
