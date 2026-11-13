"""ベンチアプリの利用者データ（設定・声紋 DB・用語辞書・ログ）の置き場所。

画面で変えた設定を次の起動に引き継ぐ。置き場所はユーザーフォルダ:

- Windows: ``%LOCALAPPDATA%\\sherpa-embed-asr``
- macOS: ``~/Library/Application Support/sherpa-embed-asr``
- Linux: ``$XDG_DATA_HOME/sherpa-embed-asr``（既定 ``~/.local/share/sherpa-embed-asr``）
- ``SHERPA_EMBED_ASR_USER_DIR`` で変えられる（テスト・持ち運び用）

中身:

- ``settings.json``: 画面で変えた設定（デバイス、話者分離・声紋・会議向け閾値、
  テキスト処理、発話のまとめ方、会議中の用語、用語辞書の場所）
- ``voiceprints.oed``: 声紋 DB（C++ エンジンが暗号化して書く。
  docs/VOICEPRINT_ENCRYPTION.md）。以前の ``<実行フォルダ>/.cache/bench/`` と
  ``<実行フォルダ>/userdata/`` にあれば初回に移す
- ``terms.<json|csv|tsv>``: 画面で読み込んだ用語辞書
- ``bench-web.log``: コンソール無しで起動したときの出力

POSIX ではフォルダを 0700、ファイルを 0600 にする。
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

APP_DIR_NAME = "sherpa-embed-asr"
DATA_DIR_NAME = "userdata"
ENV_USER_DIR = "SHERPA_EMBED_ASR_USER_DIR"
SETTINGS_FILE = "settings.json"
VOICEPRINT_FILE = "voiceprints.oed"
SETTINGS_VERSION = 1


def _base_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base)
        return Path.home() / "AppData" / "Local"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support"
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg) if xdg else Path.home() / ".local" / "share"


def _install_root() -> Path:
    from whisper_diarization_suite.paths import install_root

    return install_root()


def user_dir(create: bool = True) -> Path:
    """利用者のデータを置くフォルダ（無ければ作る）。"""
    override = os.environ.get(ENV_USER_DIR, "").strip()
    path = Path(override).expanduser() if override else _base_dir() / APP_DIR_NAME
    if create:
        path.mkdir(parents=True, exist_ok=True)
        _private(path, 0o700)
        if not override:
            _adopt_run_folder_data(path)
    return path


def _adopt_run_folder_data(path: Path) -> None:
    """一時期 ``<実行フォルダ>/userdata`` に置いていた設定などを一度だけ移す。"""
    try:
        old = _install_root() / DATA_DIR_NAME
    except Exception:  # noqa: BLE001
        return
    if not old.is_dir() or old.resolve() == path.resolve():
        return
    for item in old.iterdir():
        dest = path / item.name
        if item.is_file() and not dest.exists():
            try:
                shutil.move(str(item), str(dest))
                _private(dest, 0o600)
            except OSError:
                pass


def _private(path: Path, mode: int) -> None:
    if os.name == "nt":
        return  # %LOCALAPPDATA% は既定で本人だけが読める
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def write_private(path: Path, data: bytes) -> None:
    """一時ファイルに書いてから置き換える（途中で落ちても壊れない）。本人だけが読める。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        _private(Path(tmp), 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def legacy_voiceprint_store(root: Path) -> Path:
    """0.14.0 までの置き場所（実行フォルダの .cache の中）。"""
    return Path(root) / ".cache" / "bench" / VOICEPRINT_FILE


def voiceprint_store(root: Path | None = None) -> Path:
    """声紋 DB の場所。以前のインストール先の DB があり、新しい場所に無ければ移す。"""
    path = user_dir() / VOICEPRINT_FILE
    if root is not None and not path.exists():
        old = legacy_voiceprint_store(Path(root))
        if old.is_file():
            try:
                shutil.move(str(old), str(path))
                _private(path, 0o600)
            except OSError:
                return old  # 移せない（読み取り専用など）: 元の場所を使い続ける
    return path


class UserSettings:
    """``settings.json`` の読み書き（スレッド安全）。壊れていたら退避して既定で始める。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path is not None else user_dir() / SETTINGS_FILE
        self._lock = threading.Lock()
        self._data = self._read()

    def _read(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            try:
                os.replace(self.path, self.path.with_name(self.path.name + ".broken"))
            except OSError:
                pass
            return {}
        return dict(data) if isinstance(data, dict) else {}

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            value = self._data.get(key, default)
        return json.loads(json.dumps(value)) if isinstance(value, (dict, list)) else value

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return json.loads(json.dumps(self._data))

    def update(self, **values: Any) -> None:
        """項目を変えて保存する（``None`` はその項目を消す）。保存の失敗は画面を止めない。"""
        with self._lock:
            for key, value in values.items():
                if value is None:
                    self._data.pop(key, None)
                else:
                    self._data[key] = value
            self._data["version"] = SETTINGS_VERSION
            text = json.dumps(self._data, ensure_ascii=False, indent=2) + "\n"
            try:
                write_private(self.path, text.encode("utf-8"))
            except OSError as exc:
                print(f"設定を保存できませんでした（{self.path}）: {exc}", file=sys.stderr)

    # --- 用語辞書 --------------------------------------------------------------

    def dictionary_file(self, fmt: str) -> Path:
        return self.path.parent / f"terms.{fmt}"

    def save_dictionary(self, content: str, fmt: str) -> Path:
        self.remove_dictionary_files()
        path = self.dictionary_file(fmt)
        write_private(path, content.encode("utf-8"))
        return path

    def remove_dictionary_files(self) -> None:
        for old in self.path.parent.glob("terms.*"):
            if old.suffix.lower() in (".json", ".csv", ".tsv", ".txt"):
                old.unlink(missing_ok=True)
