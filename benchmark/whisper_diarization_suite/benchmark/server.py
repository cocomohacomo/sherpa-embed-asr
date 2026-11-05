"""ベンチマークアプリの HTTP サーバ（標準ライブラリの ``http.server`` だけ）。

``127.0.0.1`` でだけ待ち受ける。ほかのサイトのページから操作されないよう、
``Host`` が自分以外の要求（DNS リバインディング）と、独自ヘッダの無い POST
（フォームや画像からの送信）は断る。外部の CDN は使わず、画面は 1 枚の HTML。
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from whisper_diarization_suite.errors import SuiteError
from whisper_diarization_suite.benchmark.engine import BusyError, EngineHost, exit_if_not_released
from whisper_diarization_suite.benchmark.page import PAGE

_log = logging.getLogger(__name__)

DEFAULT_PORT = 8765
# アップロードの上限（2 時間の 48 kHz ステレオ WAV が約 1.4 GB なので、それを超えない程度）。
MAX_UPLOAD_BYTES = 1024 * 1024 * 1024
# 画面の操作で送られる独自ヘッダ。ほかのサイトのフォームや画像からは付けられない。
REQUEST_HEADER = "X-WDS-Request"
_CHUNK = 1024 * 1024
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "connect-src 'self'; img-src 'self' data:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}


class BenchmarkServer(ThreadingHTTPServer):
    """``EngineHost`` を持つ HTTP サーバ。"""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        host: EngineHost,
        *,
        max_upload_bytes: int = MAX_UPLOAD_BYTES,
    ) -> None:
        super().__init__(address, _Handler)
        self.host = host
        self.max_upload_bytes = max_upload_bytes

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        name = host.decode() if isinstance(host, bytes) else host
        return f"http://{name}:{port}/"

    def allowed_hosts(self) -> set[str]:
        port = self.server_address[1]
        return {f"127.0.0.1:{port}", f"localhost:{port}"}

    def stop_soon(self) -> None:
        """要求に応えてから止める（``shutdown()`` は応答中のスレッドから呼べない）。"""
        threading.Thread(target=self.shutdown, name="wds-bench-shutdown", daemon=True).start()


class _Handler(BaseHTTPRequestHandler):
    server: BenchmarkServer
    server_version = "wds-benchmark"

    # --- 入口 -------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - http.server の名前
        if not self._host_allowed():
            return
        url = urlsplit(self.path)
        query = parse_qs(url.query)
        host = self.server.host
        try:
            if url.path == "/":
                self._send(HTTPStatus.OK, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif url.path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif url.path == "/api/system":
                self._json(host.system(refresh=query.get("refresh") == ["1"]))
            elif url.path == "/api/state":
                self._json(host.state())
            elif url.path == "/api/dictionary":
                self._json(host.dictionary_state())
            elif url.path == "/api/live":
                self._json(
                    host.live_state(
                        _int(query.get("since", ["0"])[0]),
                        _int(query.get("turn_since", ["0"])[0]),
                    )
                )
            elif url.path == "/api/report":
                include = query.get("text") == ["1"]
                body = json.dumps(host.report(include_text=include), ensure_ascii=False, indent=2)
                self._send(
                    HTTPStatus.OK,
                    body.encode("utf-8"),
                    "application/json; charset=utf-8",
                    attachment="wds-benchmark-report.json",
                )
            elif url.path.startswith("/api/recording/"):
                self._recording(unquote(url.path.rsplit("/", 1)[1]))
            else:
                self._error(HTTPStatus.NOT_FOUND, "見つかりません。")
        except Exception as exc:  # noqa: BLE001 - 要求ごとに応答を返す
            self._failure(exc)

    def do_POST(self) -> None:  # noqa: N802 - http.server の名前
        if not self._host_allowed():
            return
        # Reject CSRF-less POSTs only after draining the body. Leaving unread
        # bytes on keep-alive / WinHTTP yields empty/reset responses so smoke
        # clients look like "job never started".
        if self.headers.get(REQUEST_HEADER) != "1":
            self._discard(_int(self.headers.get("Content-Length", "0")))
            self._error(HTTPStatus.FORBIDDEN, "画面以外からの操作は受け付けません。")
            return
        path = urlsplit(self.path).path
        host = self.server.host
        try:
            if path == "/api/transcribe":
                self._upload()
                return
            # Term dictionaries can be large (thousands of entries).
            body = self._read_json(4 * 1024 * 1024 if path == "/api/dictionary" else 64 * 1024)
            if path == "/api/turns/options":
                self._json({"ok": True, "turn_options": host.set_turn_options(body)})
                return
            if path == "/api/dictionary":
                score = body.get("hotwords_score")
                content = None if body.get("clear") else body.get("content")
                if content is None and not body.get("clear"):
                    raise ValueError("辞書ファイルの中身がありません。")
                self._json(
                    host.set_dictionary(
                        content,
                        None if score in (None, "") else float(score),
                        str(body.get("format") or "auto"),
                    )
                )
                return
            if path == "/api/engine":
                host.load(str(body.get("device", "AUTO")))
            elif path == "/api/diarization":
                self._json(host.set_diarization(bool(body.get("on"))))
                return
            elif path == "/api/live/start":
                host.start_live(_device(body.get("device")), record=bool(body.get("record")))
            elif path == "/api/file/relabel":
                self._json(host.relabel_file(int(body.get("num_speakers") or 0)))
                return
            elif path == "/api/file/pause":
                host.pause_file()
            elif path == "/api/file/resume":
                host.resume_file()
            elif path == "/api/file/stop":
                host.stop_file()
            elif path == "/api/file/cancel":
                host.cancel_file()
            elif path == "/api/live/pause":
                host.pause_live()
            elif path == "/api/live/resume":
                host.resume_live()
            elif path == "/api/live/stop":
                host.stop_live()
            elif path == "/api/mictest/start":
                host.start_mictest(_device(body.get("device")))
            elif path == "/api/mictest/stop":
                host.stop_mictest()
            elif path == "/api/shutdown":
                self._json({"ok": True})
                self.server.stop_soon()
                return
            else:
                self._discard(_int(self.headers.get("Content-Length", "0")))
                self._error(HTTPStatus.NOT_FOUND, "見つかりません。")
                return
            self._json({"ok": True})
        except Exception as exc:  # noqa: BLE001 - 要求ごとに応答を返す
            self._failure(exc)

    # --- 処理 -------------------------------------------------------------------

    def _upload(self) -> None:
        """Accept raw octet-stream (UI) or multipart/form-data (curl -F)."""
        length = _int(self.headers.get("Content-Length", ""), -1)
        if length <= 0:
            self._error(HTTPStatus.LENGTH_REQUIRED, "ファイルが空です。")
            return
        if length > self.server.max_upload_bytes:
            # 読み捨ててから答える（送信の途中で切ると、ブラウザには理由が届かない）。
            self._discard(length)
            self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"ファイルが大きすぎます（上限 {self.server.max_upload_bytes // (1024 * 1024)} MB）。",
            )
            return
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype == "multipart/form-data":
            name, payload = self._read_multipart_file(length)
        else:
            name = unquote(self.headers.get("X-Filename", "audio")) or "audio"
            payload = self.rfile.read(length)
            if len(payload) != length:
                self._error(HTTPStatus.BAD_REQUEST, "ファイルを最後まで受け取れませんでした。")
                return
        if not payload:
            self._error(HTTPStatus.BAD_REQUEST, "ファイルが空です。")
            return
        target = self.server.host.temp_dir / f"upload-{threading.get_ident()}{_suffix(name)}"
        target.write_bytes(payload)
        self.server.host.start_file(target, Path(name).name)  # 失敗すれば一時ファイルは消える
        self._json({"ok": True}, HTTPStatus.ACCEPTED)

    def _read_multipart_file(self, length: int) -> tuple[str, bytes]:
        """Parse one file part from multipart/form-data."""
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("ファイルを最後まで受け取れませんでした。")
        content_type = self.headers.get("Content-Type", "")
        match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
        if not match:
            raise ValueError("multipart の boundary がありません。")
        boundary = (match.group(1) or match.group(2)).encode("ascii", "ignore")
        delim = b"--" + boundary
        for part in raw.split(delim):
            if not part or part.startswith(b"--"):
                continue
            if part.startswith(b"\r\n"):
                part = part[2:]
            elif part.startswith(b"\n"):
                part = part[1:]
            if part.endswith(b"\r\n"):
                part = part[:-2]
            elif part.endswith(b"\n"):
                part = part[:-1]
            header_blob, sep, body = part.partition(b"\r\n\r\n")
            if not sep:
                header_blob, sep, body = part.partition(b"\n\n")
            if not sep:
                continue
            headers = header_blob.decode("utf-8", "replace")
            if "filename=" not in headers.lower():
                continue
            fname_m = re.search(
                r'filename\*=(?:UTF-8\'\')?([^;\r\n]+)|filename="([^"]*)"|filename=([^;\r\n]+)',
                headers,
                re.I,
            )
            if not fname_m:
                name = "audio"
            else:
                name = unquote(
                    (fname_m.group(1) or fname_m.group(2) or fname_m.group(3) or "audio").strip()
                )
            return name or "audio", body
        raise ValueError("multipart にファイルがありません。")

    def _discard(self, length: int) -> None:
        remaining = max(0, int(length))
        while remaining > 0:
            chunk = self.rfile.read(min(_CHUNK, remaining))
            if not chunk:
                break
            remaining -= len(chunk)

    def _recording(self, name: str) -> None:
        files = self.server.host.recording_files()
        if name not in files:
            self._error(HTTPStatus.NOT_FOUND, "録音がありません。")
            return
        path = Path(files[name])
        kind = "audio/wav" if path.suffix == ".wav" else "application/x-ndjson"
        self.send_response(HTTPStatus.OK)
        self._headers(kind, path.stat().st_size, attachment=path.name)
        with path.open("rb") as handle:
            shutil.copyfileobj(handle, self.wfile, _CHUNK)

    def _read_json(self, limit: int = 64 * 1024) -> dict[str, Any]:
        length = _int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        if length > limit:
            # Drain first: unread bytes on keep-alive reset the response.
            self._discard(length)
            raise ValueError("要求が大きすぎます。")
        data = json.loads(self.rfile.read(length).decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON のオブジェクトを送ってください。")
        return data

    # --- 応答 -------------------------------------------------------------------

    def _host_allowed(self) -> bool:
        if self.headers.get("Host", "") in self.server.allowed_hosts():
            return True
        # Drain POST/PUT bodies so clients still receive the JSON error.
        if self.command in ("POST", "PUT", "PATCH"):
            self._discard(_int(self.headers.get("Content-Length", "0")))
        self._error(HTTPStatus.FORBIDDEN, "このホスト名では受け付けません。")
        return False

    def _failure(self, exc: Exception) -> None:
        if isinstance(exc, BusyError):
            self._error(HTTPStatus.CONFLICT, str(exc))
        elif isinstance(exc, (SuiteError, ValueError)):
            self._error(HTTPStatus.BAD_REQUEST, str(exc))
        else:
            _log.exception("要求の処理に失敗した: %s", self.path)
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, f"{type(exc).__name__}: {exc}")

    def _json(self, data: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(data, ensure_ascii=False, default=str).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _send(
        self,
        status: HTTPStatus,
        body: bytes,
        kind: str,
        *,
        attachment: str | None = None,
    ) -> None:
        self.send_response(status)
        self._headers(kind, len(body), attachment=attachment)
        self.wfile.write(body)

    def _headers(self, kind: str, length: int, *, attachment: str | None = None) -> None:
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(length))
        for key, value in _SECURITY_HEADERS.items():
            self.send_header(key, value)
        if attachment:
            self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - 親の引数名
        # 状態の問い合わせが毎秒来るので、画面には出さない。
        _log.debug("%s - %s", self.address_string(), format % args)


def _int(value: str, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _device(value: Any) -> int | str | None:
    """マイクの指定（番号、名前、None は既定）。"""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("マイクの指定が不正です。")
    if isinstance(value, int):
        return value
    text = str(value).strip()
    return int(text) if text.isdigit() else text


def _suffix(name: str) -> str:
    """一時ファイルの拡張子（soundfile が形式を見分けるため。英数字だけ）。"""
    suffix = Path(name).suffix.lower()
    return suffix if re.fullmatch(r"\.[a-z0-9]{1,5}", suffix) else ""


def make_server(host: EngineHost, port: int = DEFAULT_PORT) -> BenchmarkServer:
    """``port`` で待ち受ける。使われていれば空いている番号にする。"""
    try:
        return BenchmarkServer(("127.0.0.1", port), host)
    except OSError:
        if port == 0:
            raise
        return BenchmarkServer(("127.0.0.1", 0), host)


def serve(
    *,
    port: int = DEFAULT_PORT,
    device: str = "AUTO",
    open_browser: bool = True,
    host: EngineHost | None = None,
) -> int:
    """エンジンの読み込みを始め、ブラウザを開いて、止めるまで応答する。"""
    engine = host or EngineHost()
    server = make_server(engine, port)
    print(f"ベンチマークアプリ: {server.url}", flush=True)
    print("終了するには画面の「終了」を押すか、この画面で Ctrl+C を押してください。", flush=True)
    threading.Thread(target=engine.load, args=(device,), name="wds-bench-load", daemon=True).start()
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        print("終了しています（マイクを止め、モデルを解放します）…", flush=True)
        exit_if_not_released(engine.close())
    return 0
