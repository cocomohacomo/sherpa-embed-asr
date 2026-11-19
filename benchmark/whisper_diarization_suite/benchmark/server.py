"""ベンチマークアプリの HTTP サーバ（標準ライブラリの ``http.server`` だけ）。

``127.0.0.1`` でだけ待ち受ける。ほかのサイトのページから操作されないよう、
``Host`` が自分以外の要求（DNS リバインディング）と、独自ヘッダの無い POST
（フォームや画像からの送信）は断る。外部の CDN は使わず、画面は 1 枚の HTML。
"""

from __future__ import annotations

import json
import logging
import os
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
        "connect-src 'self'; img-src 'self' data:; media-src 'self' blob:; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    ),
}


class BenchmarkServer(ThreadingHTTPServer):
    """``EngineHost`` を持つ HTTP サーバ。"""

    daemon_threads = True
    # ブラウザは HTTP/1.1 keep-alive でソケットを残す。既定の True だと
    # ``server_close()`` がその受信スレッドを待ち、画面の「終了」が返らない。
    block_on_close = False
    # ``serve()`` がセットする。テストの BenchmarkServer は 0 のまま
    # （``os._exit`` で pytest を殺さない）。
    force_exit_after: float = 0.0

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
        delay = float(self.force_exit_after or 0)
        if delay > 0:
            timer = threading.Timer(delay, os._exit, args=(0,))
            timer.daemon = True
            timer.name = "wds-bench-force-exit"
            timer.start()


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
                # fjob / fseg / fturn: the page's copy of the file transcript —
                # the transcript then comes as changes (engine._VersionedRows)
                have = None
                if "fseg" in query:  # fjob is empty before the first job (parse_qs drops it)
                    have = {"job": query.get("fjob", [""])[0], "segments": query.get("fseg", ["0"])[0],
                            "turns": query.get("fturn", ["0"])[0]}
                self._json(host.state(have) if have is not None else host.state())
            elif url.path == "/api/dictionary":
                self._json(host.dictionary_state())
            elif url.path == "/api/speakers":
                self._json(host.speakers())
            elif url.path == "/api/speaker/requests":
                self._json(host.speaker_requests())
            elif url.path == "/api/hotwords":
                self._json(host.hotwords())
            elif url.path == "/api/sessions":
                self._json(host.sessions())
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
            elif url.path == "/api/audio":
                # 確定文の ▶: その区間の音声（WAV）
                ch = query.get("ch", [""])[0]
                clip = host.audio_clip(query.get("src", ["file"])[0], float(query.get("t0", ["nan"])[0]),
                                       float(query.get("t1", ["nan"])[0]), int(ch) if ch.isdigit() else None)
                self._send(HTTPStatus.OK, clip, "audio/wav")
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
            if path == "/api/shutdown":
                self._discard(_int(self.headers.get("Content-Length", "0")))
                self.close_connection = True
                self._json({"ok": True})
                self.server.stop_soon()
                return
            if path == "/api/bye":
                # the page's window closed (pagehide): end soon unless a page comes back
                self._discard(_int(self.headers.get("Content-Length", "0")))
                host.page_closed()
                self._json({"ok": True})
                return
            if path == "/api/transcribe":
                self._upload()
                return
            if path == "/api/voiceprint/enroll":
                self._enroll_upload()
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
            elif path == "/api/voiceprint":
                self._json(host.set_voiceprint(bool(body.get("on"))))
                return
            elif path == "/api/textproc":
                self._json(host.set_text_options(body))
            elif path == "/api/der-profile":
                self._json(host.set_der_profile(bool(body.get("on"))))
                return
            elif path in ("/api/voiceprint/label", "/api/voiceprint/reject", "/api/voiceprint/unlabel",
                          "/api/speaker/answer") and host.reopened_target(_target(body)):
                raise BusyError("開き直した文字起こしでは声紋・話者の問い合わせは使えません（名前・移す・まとめるは使えます）。")
            elif path == "/api/voiceprint/label":
                self._json(
                    host.label_speaker(
                        float(body.get("t0") or 0),
                        float(body.get("t1") or 0),
                        str(body.get("speaker_id") or body.get("name") or ""),
                        None
                        if not body.get("display_name")
                        else str(body.get("display_name")),
                    )
                )
                return
            elif path == "/api/voiceprint/reject":
                self._json(
                    host.reject_speaker(
                        float(body.get("t0") or 0),
                        float(body.get("t1") or 0),
                        str(body.get("speaker_id") or body.get("name") or ""),
                    )
                )
                return
            elif path == "/api/voiceprint/unlabel":
                self._json(
                    host.unlabel_speaker(
                        float(body.get("t0") or 0),
                        float(body.get("t1") or 0),
                    )
                )
                return
            elif path == "/api/session/open":
                self._json(host.open_session(str(body.get("id") or "")))
                return
            elif path == "/api/session/delete":
                self._json(host.delete_session(str(body.get("id") or "")))
                return
            elif path == "/api/speaker/rename":
                self._json(host.rename_speaker(str(body.get("id") or ""), str(body.get("name") or ""),
                                               target=_target(body)))
                return
            elif path == "/api/speaker/merge":
                self._json(host.merge_speakers(str(body.get("from") or ""), str(body.get("into") or ""),
                                               target=_target(body)))
                return
            elif path == "/api/speaker/answer":
                self._json(host.answer_speaker(float(body.get("t0") or 0), float(body.get("t1") or 0),
                                               str(body.get("into") or "") or None, str(body.get("name") or "")))
                return
            elif path == "/api/speaker/move":
                self._json(host.move_segment(float(body.get("t0") or 0), float(body.get("t1") or 0),
                                             str(body.get("into") or "") or None, target=_target(body)))
                return
            elif path == "/api/segment/edit":
                self._json(host.edit_final(float(body.get("t0") or 0), float(body.get("t1") or 0),
                                           str(body.get("text") or ""), bool(body.get("learn", True)),
                                           target=_target(body)))
                return
            elif path == "/api/homophone/choose":
                self._json(host.choose_homophone(int(body.get("id") or 0), str(body.get("text") or ""),
                                                 target=_target(body)))
                return
            elif path == "/api/hotwords":
                terms = body.get("terms")
                if not isinstance(terms, list):
                    raise ValueError("terms は文字列の配列で送ってください。")
                self._json(host.set_hotwords([str(t) for t in terms]))
                return
            elif path == "/api/voiceprint/delete":
                self._json(host.delete_voiceprint(str(body.get("speaker_id") or "")))
                return
            elif path == "/api/voiceprint/save":
                self._json(host.save_voiceprints())
                return
            elif path == "/api/live/start":
                host.start_live(_device(body.get("device")), record=bool(body.get("record")))
            elif path == "/api/file/relabel":
                if host.reopened_target("file"):
                    raise BusyError("開き直した文字起こしでは振り直せません（声の特徴は保存していません）。")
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
            else:
                self._discard(_int(self.headers.get("Content-Length", "0")))
                self._error(HTTPStatus.NOT_FOUND, "見つかりません。")
                return
            self._json({"ok": True})
        except Exception as exc:  # noqa: BLE001 - 要求ごとに応答を返す
            self._failure(exc)

    # --- 処理 -------------------------------------------------------------------

    def _enroll_upload(self) -> None:
        """Pre-enroll from raw audio or multipart (name + file)."""
        length = _int(self.headers.get("Content-Length", ""), -1)
        if length <= 0:
            self._error(HTTPStatus.LENGTH_REQUIRED, "音声が空です。")
            return
        if length > self.server.max_upload_bytes:
            self._discard(length)
            self._error(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                f"ファイルが大きすぎます（上限 {self.server.max_upload_bytes // (1024 * 1024)} MB）。",
            )
            return
        speaker = unquote(self.headers.get("X-Speaker-Id", "") or "").strip()
        display = unquote(self.headers.get("X-Display-Name", "") or "").strip()
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype == "multipart/form-data":
            name, payload, fields = self._read_multipart_enroll(length)
            speaker = speaker or fields.get("speaker_id") or fields.get("name") or ""
            display = display or fields.get("display_name") or speaker
        else:
            name = unquote(self.headers.get("X-Filename", "enroll.wav") or "enroll.wav")
            payload = self.rfile.read(length)
            if len(payload) != length:
                self._error(HTTPStatus.BAD_REQUEST, "ファイルを最後まで受け取れませんでした。")
                return
        speaker = str(speaker).strip()
        if not speaker:
            raise ValueError("話者の名前を入れてください。")
        if not payload:
            raise ValueError("音声が空です。")
        target = self.server.host.temp_dir / (
            f"enroll-{threading.get_ident()}{_suffix(name)}"
        )
        target.write_bytes(payload)
        self._json(
            self.server.host.enroll_file(
                target,
                speaker,
                display or speaker,
                remove=True,
            )
        )

    def _read_multipart_enroll(
        self, length: int
    ) -> tuple[str, bytes, dict[str, str]]:
        """Parse one file part plus text fields from multipart/form-data."""
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise ValueError("ファイルを最後まで受け取れませんでした。")
        content_type = self.headers.get("Content-Type", "")
        match = re.search(r'boundary=(?:"([^"]+)"|([^;\s]+))', content_type, re.I)
        if not match:
            raise ValueError("multipart の boundary がありません。")
        boundary = (match.group(1) or match.group(2)).encode("ascii", "ignore")
        delim = b"--" + boundary
        fields: dict[str, str] = {}
        filename = "enroll.wav"
        payload = b""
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
            name_m = re.search(r'name="([^"]+)"', headers, re.I)
            field = name_m.group(1) if name_m else ""
            if "filename=" in headers.lower():
                fname_m = re.search(
                    r'filename\*=(?:UTF-8\'\')?([^;\r\n]+)|filename="([^"]*)"|filename=([^;\r\n]+)',
                    headers,
                    re.I,
                )
                if fname_m:
                    filename = unquote(
                        (
                            fname_m.group(1)
                            or fname_m.group(2)
                            or fname_m.group(3)
                            or "enroll.wav"
                        ).strip()
                    ) or "enroll.wav"
                payload = body
            elif field:
                fields[field] = body.decode("utf-8", "replace").strip()
        if not payload:
            raise ValueError("multipart にファイルがありません。")
        return filename, payload, fields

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
        elif isinstance(exc, FileNotFoundError):
            self._error(HTTPStatus.NOT_FOUND, str(exc))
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
        try:
            self.wfile.flush()
        except Exception:  # noqa: BLE001 - 切断後は書けない
            pass

    def _headers(self, kind: str, length: int, *, attachment: str | None = None) -> None:
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(length))
        if getattr(self, "close_connection", False):
            self.send_header("Connection", "close")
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


def _running_instance(port: int) -> str | None:
    """The URL of a benchmark already answering on ``port`` (a second
    double-click), else None."""
    import json
    import urllib.request

    url = f"http://127.0.0.1:{port}/"
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # localhost: no proxy
        with opener.open(url + "api/state", timeout=1.5) as res:
            data = json.loads(res.read().decode("utf-8"))
        return url if isinstance(data, dict) and "engine" in data else None
    except Exception:  # noqa: BLE001 - nothing (or something else) on the port
        return None


CLOSED_GRACE_SECONDS = 6.0  # a reload's new page asks within this


def _watch_pages(engine: EngineHost, server: "BenchmarkServer", unattended: float,
                 grace: float = CLOSED_GRACE_SECONDS) -> None:
    """End the app like 「終了」 when the page is gone:
    - its window closed (✗ etc., /api/bye) and no page asked again within
      ``grace`` seconds (a reload or another open tab does);
    - ``unattended`` > 0 (windowless start): no page asked for that long and
      nothing is being transcribed (the close was not reported)."""
    import time

    while True:
        time.sleep(min(0.5, grace / 4))  # cheap: two reads
        now = time.monotonic()
        closed = engine.closed_at()
        if closed is not None:
            if engine.last_seen() > closed:
                engine.page_reopened()  # reload / another tab
            elif now - closed >= grace:
                print("画面が閉じられたため終了します。", flush=True)
                server.stop_soon()
                return
            continue
        if unattended > 0 and not engine.busy() and now - engine.last_seen() >= unattended:
            print(f"画面からの問い合わせが {unattended:.0f} 秒ないため終了します。", flush=True)
            server.stop_soon()
            return


def serve(
    *,
    port: int = DEFAULT_PORT,
    device: str = "AUTO",
    open_browser: bool = True,
    host: EngineHost | None = None,
    reuse_running: bool = True,
    exit_when_unattended: float = 0.0,
) -> int:
    """エンジンの読み込みを始め、ブラウザを開いて、止めるまで応答する。

    ``reuse_running``: 同じ番号でベンチがもう動いていれば、その画面を開いて終わる
    （2 回目のダブルクリックで 2 つ目を起動しない）。ブラウザの画面を閉じる（✗ など）と、
    数秒のうちに画面が戻らなければ「終了」と同じく終わる。``exit_when_unattended`` 秒
    （0 = しない）画面からの問い合わせが無く処理中でもなければ終了する（コンソールの
    無い起動用、閉じた知らせが届かなかったとき）。"""
    if reuse_running:
        running = _running_instance(port)
        if running:
            print(f"ベンチマークアプリはもう動いています: {running}", flush=True)
            if open_browser:
                webbrowser.open(running)
            return 0
    engine = host or EngineHost()
    server = make_server(engine, port)
    server.force_exit_after = 15.0
    print(f"ベンチマークアプリ: {server.url}", flush=True)
    print("終了するには画面の「終了」を押すか、この画面で Ctrl+C を押してください。", flush=True)
    threading.Thread(target=engine.load, args=(device,), name="wds-bench-load", daemon=True).start()
    if open_browser:
        webbrowser.open(server.url)
    threading.Thread(target=_watch_pages, args=(engine, server, exit_when_unattended),
                     name="wds-bench-pages", daemon=True).start()
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            server.server_close()
        except Exception:  # noqa: BLE001 - モデル解放を優先
            _log.debug("HTTP サーバを閉じられなかった", exc_info=True)
        print("終了しています（マイクを止め、モデルを解放します）…", flush=True)
        done = threading.Event()

        def _close() -> None:
            try:
                engine.close()
            except Exception:  # noqa: BLE001 - プロセス終了を優先
                _log.debug("エンジンを閉じられなかった", exc_info=True)
            finally:
                done.set()

        threading.Thread(target=_close, name="wds-bench-close", daemon=True).start()
        if not done.wait(8.0):
            exit_if_not_released(False)
        # Native ORT / C++ スレッドがインタプリタを止めないよう、ここで切る。
        os._exit(0)


def _target(body: dict) -> str | None:
    """Which tab's transcript an edit is for ("file" / "live"; None = any)."""
    t = str(body.get("target") or "")
    return t if t in ("file", "live") else None
