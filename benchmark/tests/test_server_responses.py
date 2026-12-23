"""The bench server's answers: one per request, the announced length, one temp file per upload."""

from __future__ import annotations

import http.client
import threading
from pathlib import Path

import pytest

from whisper_diarization_suite.benchmark import server as srv


class _Host:
    def __init__(self, tmp: Path) -> None:
        self.temp_dir = tmp
        self.started: list[tuple[Path, str]] = []
        self.enrolled: list[tuple] = []

    def set_text_options(self, body: dict) -> dict:
        return {"got": body}

    def start_file(self, path: Path, name: str) -> None:
        self.started.append((path, name))

    def enroll_file(self, path: Path, speaker: str, display: str, *, remove: bool) -> dict:
        self.enrolled.append((path.read_bytes(), path.suffix, speaker, display, remove))
        return {"ok": True}

    def recording_files(self) -> dict:
        return {"rec.wav": str(self.temp_dir / "rec.wav")}


@pytest.fixture
def running(tmp_path: Path):
    host = _Host(tmp_path)
    s = srv.BenchmarkServer(("127.0.0.1", 0), host)
    t = threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    yield host, s.server_address[1]
    s.shutdown()
    s.server_close()


def _raw(port: int, method: str, path: str, body: bytes = b"", **headers: str) -> bytes:
    """The whole byte stream of one connection (what is after the first answer too)."""
    import socket

    head = f"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n{srv.REQUEST_HEADER}: 1\r\nContent-Length: {len(body)}\r\n"
    head += "".join(f"{k.replace('_', '-')}: {v}\r\n" for k, v in headers.items()) + "\r\n"
    with socket.create_connection(("127.0.0.1", port), timeout=5) as c:
        c.sendall(head.encode() + body)
        out = b""
        while chunk := c.recv(65536):
            out += chunk
    return out


def test_text_options_answer_once(running) -> None:
    _, port = running
    assert _raw(port, "POST", "/api/textproc", b'{"input_mode":"mix"}').count(b"HTTP/1.0 ") == 1


def test_uploads_never_share_a_temp_file(running) -> None:
    host, port = running  # one after the other: the thread ids repeat
    for i in range(6):
        assert b" 202 " in _raw(port, "POST", "/api/transcribe", b"x%d" % i, X_Filename="a.wav").split(b"\r\n", 1)[0]
    paths = [p for p, _ in host.started]
    assert len(set(paths)) == 6
    assert [p.read_bytes() for p in paths] == [b"x%d" % i for i in range(6)]


def test_growing_recording_keeps_the_announced_length(running, monkeypatch) -> None:
    host, port = running
    rec = host.temp_dir / "rec.wav"
    rec.write_bytes(b"a" * 1000)
    real = srv._Handler._headers

    def grow(self, *a, **k):  # the recorder writes on right after the size was read
        real(self, *a, **k)
        with rec.open("ab") as fh:
            fh.write(b"b" * 500)

    monkeypatch.setattr(srv._Handler, "_headers", grow)
    head, _, body = _raw(port, "GET", "/api/recording/rec.wav").partition(b"\r\n\r\n")
    assert b"Content-Length: 1000" in head
    assert body == b"a" * 1000


def test_multipart_upload_and_enroll(running) -> None:
    host, port = running
    form = (b'--B\r\nContent-Disposition: form-data; name="speaker_id"\r\n\r\n%s\r\n'
            b'--B\r\nContent-Disposition: form-data; name="file"; filename="%s"\r\nContent-Type: audio/wav\r\n\r\n'
            b"\r\nRIFF\r\n\x00\r\n--B--\r\n") % ("田中".encode(), "声.wav".encode())
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    headers = {srv.REQUEST_HEADER: "1", "Content-Type": "multipart/form-data; boundary=B"}
    c.request("POST", "/api/voiceprint/enroll", form, headers)
    assert c.getresponse().status == 200
    assert host.enrolled == [(b"\r\nRIFF\r\n\x00", ".wav", "田中", "田中", True)]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    c.request("POST", "/api/transcribe", form, headers)
    assert c.getresponse().status == 202
    path, name = host.started[0]
    assert (path.read_bytes(), name) == (b"\r\nRIFF\r\n\x00", "声.wav")
