"""Phase 18: term dictionary in the benchmark app (CLI / env / web)."""

from __future__ import annotations

import http.client
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_BENCH = _ROOT / "benchmark"
_PY = _ROOT / "python"
sys.path[:] = [p for p in sys.path if "whisper-suite" not in p.replace("\\", "/")]
for _p in (_BENCH, _PY, _ROOT):
    text = str(_p)
    if text in sys.path:
        sys.path.remove(text)
    sys.path.insert(0, text)
os.environ.setdefault("SHERPA_EMBED_ASR_ROOT", str(_ROOT))
os.environ.setdefault("WDS_INSTALL_ROOT", str(_ROOT))

import zipformer_pipeline as zp  # noqa: E402
from sherpa_embed_asr.install_root import asr_model_dir  # noqa: E402

_TOKENS = asr_model_dir(_ROOT) / "tokens.txt"
_TERMS = [
    {"term": "クバネティス", "reading": "くばねてぃす", "aliases": ["クーバネティス"]},
    {"term": "高田馬場", "reading": "たかだのばば"},
]


@pytest.fixture(autouse=True)
def _clean_runtime(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("ASR_DICTIONARY", raising=False)
    monkeypatch.delenv("ASR_HOTWORDS_SCORE", raising=False)
    zp.set_dictionary(None)
    zp._DICT_OVERRIDE["cleared"] = False  # noqa: SLF001 — back to "not set"
    yield
    zp.set_dictionary(None)
    zp._DICT_OVERRIDE["cleared"] = False  # noqa: SLF001


def _write_terms(tmp_path: Path) -> Path:
    path = tmp_path / "terms.json"
    path.write_text(json.dumps(_TERMS, ensure_ascii=False), encoding="utf-8")
    return path


def test_resolution_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    terms = _write_terms(tmp_path)
    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True)
    assert zp.resolve_dictionary(root) == (None, None)
    default = root / "configs" / "terms.json"
    default.write_text("[]", encoding="utf-8")
    assert zp.resolve_dictionary(root)[0] == default  # drop-in default
    monkeypatch.setenv("ASR_DICTIONARY", str(terms))
    monkeypatch.setenv("ASR_HOTWORDS_SCORE", "2.5")
    assert zp.resolve_dictionary(root) == (terms, 2.5)  # env beats default
    other = tmp_path / "other.json"
    zp.set_dictionary(other, 1.0)
    assert zp.resolve_dictionary(root) == (other, 1.0)  # runtime beats env
    assert zp.resolve_dictionary(root, terms)[0] == terms  # argument beats all
    zp.set_dictionary(None)
    assert zp.resolve_dictionary(root)[0] is None  # cleared: not even the default


def test_describe_dictionary_counts_terms(tmp_path: Path) -> None:
    info = zp.describe_dictionary(_write_terms(tmp_path), "クバネティス\n高田馬場")
    assert info["enabled"] and info["terms"] == 2 and info["aliases"] == 1 and info["hotwords"] == 2
    bad = tmp_path / "bad.json"
    bad.write_text("{oops", encoding="utf-8")
    assert zp.describe_dictionary(bad)["error"]


@pytest.mark.skipif(not _TOKENS.is_file(), reason="ASR models missing")
def test_pipeline_loads_dictionary_with_hotwords(tmp_path: Path) -> None:
    pipe = zp.zipformer_pipeline_factory("CPU", dictionary=_write_terms(tmp_path), hotwords_score=2.0)
    notes: list[str] = []
    pipe.on_diagnostic = lambda d: notes.append(d.code)
    pipe.start_warmup().result(timeout=300)
    try:
        info = pipe.dictionary_info
        assert info["enabled"] and info["terms"] == 2 and info["hotwords"] == 2
        eng = pipe.streaming_engine
        assert eng.config.hotwords_score == 2.0 and eng._hotwords  # noqa: SLF001
        assert "dictionary" in notes
        assert eng._dictionary.apply("クーバネティスとタカダノバハ") == "クバネティスと高田馬場"  # noqa: SLF001
    finally:
        pipe.close()


class _FakePipeline:
    """Minimal EngineHost pipeline that records the dictionary it saw."""

    def __init__(self, device: str) -> None:
        self.asr_device = device
        self.ready = False
        self.loading = False
        self.on_diagnostic = None
        self.warmup_breakdown: dict = {}
        path, score = zp.resolve_dictionary(_ROOT)
        self.dictionary_info = zp.describe_dictionary(path) if path else {"enabled": False, "path": None, "error": None}
        self.dictionary_info["hotwords_score"] = score

    def start_warmup(self):  # noqa: ANN201
        from concurrent.futures import Future

        f: Future = Future()
        self.ready = True
        f.set_result(0.0)
        return f

    def close(self, timeout: float = 30.0) -> None:
        del timeout


def _client_request(port: int, method: str, path: str, body: dict | None = None):  # noqa: ANN202
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = {"Host": f"127.0.0.1:{port}"}
    data = None
    if method == "POST":
        from whisper_diarization_suite.benchmark.server import REQUEST_HEADER

        headers[REQUEST_HEADER] = "1"
        headers["Content-Type"] = "application/json"
        data = json.dumps(body or {}).encode()
    conn.request(method, path, body=data, headers=headers)
    r = conn.getresponse()
    payload = json.loads(r.read() or b"{}")
    conn.close()
    return r.status, payload


def test_web_api_applies_validates_and_clears_the_dictionary() -> None:
    from whisper_diarization_suite.benchmark.engine import EngineHost
    from whisper_diarization_suite.benchmark.server import BenchmarkServer

    host = EngineHost(pipeline_factory=_FakePipeline, idle_stop_seconds=float("inf"))
    host.load("CPU")
    server = BenchmarkServer(("127.0.0.1", 0), host, max_upload_bytes=1_000_000)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    port = server.server_address[1]

    def wait_ready() -> dict:
        for _ in range(100):
            st, info = _client_request(port, "GET", "/api/dictionary")
            if host.state()["engine"]["ready"]:
                return info
            time.sleep(0.05)
        raise AssertionError("engine not ready")

    try:
        assert wait_ready()["enabled"] is False
        st, res = _client_request(
            port, "POST", "/api/dictionary", {"content": json.dumps(_TERMS, ensure_ascii=False), "hotwords_score": "2"}
        )
        assert st == 200 and res["ok"]
        info = wait_ready()
        assert info["enabled"] and info["terms"] == 2 and info["hotwords_score"] == 2.0
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": "{\"term\": 1}"})
        assert st == 400 and "辞書" in res["error"]
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": "[]", "hotwords_score": 50})
        assert st == 400
        st, _ = _client_request(port, "POST", "/api/dictionary", {"clear": True})
        assert st == 200 and wait_ready()["enabled"] is False
    finally:
        server.shutdown()
        server.server_close()
        host.close()


def test_page_has_the_dictionary_panel() -> None:
    from whisper_diarization_suite.benchmark.page import PAGE

    for needle in ('id="dict-file"', 'id="dict-apply"', 'id="dict-clear"', "/api/dictionary"):
        assert needle in PAGE


def test_web_api_accepts_csv_text_and_returns_it_for_the_editor() -> None:
    from whisper_diarization_suite.benchmark.engine import EngineHost
    from whisper_diarization_suite.benchmark.server import BenchmarkServer

    host = EngineHost(pipeline_factory=_FakePipeline, idle_stop_seconds=float("inf"))
    host.load("CPU")
    server = BenchmarkServer(("127.0.0.1", 0), host, max_upload_bytes=1_000_000)
    t = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    port = server.server_address[1]
    csv_text = "用語,読み,別名\n# コメント\n日向,ひなた\nクバネティス,くばねてぃす,クーベ|kube\n高田馬場\n"

    def wait_ready() -> dict:
        for _ in range(100):
            st, info = _client_request(port, "GET", "/api/dictionary")
            if host.state()["engine"]["ready"] and info.get("enabled"):
                return info
            time.sleep(0.05)
        raise AssertionError("engine not ready")

    try:
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": csv_text, "format": "auto"})
        assert st == 200 and res["ok"] and res["entries"] == 3
        assert res["path"].endswith("terms.csv")
        info = wait_ready()
        assert info["terms"] == 3 and info["aliases"] == 2 and info["reading_keys"] >= 2
        assert info["content"] == csv_text and info["format"] == "csv"
        # Plain one-term-per-line text is CSV with one column.
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": "占星学\n新決議案\n"})
        assert st == 200 and res["entries"] == 2
        # A bad boost points at the row.
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": "日向,ひなた,,strong", "format": "csv"})
        assert st == 400 and "boost" in res["error"]
        st, res = _client_request(port, "POST", "/api/dictionary", {"content": "# only a comment\n"})
        assert st == 400 and "用語がありません" in res["error"]
    finally:
        server.shutdown()
        server.server_close()
        host.close()
        zp.set_dictionary(None)


def test_page_has_the_dictionary_text_editor() -> None:
    from whisper_diarization_suite.benchmark.page import PAGE

    for needle in ('id="dict-text"', 'id="dict-format"', "format: $(\"dict-format\").value", ".csv"):
        assert needle in PAGE
