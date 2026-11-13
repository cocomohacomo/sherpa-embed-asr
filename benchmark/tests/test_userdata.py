"""ベンチの設定・声紋 DB・用語辞書をユーザーフォルダに置く（userdata.py）。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from whisper_diarization_suite.benchmark import userdata
from whisper_diarization_suite.benchmark.engine import EngineHost
from whisper_diarization_suite.benchmark.userdata import UserSettings


@pytest.fixture()
def udir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "user"
    monkeypatch.setenv(userdata.ENV_USER_DIR, str(d))
    return d


def test_user_dir_is_private_and_settings_round_trip(udir: Path) -> None:
    s = UserSettings()
    assert s.path == udir / "settings.json"
    s.update(device="CPU", text_options={"seibunka": False})
    s.update(device=None)  # None は消す
    again = UserSettings()
    assert again.get("text_options") == {"seibunka": False} and again.get("device") is None
    assert again.get("version") == userdata.SETTINGS_VERSION
    if os.name != "nt":
        assert (udir.stat().st_mode & 0o777) == 0o700
        assert (s.path.stat().st_mode & 0o777) == 0o600
    assert not list(udir.glob("*.tmp"))


def test_default_is_the_os_user_folder_and_run_folder_data_moves(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "dist"
    (root / "userdata").mkdir(parents=True)
    (root / "userdata" / "settings.json").write_text('{"device": "AUTO"}', encoding="utf-8")
    monkeypatch.delenv(userdata.ENV_USER_DIR, raising=False)
    monkeypatch.setenv("SHERPA_EMBED_ASR_ROOT", str(root))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "local"))
    monkeypatch.setattr(userdata.sys, "platform", "linux")
    d = userdata.user_dir()
    assert d == tmp_path / "local" / "sherpa-embed-asr"
    assert UserSettings().get("device") == "AUTO"  # 実行フォルダの userdata から引き継いだ
    assert not (root / "userdata" / "settings.json").exists()


def test_broken_settings_are_set_aside(udir: Path) -> None:
    udir.mkdir(parents=True)
    (udir / "settings.json").write_text("{broken", encoding="utf-8")
    s = UserSettings()
    assert s.snapshot() == {}
    assert (udir / "settings.json.broken").is_file()


def test_voiceprint_store_moves_out_of_the_install_folder(udir: Path, tmp_path: Path) -> None:
    root = tmp_path / "install"
    old = userdata.legacy_voiceprint_store(root)
    old.parent.mkdir(parents=True)
    old.write_bytes(b"OEDSTOR2-test")
    from zipformer_pipeline import default_voiceprint_store

    path = default_voiceprint_store(root)
    assert path == udir / "voiceprints.oed"
    assert path.read_bytes() == b"OEDSTOR2-test" and not old.exists()
    # 新しい場所にあれば、古い場所のものには触らない
    old.write_bytes(b"other")
    assert default_voiceprint_store(root) == path and old.exists()


class _Pipe:
    def __init__(self, device: str = "CPU", **kwargs) -> None:  # noqa: ANN003
        self.kwargs = kwargs
        self.ready = False
        self.loading = False
        self.asr_device = device
        self.stats = None
        self.on_diagnostic = None
        self.warmup_breakdown: dict = {}
        self.terms: list[str] = []
        self.streaming_engine = self

    def start_warmup(self):  # noqa: ANN202
        from concurrent.futures import Future

        f: Future[float] = Future()
        self.ready = True
        f.set_result(0.0)
        return f

    def set_hotwords(self, terms: list[str]) -> dict:
        self.terms = list(terms)
        return self.hotwords()

    def hotwords(self) -> dict:
        return {"terms": [t for t in self.terms if t != "読めない語"], "rejected":
                [t for t in self.terms if t == "読めない語"], "available": True}

    def edit_final(self, t0: float, t1: float, text: str, learn: bool) -> dict:
        if learn:
            self.terms.append("学んだ語")
        return {"ok": True}

    def close(self, timeout: float = 30.0) -> None:
        self.ready = False


def _factory(made: list):  # noqa: ANN202
    def make(device: str, enable_diarization=None, enable_voiceprint=None,  # noqa: ANN001
             der_profile=None, text_options=None) -> _Pipe:
        p = _Pipe(device, enable_diarization=enable_diarization, enable_voiceprint=enable_voiceprint,
                  der_profile=der_profile, text_options=text_options)
        made.append(p)
        return p
    return make


def _wait_ready(host: EngineHost, made: list, n: int) -> _Pipe:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        if len(made) >= n and made[n - 1].ready and host.state()["engine"]["ready"]:
            return made[n - 1]
        time.sleep(0.02)
    raise AssertionError("engine did not load")


def test_screen_choices_are_saved_and_come_back(udir: Path) -> None:
    made: list[_Pipe] = []
    host = EngineHost(pipeline_factory=_factory(made), system_info=dict, diarization=True,
                      voiceprint=False, settings=UserSettings())
    host.load("CPU")
    _wait_ready(host, made, 1)
    host.set_text_options({"seibunka": False, "input_mode": "separate"})
    _wait_ready(host, made, 2)
    host.set_turn_options({"max_gap_seconds": 2.5})
    host.set_hotwords(["議事録", "読めない語"])
    host.edit_final(0.0, 1.0, "直した文", True)
    host.set_diarization(False)
    _wait_ready(host, made, 3)
    host.close()

    saved = json.loads((udir / "settings.json").read_text(encoding="utf-8"))
    assert saved["device"] == "CPU"
    assert saved["diarization"] is False and saved["voiceprint"] is False
    assert saved["text_options"] == {"seibunka": False, "input_mode": "separate"}
    assert saved["turn_options"]["max_gap_seconds"] == 2.5
    assert saved["hotwords"] == ["議事録", "学んだ語", "読めない語"]

    # 次の起動: 発話のまとめ方と会議中の用語が戻る
    made2: list[_Pipe] = []
    host2 = EngineHost(pipeline_factory=_factory(made2), system_info=dict,
                       text_options=saved["text_options"], settings=UserSettings())
    assert host2.turn_options.max_gap_seconds == 2.5
    host2.load("CPU")
    p = _wait_ready(host2, made2, 1)
    assert p.kwargs["text_options"] == {"seibunka": False, "input_mode": "separate"}
    deadline = time.monotonic() + 2
    while not p.terms and time.monotonic() < deadline:
        time.sleep(0.02)
    assert p.terms == ["議事録", "学んだ語", "読めない語"]
    host2.close()


def test_dictionary_is_kept_in_the_user_folder(udir: Path) -> None:
    pytest.importorskip("sherpa_embed_asr.textpost")
    made: list[_Pipe] = []
    s = UserSettings()
    host = EngineHost(pipeline_factory=_factory(made), system_info=dict, settings=s)
    try:
        r = host.set_dictionary('[{"term": "議事録"}]', 3.0, "json")
        assert Path(r["path"]) == udir / "terms.json"
        assert s.get("dictionary") == {"path": str(udir / "terms.json"), "cleared": False, "hotwords_score": 3.0}
        _wait_ready(host, made, 1)
        host.set_dictionary(None, None)
        assert not (udir / "terms.json").exists() and s.get("dictionary")["cleared"] is True
    finally:
        host.close()
        from zipformer_pipeline import set_dictionary

        set_dictionary(None)
        import zipformer_pipeline as zp

        zp._DICT_OVERRIDE.update({"path": None, "hotwords_score": None, "cleared": False})


def test_asr_bench_starts_with_the_saved_choices_unless_given(udir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asr_bench

    UserSettings().update(device="AUTO", diarization=True, voiceprint=False, der_profile=False,
                          text_options={"seibunka": False, "correction": True})
    seen: dict = {}

    class _Host:
        def __init__(self, pipeline_factory, **kw) -> None:  # noqa: ANN001, ANN003
            seen.update(kw)

    for name in ("ASR_ENABLE_DIARIZATION", "ASR_VOICEPRINT", "ASR_DER_PROFILE", "ASR_SEIBUNKA", "ASR_CORRECTION"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("whisper_diarization_suite.benchmark.engine.EngineHost", _Host)
    monkeypatch.setattr("whisper_diarization_suite.benchmark.serve",
                        lambda **kw: seen.setdefault("device", kw["device"]) and 0)
    assert asr_bench.main(["--web", "--no-browser"]) == 0
    assert seen["device"] == "AUTO"
    assert seen["diarization"] is True and seen["voiceprint"] is False  # web 既定は声紋 ON だが前回 OFF
    assert seen["text_options"] == {"seibunka": False, "correction": True}
    assert seen["settings"] is not None

    # コマンドラインで指定したものはそちらが優先
    seen.clear()
    monkeypatch.delenv("ASR_SEIBUNKA", raising=False)
    assert asr_bench.main(["--web", "--no-browser", "--asr-device", "CPU", "--no-diarization",
                           "--correction"]) == 0
    assert seen["device"] == "CPU" and seen["diarization"] is False
    assert seen["text_options"] == {"seibunka": False}

    seen.clear()
    assert asr_bench.main(["--web", "--no-browser", "--no-user-settings"]) == 0
    assert seen["settings"] is None and seen["device"] == "CPU" and seen["voiceprint"] is True


def test_python_reference_engine_never_uses_the_encrypted_store(udir: Path, tmp_path: Path,
                                                               monkeypatch: pytest.MonkeyPatch) -> None:
    import zipformer_pipeline as zp

    monkeypatch.setattr(zp, "engine_kind", lambda root=None: "native")
    assert zp.voiceprint_store_for(tmp_path) == udir / "voiceprints.oed"
    monkeypatch.setattr(zp, "engine_kind", lambda root=None: "python")
    assert zp.voiceprint_store_for(tmp_path) == udir / "voiceprints-python-plain.oed"
