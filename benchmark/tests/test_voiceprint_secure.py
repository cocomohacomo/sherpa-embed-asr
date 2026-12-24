"""Encrypted voiceprint store end to end (C++ engine) and erasing one speaker
(docs/VOICEPRINT_ENCRYPTION.md)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from sherpa_embed_asr.audio_io import read_audio, write_wav  # noqa: E402
from sherpa_embed_asr.install_root import asr_model_dir

_ROOT = Path(__file__).resolve().parents[2]
_WAVS = asr_model_dir(_ROOT) / "test_wavs"


def _pipe():  # noqa: ANN202
    from zipformer_pipeline import ZipformerRealtimePipeline, engine_kind

    if engine_kind(_ROOT) != "native":
        pytest.skip("native engine required")
    p = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=True, enable_voiceprint=True)
    p.start_warmup().result(timeout=180)
    return p


@pytest.mark.skipif(not (_WAVS / "1.wav").is_file(), reason="model missing")
def test_store_is_encrypted_reopens_and_one_speaker_can_be_erased(tmp_path: Path,
                                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SHERPA_EMBED_ASR_USER_DIR", str(tmp_path))
    monkeypatch.delenv("OED_PROFILES", raising=False)
    a, _ = read_audio(_WAVS / "1.wav")
    b, _ = read_audio(_WAVS / "5.wav")
    p = _pipe()
    try:
        p.enroll_speaker(np.tile(a, 3), "yamada", "山田")
        p.enroll_speaker(np.tile(b, 3), "sato", "佐藤")
        saved = Path(p.save_voiceprints()["saved"])
    finally:
        p.close()
    assert saved == tmp_path / "voiceprints.oed"
    disk = saved.read_bytes()
    assert disk[:8] == b"SEAVPE01"
    for secret in ("yamada", "山田", "sato", "佐藤"):
        assert secret.encode("utf-8") not in disk
    if os.name != "nt":
        assert (saved.stat().st_mode & 0o077) == 0
        assert ((tmp_path / "voiceprints.oed.key").stat().st_mode & 0o077) == 0

    p = _pipe()
    try:
        ids = {r["id"] for r in p.voiceprint_state()["profiles"]}
        assert ids == {"yamada", "sato"}
        r = p.delete_voiceprint("yamada")
        assert r["deleted"] == "yamada" and {x["id"] for x in r["profiles"]} == {"sato"}
        with pytest.raises(RuntimeError):
            p.delete_voiceprint("nobody")
    finally:
        p.close()
    # erased from the file at once (no explicit save)
    p = _pipe()
    try:
        assert {r["id"] for r in p.voiceprint_state()["profiles"]} == {"sato"}
    finally:
        p.close()

    # altered file: not opened, and never overwritten by the next save
    bad = bytearray(saved.read_bytes())
    bad[-5] ^= 1
    saved.write_bytes(bytes(bad))
    p = _pipe()
    try:
        assert p.voiceprint_state()["profiles"] == []
        with pytest.raises(RuntimeError):
            p.save_voiceprints()
    finally:
        p.close()
    assert saved.read_bytes() == bytes(bad)


@pytest.mark.skipif(not (_WAVS / "1.wav").is_file(), reason="model missing")
def test_identification_off_enrolls_into_the_library_store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Voiceprint identification off: the panel still lists, enrolls and erases one
    person, through the library's store (asr_voiceprint_db_*), and an engine
    started with identification on afterwards sees them."""
    from zipformer_pipeline import ZipformerRealtimePipeline, engine_kind

    if engine_kind(_ROOT) != "native":
        pytest.skip("native engine required")
    monkeypatch.setenv("SHERPA_EMBED_ASR_USER_DIR", str(tmp_path))
    monkeypatch.delenv("OED_PROFILES", raising=False)
    a, _ = read_audio(_WAVS / "1.wav")
    b, _ = read_audio(_WAVS / "5.wav")
    p = ZipformerRealtimePipeline(device="CPU", root=_ROOT, enable_diarization=True, enable_voiceprint=False)
    p.start_warmup().result(timeout=180)
    try:
        r = p.enroll_speaker(np.tile(a, 3), "yamada", "山田")
        assert r["ok"] and r["samples"] > 0
        p.enroll_speaker(np.tile(b, 3), "sato", "佐藤")
        assert {x["id"] for x in p.voiceprint_state()["profiles"]} == {"yamada", "sato"}
        r = p.delete_voiceprint("sato")
        assert {x["id"] for x in r["profiles"]} == {"yamada"}
    finally:
        p.close()
    disk = (tmp_path / "voiceprints.oed").read_bytes()
    assert disk[:8] == b"SEAVPE01" and "山田".encode() not in disk
    p = _pipe()  # identification on: the same store
    try:
        assert {x["id"]: x["name"] for x in p.voiceprint_state()["profiles"]} == {"yamada": "山田"}
    finally:
        p.close()
