"""scripts/check_distro_licenses.py: notice-only gate for packed distributions."""

from __future__ import annotations

import importlib.util
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_distro_licenses.py"
_spec = importlib.util.spec_from_file_location("check_distro_licenses", _SCRIPT)
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)  # type: ignore[union-attr]


def _touch(root: Path, rel: str, data: bytes = b"") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def test_clean_package_passes(tmp_path: Path) -> None:
    _touch(tmp_path, "lib/libsherpa-onnx-c-api.so", b"\x7fELF ... Expect a wespeaker or a 3d-speaker model")
    _touch(tmp_path, "python/Lib/site-packages/_sounddevice_data/portaudio-binaries/libportaudio64bit.dll")
    _touch(tmp_path, "runtime/python/lib/python3.11/lib-dynload/_ssl.cpython-311-x86_64-linux-gnu.so")
    _touch(tmp_path, "python/Lib/site-packages/sounddevice.py")
    assert check.find_problems(tmp_path) == []
    assert check.main(["x", str(tmp_path)]) == 0


def test_flags_copyleft_and_restricted_pieces(tmp_path: Path) -> None:
    _touch(tmp_path, "bin/sherpa-onnx-c-api.dll", b"MZ ... phonemize_eSpeak ... eSpeak NG")
    _touch(tmp_path, "models/lfm/LFM2.5-230M-ja-Q8_0.gguf")
    _touch(tmp_path, "lib/libgomp.so.1")
    _touch(tmp_path, "python/Lib/site-packages/av.libs/libx264-165.dll")
    _touch(tmp_path, "python/Lib/site-packages/_soundfile_data/libsndfile_x64.dll")
    _touch(tmp_path, "python/Lib/site-packages/_sounddevice_data/portaudio-binaries/libportaudio64bit-asio.dll")
    _touch(tmp_path, "runtime/python/lib/python3.11/lib-dynload/_dbm.cpython-311-x86_64-linux-gnu.so")
    _touch(tmp_path, "runtime/python/lib/python3.11/site-packages/numpy.libs/libquadmath-96973f99.so.0.0.0")
    _touch(tmp_path, "benchmark/samples/dialogue01.wav")
    text = "\n".join(check.find_problems(tmp_path))
    for needle in ("espeak-ng", "models/lfm", ".gguf", "libgomp", "x264", "libsndfile", "ASIO",
                   "Berkeley DB", "libquadmath", "CC BY-NC"):
        assert needle in text, needle
    assert check.main(["x", str(tmp_path)]) == 1
