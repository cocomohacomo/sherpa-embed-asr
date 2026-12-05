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


def _runtime_licenses(root: Path) -> None:
    for rel in ("licenses/CPython_LICENSE.txt", "licenses/python-runtime/README.txt",
                "licenses/python-runtime/LICENSE.openssl-3.txt"):
        _touch(root, rel, b"text")


def test_clean_package_passes(tmp_path: Path) -> None:
    # sherpa-onnx 2.x: Piper token readers and "espeak-ng is no longer used", no espeak-ng itself
    _touch(tmp_path, "lib/libsherpa-onnx-c-api.so",
           b"\x7fELF ReadPiperTokens ... espeak-ng is no longer used ... 3d-speaker")
    _touch(tmp_path, "python/Lib/site-packages/_sounddevice_data/portaudio-binaries/libportaudio64bit.dll")
    _touch(tmp_path, "runtime/python/lib/libpython3.11.so.1.0", b"\x7fELF Python 3.11.15")
    _touch(tmp_path, "runtime/python/lib/python3.11/lib-dynload/_ssl.cpython-311-x86_64-linux-gnu.so")
    _touch(tmp_path, "python/Lib/site-packages/sounddevice.py")
    _touch(tmp_path, "python/Lib/site-packages/numpy/_core/_multiarray_umath.cp311-win_amd64.pyd",
           b"MZ ... lapack_lite")
    _touch(tmp_path, "python/python.exe")
    _runtime_licenses(tmp_path)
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
    _touch(tmp_path, "runtime/python/lib/libpython3.11.so.1.0", b"\x7fELF Berkeley DB 6.0.19: (May 31, 2013)")
    _touch(tmp_path, "runtime/python/lib/python3.11/site-packages/numpy.libs/libquadmath-96973f99.so.0.0.0")
    _touch(tmp_path, "runtime/python/lib/python3.11/site-packages/numpy.libs/libgfortran-040039e1.so.5.0.0")
    _touch(tmp_path, "python/Lib/site-packages/numpy.libs/libscipy_openblas64_-13e2df51.dll",
           b"MZ ... ../../../gcc-10.3.0/libgfortran/runtime/error.c ...")
    _touch(tmp_path, "benchmark/samples/dialogue01.wav")
    problems = check.find_problems(tmp_path)
    text = "\n".join(problems)
    for needle in ("espeak-ng", "models/lfm", "libgomp", "x264", "libsndfile", "ASIO",
                   "Berkeley DB", "linked into libpython", "libquadmath", "libgfortran", "libgfortran runtime", "CC BY-NC",
                   "python-runtime/README.txt", "CPython_LICENSE.txt"):
        assert needle in text, needle
    # a flagged folder is reported once, not with every file in it
    assert sum("models/lfm" in p for p in problems) == 1
    assert check.main(["x", str(tmp_path)]) == 1
