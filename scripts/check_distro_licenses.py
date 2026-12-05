#!/usr/bin/env python3
"""Fail when a packed distribution contains something whose license asks for more than a notice.

    python3 scripts/check_distro_licenses.py <packed folder>

Run by scripts/pack_distro.sh, scripts/pack_distro_windows_cross.sh and
scripts/windows/pack_distro.ps1 on the staged folder. Every shipped component must be
"notice only" (MIT / BSD / Apache-2.0 / zlib / PSF / CC0 ...; see
licenses/THIRD_PARTY_NOTICES.md). scripts/check_licenses.py checks that the notices are
there; this one checks what is actually in the folder. The checks below catch the copyleft
or restricted pieces that upstream binaries pull in by default:

* sherpa-onnx 1.x default release builds statically link espeak-ng (GPL-3.0) for TTS: use
  the ``-no-tts`` archives (or build with -DSHERPA_ONNX_ENABLE_TTS=OFF). sherpa-onnx 2.x
  no longer uses espeak-ng.
* LFM2.5 (LFM Open License) and llama.cpp / ggml / libgomp: never bundled.
* PyAV / FFmpeg (LGPL, with GPL x264 / x265) and libsndfile (LGPL): not in the bench runtime.
* PortAudio ASIO builds (Steinberg ASIO SDK) in the sounddevice wheel.
* Berkeley DB (Sleepycat / AGPL) in python-build-standalone's _dbm module (older releases
  link it into libpython itself).
* libquadmath (LGPL-2.1) and libgfortran (GPL-3.0 + runtime exception) that numpy's wheels
  bundle with OpenBLAS (Linux: as files; Windows: linked into the OpenBLAS DLL).
* CC BY-NC samples from the suite tree.

Standard library only.
"""
from __future__ import annotations

import fnmatch
import sys
from pathlib import Path

# (glob on the path relative to the packed folder, reason). Matched case-insensitively.
FORBIDDEN_PATHS: tuple[tuple[str, str], ...] = (
    ("models/lfm", "LFM2.5 model (LFM Open License v1.0, commercial-use conditions)"),
    ("*.gguf", "LLM weights are not bundled (hosts bring their own)"),
    ("*LFM_Open_License*", "LFM is not bundled"),
    ("*libllama*", "llama.cpp is not bundled"),
    ("*llama.dll", "llama.cpp is not bundled"),
    ("*libggml*", "ggml is not bundled"),
    ("*ggml*.dll", "ggml is not bundled"),
    ("*libgomp*", "libgomp (GPL-3.0 + exception) is only needed by ggml"),
    ("*/site-packages/av", "PyAV bundles FFmpeg (LGPL) with GPL x264 / x265"),
    ("*/site-packages/av.libs", "PyAV's FFmpeg build (LGPL, with GPL x264 / x265)"),
    ("*/site-packages/av-*.dist-info", "PyAV"),
    ("*/site-packages/_soundfile_data", "libsndfile (LGPL-2.1)"),
    ("*/site-packages/soundfile*", "python-soundfile bundles libsndfile (LGPL-2.1)"),
    ("*libquadmath*", "libquadmath (LGPL-2.1) from numpy's manylinux wheel: build numpy without BLAS"),
    ("*libgfortran*", "libgfortran (GPL-3.0 + exception) from numpy's manylinux wheel: build numpy without BLAS"),
    ("*libx264*", "x264 (GPL-2.0)"),
    ("*libx265*", "x265 (GPL-2.0)"),
    ("*-asio.dll", "PortAudio built with the Steinberg ASIO SDK"),
    ("*/lib-dynload/_dbm.*", "Berkeley DB (Sleepycat / AGPL)"),
    ("*/lib-dynload/_gdbm.*", "GNU dbm (GPL-3.0)"),
    ("*/samples", "suite samples are CC BY-NC"),
)

# Byte markers of espeak-ng / piper-phonemize inside the sherpa-onnx C API library. Not "piper"
# alone: sherpa-onnx 2.x keeps Piper-format token readers without espeak-ng (and its message
# "espeak-ng is no longer used" does not match these).
TTS_MARKERS = (b"eSpeak NG", b"espeak_ng_", b"phonemize_eSpeak")
SHERPA_LIBS = ("sherpa-onnx-c-api.dll", "libsherpa-onnx-c-api.so", "libsherpa-onnx-c-api.dylib")
# The GCC Fortran runtime linked into a bundled binary (numpy's win_amd64 OpenBLAS DLL keeps
# the source paths of libgfortran, e.g. ".../gcc-10.3.0/libgfortran/runtime/error.c").
GFORTRAN_MARKERS = (b"/libgfortran/", b"\\libgfortran\\")
BINARY_SUFFIXES = (".dll", ".pyd", ".so", ".dylib")
# python-build-standalone up to 2024 linked _dbm (Berkeley DB 6) into libpython itself.
LIBPYTHON = ("libpython3*.so*", "libpython3*.dylib")
BDB_MARKER = b"Berkeley DB "


def find_problems(root: Path) -> list[str]:
    problems: list[str] = []
    flagged: list[str] = []  # folders already reported: their contents are not listed again
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        low = rel.lower()
        if any(low.startswith(f + "/") for f in flagged):
            continue
        for pattern, reason in FORBIDDEN_PATHS:
            if fnmatch.fnmatch(low, pattern.lower()) or fnmatch.fnmatch("/" + low, pattern.lower()):
                problems.append(f"{rel}: {reason}")
                if path.is_dir():
                    flagged.append(low)
                break
        if path.is_file() and path.name in SHERPA_LIBS:
            data = path.read_bytes()
            hits = [m.decode() for m in TTS_MARKERS if m in data]
            if hits:
                problems.append(
                    f"{rel}: sherpa-onnx built with TTS (espeak-ng, GPL-3.0; markers {hits}). "
                    "Use the sherpa-onnx '-no-tts' release or -DSHERPA_ONNX_ENABLE_TTS=OFF")
        if (path.is_file() and not path.is_symlink() and "site-packages/" in low
                and (low.endswith(BINARY_SUFFIXES) or ".so." in path.name)):
            data = path.read_bytes()
            if any(m in data for m in GFORTRAN_MARKERS):
                problems.append(f"{rel}: contains the libgfortran runtime (GPL-3.0 + exception): "
                                "build numpy without BLAS")
        if path.is_file() and not path.is_symlink() and any(fnmatch.fnmatch(path.name, g) for g in LIBPYTHON):
            if BDB_MARKER in path.read_bytes():
                problems.append(f"{rel}: Berkeley DB (Sleepycat / AGPL) linked into libpython: "
                                "use a python-build-standalone release with _dbm as its own module")
    # A bundled Python runtime ships its own license texts (the pack scripts copy them).
    if (root / "runtime/python").is_dir():
        for rel in ("licenses/CPython_LICENSE.txt", "licenses/python-runtime/README.txt",
                    "licenses/python-runtime/LICENSE.openssl-3.txt"):
            if not (root / rel).is_file():
                problems.append(f"{rel}: missing (python-build-standalone runtime/ is bundled)")
    if (root / "python/python.exe").is_file() and not (root / "licenses/CPython_LICENSE.txt").is_file():
        problems.append("licenses/CPython_LICENSE.txt: missing (embeddable CPython python/ is bundled)")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) != 2 or not Path(argv[1]).is_dir():
        print(__doc__.strip().splitlines()[2], file=sys.stderr)
        return 2
    problems = find_problems(Path(argv[1]))
    if problems:
        print("License check failed — not redistributable as notice-only:", file=sys.stderr)
        for p in problems:
            print(f"  {p}", file=sys.stderr)
        return 1
    print(f"License check OK: {argv[1]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
