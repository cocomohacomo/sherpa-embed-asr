#!/usr/bin/env python3
"""Fail when a packed distribution contains something whose license asks for more than a notice.

    python3 scripts/check_distro_licenses.py <packed folder>

Run by scripts/pack_distro.sh, scripts/pack_distro_windows_cross.sh and
scripts/windows/pack_distro.ps1 on the staged folder. Every shipped component must be
"notice only" (MIT / BSD / Apache-2.0 / zlib / PSF / CC0 ...; see
benchmark/licenses/THIRD_PARTY_AND_SECRETS.md). The checks below catch the copyleft or
restricted pieces that upstream binaries pull in by default:

* sherpa-onnx's default release builds statically link espeak-ng (GPL-3.0) for TTS: use
  the ``-no-tts`` archives (or build with -DSHERPA_ONNX_ENABLE_TTS=OFF).
* LFM2.5 (LFM Open License) and llama.cpp / ggml / libgomp: never bundled.
* PyAV / FFmpeg (LGPL, with GPL x264 / x265) and libsndfile (LGPL): not in the bench runtime.
* PortAudio ASIO builds (Steinberg ASIO SDK) in the sounddevice wheel.
* Berkeley DB (Sleepycat) in python-build-standalone's _dbm module.
* libquadmath (LGPL-2.1) that numpy's Linux wheels bundle with OpenBLAS.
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
    ("*/site-packages/av.libs", "PyAV's FFmpeg build (LGPL / GPL)"),
    ("*/site-packages/av-*.dist-info", "PyAV"),
    ("*/site-packages/_soundfile_data", "libsndfile (LGPL-2.1)"),
    ("*/site-packages/soundfile*", "python-soundfile bundles libsndfile (LGPL-2.1)"),
    ("*libquadmath*", "libquadmath (LGPL-2.1) from numpy's manylinux wheel: build numpy without BLAS"),
    ("*libx264*", "x264 (GPL-2.0)"),
    ("*libx265*", "x265 (GPL-2.0)"),
    ("*-asio.dll", "PortAudio built with the Steinberg ASIO SDK"),
    ("*/lib-dynload/_dbm.*", "Berkeley DB (Sleepycat license)"),
    ("*/lib-dynload/_gdbm.*", "GNU dbm (GPL-3.0)"),
    ("*/samples", "suite samples are CC BY-NC"),
)

# Byte markers of espeak-ng / piper-phonemize inside the sherpa-onnx C API library.
TTS_MARKERS = (b"eSpeak NG", b"espeak_", b"phonemize_eSpeak", b"piper")
SHERPA_LIBS = ("sherpa-onnx-c-api.dll", "libsherpa-onnx-c-api.so", "libsherpa-onnx-c-api.dylib")


def find_problems(root: Path) -> list[str]:
    problems: list[str] = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root).as_posix()
        low = rel.lower()
        for pattern, reason in FORBIDDEN_PATHS:
            if fnmatch.fnmatch(low, pattern.lower()) or fnmatch.fnmatch("/" + low, pattern.lower()):
                problems.append(f"{rel}: {reason}")
                break
        if path.is_file() and path.name in SHERPA_LIBS:
            data = path.read_bytes()
            hits = [m.decode() for m in TTS_MARKERS if m in data]
            if hits:
                problems.append(
                    f"{rel}: sherpa-onnx built with TTS (espeak-ng, GPL-3.0; markers {hits}). "
                    "Use the sherpa-onnx '-no-tts' release or -DSHERPA_ONNX_ENABLE_TTS=OFF")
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
