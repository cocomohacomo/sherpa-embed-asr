"""Run a packed Windows zip the way a user's PC would.

    python scripts/windows/check_package.py --dist dist --flavor bench --work "%TEMP%\\配布 テスト"

Checks the .sha256, unzips below --work (give a name with spaces and Japanese), and with nothing but
Windows itself on PATH runs: the bundle check, a transcription (default and low-memory settings)
and, for the bench package, the browser app until it answers. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

NAMES = {"lib": "sherpa-embed-asr-lib", "python": "sherpa-embed-asr-python", "bench": "sherpa-embed-asr"}


def run(cmd: list, env: dict, cwd: Path, timeout: int = 300) -> str:
    print("+", *cmd, flush=True)
    r = subprocess.run([str(c) for c in cmd], env=env, cwd=cwd, timeout=timeout, capture_output=True)
    out = r.stdout.decode("utf-8", "replace")
    print(out[-3000:], flush=True)
    if r.returncode != 0:
        print(r.stderr.decode("utf-8", "replace")[-3000:], flush=True)
        raise SystemExit(f"exit {r.returncode}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dist", type=Path, required=True)
    ap.add_argument("--flavor", choices=NAMES, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--m4a", type=Path, help="an AAC file the packed library must decode (Media Foundation)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name = NAMES[a.flavor]
    zips = [z for z in a.dist.glob("*.zip") if z.name[len(name) + 1 :][:1].isdigit() and z.name.startswith(name)]
    assert len(zips) == 1, zips
    want = Path(f"{zips[0]}.sha256").read_text(encoding="ascii").split()[0]
    assert hashlib.sha256(zips[0].read_bytes()).hexdigest() == want, "sha256 differs"
    place = a.work / a.flavor
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(place)
    (root,) = place.iterdir()
    print(f"{zips[0].name}: {zips[0].stat().st_size / 1e6:.0f} MB, "
          f"unpacked {sum(f.stat().st_size for f in root.rglob('*') if f.is_file()) / 1e6:.0f} MB", flush=True)
    for f in ("configs/punct_ja_conv.bin", "configs/punct_ja_gru.bin", "licenses/punct_ja_conv.NOTICE.txt",
              "bin/vcruntime140.dll", "bin/msvcp140.dll"):
        assert (root / f).is_file(), f"missing {f}"
    win = Path(os.environ["SystemRoot"])
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("PYTHON", "ASR_", "SHERPA")) and k.upper() != "PATH"}
    env["PATH"] = f"{win / 'System32'};{win}"
    dll = root / "bin/sherpa_embed_asr.dll"
    needs = imports(dll)
    print("the DLL needs:", ", ".join(sorted(needs)), flush=True)
    assert not {n for n in needs if n.startswith("mf")}, "Media Foundation must be delay-loaded (Windows N)"
    run([root / "bin/asr_bundle_check.exe"], env, win)
    run([sys.executable, "-c", ENGINE], {**env, "PATH": f"{root / 'bin'};{env['PATH']}"}, win)
    wav = root / "testdata/fixtures/ja_synth_5s.wav"
    if a.m4a:
        run([sys.executable, "-c", DECODE, dll, a.m4a.resolve(), wav], env, win)
    if a.flavor == "lib":
        out = run([root / "bin/asr_events_jsonl.exe", wav, "--options", "emit_partials=0"], env, win)
        finals = [e["text"] for e in map(json.loads, filter(None, out.splitlines())) if e.get("type") == "final"]
        assert "".join(finals).strip(), "no text"
        return 0
    py = root / "python/python.exe" if a.flavor == "bench" else Path(sys.executable)
    smoke = root / ("benchmark/smoke_engine.py" if a.flavor == "bench" else "scripts/smoke_engine.py")
    for config in ("configs/asr_default.json", "configs/asr_low_mem.json"):
        run([py, "-B", smoke, "--root", root, "--engine", "native", "--config", config], env, win)
    if a.flavor == "bench":
        env["LOCALAPPDATA"] = str(place / "userdata")
        log = open(place / "web.log", "wb")
        p = subprocess.Popen([str(py), "-B", str(root / "benchmark/asr_bench.py"), "--web", "--no-browser"], env=env, cwd=win,
                             stdout=log, stderr=subprocess.STDOUT)
        try:
            page = b""
            for _ in range(60):
                time.sleep(1)
                assert p.poll() is None, "the app ended"
                for port in ports_in(place / "web.log"):
                    try:
                        page = urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5).read()
                    except OSError:
                        pass
                if page:
                    break
            assert b"<html" in page.lower(), "no page"
            print("bench app: page served,", len(page), "bytes", flush=True)
        finally:
            p.kill()
            p.wait()
            log.close()
            print((place / "web.log").read_text(encoding="utf-8", errors="replace")[-2000:])
    return 0


# the AAC file against the WAV it was made from: the length, and the loudness
# in 50 ms steps (a wrong format read gave pieces of speech with silence between)
DECODE = """
import ctypes, sys
L = ctypes.CDLL(sys.argv[1])
def decode(path):
    x, n, ch, sr = ctypes.POINTER(ctypes.c_float)(), ctypes.c_int64(), ctypes.c_int32(), ctypes.c_int32()
    fmt, err = ctypes.create_string_buffer(16), ctypes.create_string_buffer(256)
    rc = L.asr_audio_decode_file(path.encode(), ctypes.byref(x), ctypes.byref(n), ctypes.byref(ch), ctypes.byref(sr), fmt, 16, err, 256)
    print(ascii(path), rc, fmt.value, n.value, ch.value, sr.value, err.value)
    if rc != 0:
        sys.exit(1)
    step = sr.value // 20 * ch.value
    v = x[: n.value * ch.value]
    return n.value / sr.value, [(sum(s * s for s in v[i : i + step]) / step) ** 0.5 for i in range(0, len(v) - step, step)]
def corr(a, b):
    k = min(len(a), len(b)); a, b = a[:k], b[:k]; ma, mb = sum(a) / k, sum(b) / k
    return sum((p - ma) * (q - mb) for p, q in zip(a, b)) / (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b) + 1e-30) ** 0.5
(ta, a), (tb, b) = decode(sys.argv[2]), decode(sys.argv[3])
like = max(max(corr(a[d:], b), corr(a, b[d:])) for d in range(4))  # up to 150 ms of codec delay
print("seconds", round(ta, 3), round(tb, 3), "alike", round(like, 3))
sys.exit(0 if abs(ta - tb) < 0.2 and like > 0.9 else 1)
"""


# as a host that has only bin\\ on PATH: System32's onnxruntime.dll must not win, and
# the speaker model must load
ENGINE = """
import ctypes, sys
L = ctypes.CDLL("sherpa_embed_asr.dll", winmode=0)
L.asr_engine_create_ex.restype = ctypes.c_void_p
for f in (L.asr_engine_is_ready, L.asr_engine_last_error, L.asr_engine_init_warnings, L.asr_engine_destroy):
    f.argtypes = [ctypes.c_void_p]
L.asr_engine_last_error.restype = ctypes.c_char_p
L.asr_engine_init_warnings.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
e = L.asr_engine_create_ex(None, b"config=configs/asr_diarization.json")
w = ctypes.create_string_buffer(4096)
L.asr_engine_init_warnings(e, w, 4096)
print("engine through PATH: ready", L.asr_engine_is_ready(e), L.asr_engine_last_error(e), "warnings", w.value)
ok = L.asr_engine_is_ready(e) and b"missing" not in w.value and b"failed" not in w.value
L.asr_engine_destroy(e)
sys.exit(0 if ok else 1)
"""


def imports(dll: Path) -> set[str]:
    """DLL names of the import table (needed to load; delay-loaded ones are in another table)."""
    b = dll.read_bytes()
    pe = struct.unpack_from("<I", b, 0x3C)[0]
    sections, opt_size = struct.unpack_from("<H", b, pe + 6)[0], struct.unpack_from("<H", b, pe + 20)[0]
    table = [struct.unpack_from("<4I", b, pe + 24 + opt_size + 40 * i + 8) for i in range(sections)]

    def at(rva: int) -> int:
        return next(rva - va + raw for size, va, raw_size, raw in table if va <= rva < va + max(size, raw_size))

    out, p = set(), at(struct.unpack_from("<I", b, pe + 24 + 112 + 8)[0])
    while (name := struct.unpack_from("<I", b, p + 12)[0]) != 0:
        o = at(name)
        out.add(b[o : b.index(0, o)].decode("ascii").lower())
        p += 20
    return out


def ports_in(log: Path) -> list[str]:
    return re.findall(r"127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    raise SystemExit(main())
