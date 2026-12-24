"""Run a packed Windows zip the way a user's PC would.

    python scripts/windows/check_package.py --dist dist --flavor bench --work %TEMP%

Checks the .sha256, unzips to a folder whose name has spaces and Japanese, and with nothing but
Windows itself on PATH runs: the bundle check, a transcription (default and low-memory settings)
and, for the bench package, the browser app until it answers. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name = NAMES[a.flavor]
    zips = [z for z in a.dist.glob("*.zip") if z.name[len(name) + 1 :][:1].isdigit() and z.name.startswith(name)]
    assert len(zips) == 1, zips
    want = Path(f"{zips[0]}.sha256").read_text(encoding="ascii").split()[0]
    assert hashlib.sha256(zips[0].read_bytes()).hexdigest() == want, "sha256 differs"
    place = a.work / "配布 テスト" / a.flavor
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
    run([root / "bin/asr_bundle_check.exe"], env, win)
    wav = root / "testdata/fixtures/ja_synth_5s.wav"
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


def ports_in(log: Path) -> list[str]:
    import re

    return re.findall(r"127\.0\.0\.1:(\d+)", log.read_text(encoding="utf-8", errors="replace"))


if __name__ == "__main__":
    raise SystemExit(main())
