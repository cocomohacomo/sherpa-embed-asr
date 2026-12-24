"""The app starts where the console's code page has no Japanese (a Western Windows, a redirected log)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def test_messages_in_a_code_page_without_japanese():
    app = Path(__file__).resolve().parents[1] / "asr_bench.py"
    env = dict(os.environ, PYTHONIOENCODING="cp1252")
    r = subprocess.run([sys.executable, str(app), "--help"], env=env, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr.decode("cp1252", "replace")
    assert b"--web" in r.stdout
