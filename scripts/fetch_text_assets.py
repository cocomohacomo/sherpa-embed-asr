#!/usr/bin/env python3
"""Collect the assets of the text stages (正文化 / context correction) into ./models.

Both stages score with the character n-gram in configs/ (seibunka_ngram.bin, in the
repository); 正文化 needs the kana-kanji table besides. No LLM is fetched: the in-process
LLM scorer is retired (an external LLM reads llm_context, docs/LLM_INTERFACE.md).

    python scripts/fetch_text_assets.py            # skips what is present
    python scripts/fetch_text_assets.py --force    # re-download and rebuild

Produces (docs/SEIBUNKA.md):

* ``models/seibunka/kana_kanji.tsv`` + ``NOTICE`` — reading → spelling table built by
  ``scripts/build_kana_kanji_dict.py`` from the open-source Mozc dictionary
  (google/mozc ``src/data/dictionary_oss``; IPAdic / ICOT terms, Okinawa dictionary).

Standard library only. Honors HTTPS_PROXY and SSL_CERT_FILE / REQUESTS_CA_BUNDLE; falls back
to ``curl`` when urllib fails. Override: ASR_MOZC_BASE_URL.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOZC_BASE = os.environ.get("ASR_MOZC_BASE_URL",
                           "https://raw.githubusercontent.com/google/mozc/master/src/data/dictionary_oss")
MOZC_FILES = [f"dictionary{i:02d}.txt" for i in range(10)] + ["id.def", "README.txt"]


def _context() -> ssl.SSLContext:
    ca = os.environ.get("SSL_CERT_FILE") or os.environ.get("REQUESTS_CA_BUNDLE")
    return ssl.create_default_context(cafile=ca) if ca and Path(ca).is_file() else ssl.create_default_context()


def download(url: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    part = dst.with_name(dst.name + ".part")
    print(f"  GET {url}", flush=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "sherpa-embed-asr-fetch/1"})
        with urllib.request.urlopen(req, context=_context(), timeout=120) as r, open(part, "wb") as fh:
            shutil.copyfileobj(r, fh, 1 << 20)
    except Exception as e:  # noqa: BLE001 — proxies that urllib cannot speak to: try curl
        if not shutil.which("curl"):
            raise
        print(f"  urllib failed ({e}); retrying with curl", flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(part), url], check=True)
    part.replace(dst)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_seibunka(models: Path, force: bool) -> None:
    out = models / "seibunka/kana_kanji.tsv"
    if out.is_file() and (out.parent / "NOTICE").is_file() and not force:
        print(f"present: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
        return
    with tempfile.TemporaryDirectory(prefix="mozc_") as tmp:
        src = Path(tmp)
        for name in MOZC_FILES:
            download(f"{MOZC_BASE}/{name}", src / name)
        subprocess.run([sys.executable, str(ROOT / "scripts/build_kana_kanji_dict.py"),
                        "--mozc", str(src), "--out", str(out)], check=True)
    print(f"  {out.name}: {out.stat().st_size / 1e6:.1f} MB sha256={sha256(out)[:16]}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    ap.add_argument("--force", action="store_true", help="re-download and rebuild")
    ap.add_argument("--only", choices=("seibunka",), default=None,
                    help="one asset (the only one: seibunka; kept for older scripts)")
    a = ap.parse_args()
    fetch_seibunka(a.models, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
