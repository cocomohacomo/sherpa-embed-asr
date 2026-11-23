#!/usr/bin/env python3
"""Collect the assets of the text stages (正文化 / context correction) into ./models.

正文化 needs only the kana-kanji table (its scorer, configs/seibunka_ngram.bin, is in
the repository); llm-jp-3-150m is the scorer of the context correction (llama.cpp
builds; without it the correction uses the n-gram). LFM2.5 only with --only lfm.

    python scripts/fetch_text_assets.py            # all (skips what is present)
    python scripts/fetch_text_assets.py --force    # re-download and rebuild

Produces (docs/SEIBUNKA.md, docs/LFM_CORRECTION.md):

* ``models/llm/llm-jp-3-150m-Q8_0.gguf`` — llm-jp/llm-jp-3-150m (Apache-2.0) converted
  to GGUF Q8_0 by ``scripts/convert_llmjp_gguf.py`` (needs numpy and gguf).
* ``models/lfm/LFM2.5-230M-ja-Q8_0.gguf`` (``--only lfm``) — LiquidAI/LFM2.5-230M-GGUF Q8_0, vocabulary
  pruned to Japanese by ``scripts/prune_lfm_vocab.py`` (needs numpy);
  ``models/lfm/LICENSE`` (LFM Open License v1.0, read it before shipping).
* ``models/seibunka/kana_kanji.tsv`` + ``NOTICE`` — reading → spelling table built by
  ``scripts/build_kana_kanji_dict.py`` from the open-source Mozc dictionary
  (google/mozc ``src/data/dictionary_oss``; IPAdic / ICOT terms, Okinawa dictionary).

Standard library only (plus numpy, and gguf for the llm-jp conversion). Honors HTTPS_PROXY and
SSL_CERT_FILE / REQUESTS_CA_BUNDLE; falls back to ``curl`` when urllib fails.
Overrides: ASR_LLMJP_BASE_URL, ASR_LFM_GGUF_URL, ASR_LFM_LICENSE_URL, ASR_MOZC_BASE_URL.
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
HF = "https://huggingface.co/LiquidAI/LFM2.5-230M-GGUF/resolve/main"
LFM_URL = os.environ.get("ASR_LFM_GGUF_URL", f"{HF}/LFM2.5-230M-Q8_0.gguf")
LFM_LICENSE_URL = os.environ.get("ASR_LFM_LICENSE_URL", f"{HF}/LICENSE")
LLMJP_BASE = os.environ.get("ASR_LLMJP_BASE_URL", "https://huggingface.co/llm-jp/llm-jp-3-150m/resolve/main")
LLMJP_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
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


def fetch_lfm(models: Path, force: bool, keep_full: bool) -> None:
    out = models / "lfm/LFM2.5-230M-ja-Q8_0.gguf"
    lic = models / "lfm/LICENSE"
    if force or not lic.is_file():
        download(LFM_LICENSE_URL, lic)
    if out.is_file() and not force:
        print(f"present: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
        return
    full = models / "lfm/LFM2.5-230M-Q8_0.gguf"
    if force or not full.is_file():
        download(LFM_URL, full)
    print("pruning the vocabulary to Japanese ...", flush=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/prune_lfm_vocab.py"), str(full), str(out)], check=True)
    if not keep_full:
        full.unlink()
    print(f"  {out.name}: {out.stat().st_size / 1e6:.0f} MB sha256={sha256(out)[:16]}")


def fetch_llm(models: Path, force: bool) -> None:
    out = models / "llm/llm-jp-3-150m-Q8_0.gguf"
    if out.is_file() and not force:
        print(f"present: {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}")
        return
    try:
        import gguf  # noqa: F401 — the converter writes the GGUF with it
    except ImportError:
        raise SystemExit("llm-jp-3-150m: the conversion needs the gguf package (python -m pip install gguf numpy)")
    with tempfile.TemporaryDirectory(prefix="llmjp_") as tmp:
        src = Path(tmp)
        for name in LLMJP_FILES:
            download(f"{LLMJP_BASE}/{name}", src / name)
        print("converting llm-jp-3-150m to GGUF Q8_0 ...", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/convert_llmjp_gguf.py"), str(src), str(out)], check=True)
    print(f"  {out.name}: {out.stat().st_size / 1e6:.0f} MB sha256={sha256(out)[:16]}")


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
    ap.add_argument("--keep-full", action="store_true", help="keep the unpruned GGUF")
    ap.add_argument("--only", choices=("llm", "lfm", "seibunka"), default=None,
                    help="one asset (default: seibunka and llm; lfm only when named)")
    a = ap.parse_args()
    if a.only in (None, "seibunka"):
        fetch_seibunka(a.models, a.force)
    if a.only in (None, "llm"):
        fetch_llm(a.models, a.force)
    if a.only == "lfm":
        fetch_lfm(a.models, a.force, a.keep_full)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
