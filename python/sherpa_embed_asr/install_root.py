"""Install-root discovery + bundle validation (mirrors src/install_root.cpp).

Relative model / config paths resolve against the install root instead of
the process's working directory. Order: explicit root →
``$SHERPA_EMBED_ASR_ROOT`` → nearest ancestor of this package holding the
bundle marker ``sherpa_embed_asr_manifest.json`` or ``models/silero_vad.int8.onnx``
→ the current directory.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Optional

from .config_schema import default as _default

MANIFEST = "sherpa_embed_asr_manifest.json"
# the default speech model (config_schema.json names it, nothing else does)
ASR_MODEL_FILES = tuple(str(_default(k)) for k in ("encoder", "decoder", "joiner", "tokens"))
REQUIRED_FILES = (
    "models/silero_vad.int8.onnx",
    *(f"{_default('model_dir')}/{f}" for f in ASR_MODEL_FILES),
    # speaker embedding: the split CAM++ (C++ default) or the whole model ("a|b": either)
    "models/campplus_split/campplus_trunk.onnx|models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
    "models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx",
    "configs/punct_ja_conv.bin",
)


def asr_model_dir(root: str | Path) -> Path:
    """The folder of the default speech model under an install root."""
    return Path(root) / str(_default("model_dir"))


def _looks_like_root(d: Path) -> bool:
    return (d / MANIFEST).is_file() or (d / "models" / "silero_vad.int8.onnx").is_file()


def discover_install_root(explicit: Optional[str | Path] = None) -> Path:
    if explicit:
        return Path(explicit)
    env = os.environ.get("SHERPA_EMBED_ASR_ROOT", "").strip()
    if env:
        return Path(env)
    for d in Path(__file__).resolve().parents:
        if _looks_like_root(d):
            return d
    return Path.cwd()


def default_root(explicit: Optional[str | Path] = None) -> Path:
    """The install root as an absolute path, for the classes that load the
    native library: as :func:`discover_install_root`, and with neither an env
    root nor a bundle around, the checkout this package is in (its ``build``
    may hold the library before any model is there)."""
    if explicit is not None:
        return Path(explicit).resolve()
    here = Path(__file__).resolve()
    if os.environ.get("SHERPA_EMBED_ASR_ROOT", "").strip() or any(_looks_like_root(d) for d in here.parents):
        return discover_install_root().resolve()
    return here.parents[2]


def validate_bundle(
    root: Optional[str | Path] = None, *, verify_hashes: bool = False
) -> list[str]:
    """Problems found (empty list = complete). Optionally checks sha256."""
    base = discover_install_root(root)
    problems = [f"missing: {f}" for f in REQUIRED_FILES if not any((base / x).is_file() for x in f.split("|"))]
    man = base / MANIFEST
    if verify_hashes and man.is_file():
        for entry in json.loads(man.read_text(encoding="utf-8")).get("files", []):
            p = base / entry["path"]
            if not p.is_file():
                problems.append(f"missing: {entry['path']}")
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for block in iter(lambda: fh.read(1 << 20), b""):
                    h.update(block)
            if h.hexdigest() != entry["sha256"]:
                problems.append(f"corrupt: {entry['path']}")
    return problems
