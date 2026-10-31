"""community-1 ONNX paths, readiness, and fetch helpers.

Models are **not** git-vendored (large binaries). Fetch opt-in via
``ASR_FETCH_COMMUNITY1=1`` / ``scripts/fetch_models.*``.

License: CC BY 4.0 (pyannote community-1 derivatives). See
``benchmark/licenses/community1.NOTICE.txt``.
"""

from __future__ import annotations

import os
import shutil
import urllib.request
from pathlib import Path
from typing import Sequence

SEGMENTATION_ONNX = "segmentation-community-1.onnx"
EMBEDDING_ONNX = "embedding_encoder.onnx"
PROJECTION_WEIGHT = "resnet_seg_1_weight.npy"
PROJECTION_BIAS = "resnet_seg_1_bias.npy"

# Required for opt-in community1 (encoder_mean path matches suite batch DER).
REQUIRED_FILES: tuple[str, ...] = (SEGMENTATION_ONNX, EMBEDDING_ONNX)
# Needed only when speaker_embedding == "community1".
PROJECTION_FILES: tuple[str, ...] = (PROJECTION_WEIGHT, PROJECTION_BIAS)

_HF_SEG = (
    "https://huggingface.co/altunenes/"
    "speaker-diarization-community-1-onnx/resolve/main/"
    + SEGMENTATION_ONNX
)
_HF_ENC = (
    "https://huggingface.co/welcomyou/"
    "pyannote-community-1-onnx-split/resolve/main/"
    + EMBEDDING_ONNX
)
_HF_W = (
    "https://huggingface.co/welcomyou/"
    "pyannote-community-1-onnx-split/resolve/main/"
    + PROJECTION_WEIGHT
)
_HF_B = (
    "https://huggingface.co/welcomyou/"
    "pyannote-community-1-onnx-split/resolve/main/"
    + PROJECTION_BIAS
)

_DEFAULT_URLS: dict[str, str] = {
    SEGMENTATION_ONNX: _HF_SEG,
    EMBEDDING_ONNX: _HF_ENC,
    PROJECTION_WEIGHT: _HF_W,
    PROJECTION_BIAS: _HF_B,
}


class Community1ModelError(RuntimeError):
    """Missing or unreadable community-1 ONNX / projection."""


def default_model_dir(root: Path | str | None = None) -> Path:
    """Resolve ``models/diarization`` under repo/install root."""
    override = os.environ.get("ASR_COMMUNITY1_MODEL_DIR")
    if override:
        return Path(override).expanduser().resolve()
    if root is not None:
        return (Path(root) / "models" / "diarization").resolve()
    # Prefer cwd/models/diarization (harness resolves config relative to --root).
    cwd = Path.cwd() / "models" / "diarization"
    if cwd.is_dir():
        return cwd.resolve()
    return (Path(__file__).resolve().parents[3] / "models" / "diarization")


def resolve_model_file(
    filename: str,
    model_dir: Path | str | None = None,
) -> Path | None:
    """Return absolute path if ``filename`` exists under model_dir."""
    base = Path(model_dir) if model_dir else default_model_dir()
    path = base / filename
    return path.resolve() if path.is_file() else None


def missing_files(
    model_dir: Path | str | None = None,
    *,
    need_projection: bool = False,
) -> list[str]:
    """Filenames still missing for a runnable community-1 stack."""
    names: Sequence[str] = (
        REQUIRED_FILES + PROJECTION_FILES
        if need_projection
        else REQUIRED_FILES
    )
    return [
        name
        for name in names
        if resolve_model_file(name, model_dir) is None
    ]


def models_ready(
    model_dir: Path | str | None = None,
    *,
    need_projection: bool = False,
) -> bool:
    """True when required ONNX files are present."""
    return not missing_files(model_dir, need_projection=need_projection)


def require_model_file(
    filename: str,
    model_dir: Path | str | None = None,
) -> Path:
    """Resolve or raise ``Community1ModelError`` with install hint."""
    path = resolve_model_file(filename, model_dir)
    if path is None:
        base = Path(model_dir) if model_dir else default_model_dir()
        raise Community1ModelError(
            f"community-1 model missing: {base / filename}. "
            "Set ASR_FETCH_COMMUNITY1=1 and re-run "
            "scripts/fetch_models.sh (or windows/fetch_models.ps1)."
        )
    return path


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        urllib.request.urlretrieve(url, tmp)  # noqa: S310 — curated HF URLs
        tmp.replace(dest)
    finally:
        if tmp.is_file():
            tmp.unlink(missing_ok=True)


def fetch_community1_models(
    model_dir: Path | str | None = None,
    *,
    include_projection: bool = True,
    prefer_suite_copy: bool = True,
) -> Path:
    """Download (or copy from local suite) community-1 ONNX files.

    Returns the model directory. Never commits binaries — caller keeps
    them under gitignored ``models/diarization/``.
    """
    dest = Path(model_dir) if model_dir else default_model_dir()
    dest.mkdir(parents=True, exist_ok=True)

    suite_root = Path(
        os.environ.get(
            "WHISPER_DIARIZATION_SUITE_ROOT",
            r"D:\DX\whisper-suite",
        )
    )
    suite_dia = suite_root / "models" / "diarization"

    names = list(REQUIRED_FILES)
    if include_projection:
        names.extend(PROJECTION_FILES)

    for name in names:
        target = dest / name
        if target.is_file():
            continue
        suite_src = suite_dia / name
        if prefer_suite_copy and suite_src.is_file():
            shutil.copy2(suite_src, target)
            continue
        url = os.environ.get(
            f"ASR_COMMUNITY1_URL_{name.upper().replace('.', '_').replace('-', '_')}",
            _DEFAULT_URLS[name],
        )
        _download(url, target)
    return dest.resolve()
