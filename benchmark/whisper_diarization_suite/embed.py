"""Embed helpers stubbed for Zipformer distro (no Whisper IR)."""

from __future__ import annotations

from typing import Any


def create_pipeline(config) -> Any:
    raise RuntimeError(
        "create_pipeline(Whisper) is disabled. Use zipformer_pipeline_factory."
    )


def describe_bundle() -> dict:
    """Paths shown on the environment tab (Zipformer, not Whisper IR)."""
    from whisper_diarization_suite.paths import install_root

    root = install_root()
    model = root / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    vad = root / "models" / "silero_vad.int8.onnx"
    return {
        "product": "sherpa-embed-asr",
        "asr": "zipformer-ja",
        "install_root": str(root),
        "zipformer_model_dir": str(model),
        "vad_model": str(vad),
    }


def validate_embed_bundle(config=None) -> list[str]:
    """Return missing Zipformer/VAD paths (empty = OK)."""
    from pathlib import Path

    from whisper_diarization_suite.paths import install_root

    root = install_root()
    missing: list[str] = []
    vad = root / "models" / "silero_vad.int8.onnx"
    model = root / "models" / "sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01"
    if not vad.is_file():
        missing.append(str(vad))
    if not model.is_dir():
        missing.append(str(model))
    return missing
