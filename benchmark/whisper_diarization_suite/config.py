"""Unused Whisper config stub — Zipformer factory replaces create_pipeline."""

from __future__ import annotations


class PipelineConfig:
    @staticmethod
    def windows_iris_xe(**kwargs):
        raise RuntimeError(
            "Whisper PipelineConfig is not used in sherpa-embed-asr. "
            "Pass pipeline_factory=zipformer_pipeline_factory to EngineHost."
        )
