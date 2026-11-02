"""Example: wire sherpa-embed-asr Zipformer into the suite benchmark EngineHost.

The benchmark UI (console / wx / browser) talks only to ``EngineHost``.
ASR backend selection is isolated behind ``pipeline_factory``.

In the suite, the default factory builds Whisper OpenVINO via
``PipelineConfig.windows_iris_xe`` + ``create_pipeline``. For sherpa-embed-asr,
return a pipeline object that satisfies the same surface EngineHost uses:

Required surface (see ``source/.../benchmark/engine.py``):
- ``close()`` (and preferably context-manager)
- ``transcribe_file(path)`` returning a TranscriptResult-like object with
  ``segments``, ``duration_seconds`` / timing, warnings
- Stage timing accessible the way suite ``RealtimePipeline`` exposes it
  (EngineHost reads load / file / live timing fields already present on
  suite results — keep compatible dict/attr names or adapt EngineHost)
- Live path: EngineHost constructs suite ``LiveTranscriber(pipeline=...)``.
  Either keep a compatible LiveTranscriber shim, or fork ``engine.py`` live
  methods to call sherpa-embed-asr's streaming API directly.

Speaker count: leave unbounded (do not hard-cap num_speakers in the factory).
OpenVINO: prefer as default EP when packing for Iris Xe / Intel iGPU; CPU OK.
Language: JA.
"""

from __future__ import annotations

from typing import Any, Callable


PipelineFactory = Callable[[str], Any]


def zipformer_pipeline_factory(device: str) -> Any:
    """Build an sherpa-embed-asr pipeline for AUTO/GPU/CPU.

    Replace the body with the real distro constructor, e.g.::

        from sherpa_embed_asr import create_pipeline, PipelineConfig
        return create_pipeline(
            PipelineConfig.zipformer_openvino(asr_device=device.upper())
        )
    """
    device = (device or "AUTO").upper()
    raise NotImplementedError(
        f"Hook sherpa-embed-asr Zipformer here (device={device}). "
        "Return an object EngineHost can drive for file + live runs."
    )


def main() -> int:
    """Sketch of a distro entrypoint (do not ship Whisper create_pipeline)."""
    from whisper_diarization_suite.benchmark.console import run_console
    from whisper_diarization_suite.benchmark.engine import EngineHost

    host = EngineHost(
        pipeline_factory=zipformer_pipeline_factory,
        idle_stop_seconds=float("inf"),
    )
    return run_console(device="AUTO", host=host)


if __name__ == "__main__":
    raise SystemExit(main())
