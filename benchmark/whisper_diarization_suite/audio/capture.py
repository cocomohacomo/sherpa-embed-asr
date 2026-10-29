"""Microphone capture for mic-test / live (optional sounddevice)."""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from whisper_diarization_suite.errors import CaptureError


def list_input_devices() -> list[dict[str, Any]]:
    try:
        import sounddevice as sd
    except ImportError:
        return []
    devices = []
    for idx, info in enumerate(sd.query_devices()):
        if int(info.get("max_input_channels", 0)) <= 0:
            continue
        devices.append(
            {
                "index": idx,
                "name": info.get("name", str(idx)),
                "channels": int(info.get("max_input_channels", 0)),
                "default_samplerate": float(info.get("default_samplerate", 16000)),
            }
        )
    return devices


class MicrophoneStream:
    """Blocking frame iterator over the default (or named) input device."""

    def __init__(
        self,
        device: int | str | None = None,
        *,
        sample_rate: int = 16000,
        frames_per_buffer: int = 1600,
    ) -> None:
        self.device = device
        self.sample_rate = sample_rate
        self.frames_per_buffer = frames_per_buffer
        self._stream = None
        self._sd = None

    def __enter__(self) -> "MicrophoneStream":
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise CaptureError(
                "マイクには sounddevice が必要です（pip install sounddevice）。"
            ) from exc
        self._sd = sd
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                dtype="float32",
                blocksize=self.frames_per_buffer,
                device=self.device,
            )
            self._stream.start()
        except Exception as exc:  # noqa: BLE001
            raise CaptureError(f"マイクを開けません: {exc}") from exc
        return self

    def __exit__(self, *args) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def frames(self, stop) -> Iterator[np.ndarray]:
        assert self._stream is not None
        while not stop.is_set():
            data, overflowed = self._stream.read(self.frames_per_buffer)
            if overflowed:
                pass
            yield np.asarray(data, dtype=np.float32).reshape(-1)
