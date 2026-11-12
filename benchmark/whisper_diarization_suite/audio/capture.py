"""Microphone capture for mic-test / live (optional sounddevice)."""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from whisper_diarization_suite.errors import CaptureError

_WDM_KS = "Windows WDM-KS"


def list_input_devices() -> list[dict[str, Any]]:
    """録音できるデバイス一覧（host_api / is_default 付き）。

    Web UI は ``[host_api]`` を表示する。欠けると JSON ``null`` がそのまま
    「NULL」と見える。
    """
    try:
        import sounddevice as sd
    except ImportError:
        return []
    try:
        host_apis = [str(api["name"]) for api in sd.query_hostapis()]
        listed = list(sd.query_devices())
        default = _default_input_index(sd)
    except Exception as exc:  # noqa: BLE001 - PortAudio の失敗も表示に回す
        raise CaptureError(f"録音デバイスの一覧を取れません: {exc}") from exc

    devices: list[dict[str, Any]] = []
    for idx, info in enumerate(listed):
        channels = int(info.get("max_input_channels", 0))
        if channels <= 0:
            continue
        api = int(info.get("hostapi", -1))
        host_name = host_apis[api] if 0 <= api < len(host_apis) else "?"
        # Bluetooth 名などに改行が入ることがある。
        name = " ".join(str(info.get("name", idx)).split())
        devices.append(
            {
                "index": idx,
                "name": name,
                "host_api": host_name,
                "channels": channels,
                "default_samplerate": float(
                    info.get("default_samplerate", 16000)
                ),
                "default_rate": int(
                    round(float(info.get("default_samplerate", 16000)))
                ),
                "is_default": idx == default,
            }
        )
    return devices


def _default_input_index(sd: Any) -> int | None:
    """PortAudio の既定入力 index。取れなければ None。

    ``sounddevice.default.device`` は list/tuple ではなく
    ``_InputOutputPair``（``pair[0]`` が入力）になることが多い。
    """
    try:
        raw = sd.default.device
        idx: Any
        if isinstance(raw, (list, tuple)):
            idx = raw[0] if raw else None
        elif hasattr(raw, "__getitem__"):
            idx = raw[0]
        else:
            idx = getattr(raw, "input", raw)
        if idx is None:
            return None
        return int(idx)
    except Exception:  # noqa: BLE001
        return None


def prefer_stable_input_device(
    device: int | str | None,
) -> int | str | None:
    """WDM-KS を自動選択から外す（排他・幽霊デバイスが多い）。"""
    if device is not None:
        return device
    try:
        devices = list_input_devices()
    except CaptureError:
        return None
    stable = [d for d in devices if d.get("host_api") != _WDM_KS]
    for d in stable:
        if d.get("is_default"):
            return int(d["index"])
    return int(stable[0]["index"]) if stable else None


class MicrophoneStream:
    """Blocking frame iterator over the default (or named) input device."""

    def __init__(
        self,
        device: int | str | None = None,
        *,
        sample_rate: int = 16000,
        frames_per_buffer: int = 1600,
        channels: int = 1,
    ) -> None:
        self.device = prefer_stable_input_device(device)
        # >1: one microphone per speaker on a multichannel interface
        # (docs/MULTICHANNEL_PLAN.md); frames are then (n, channels)
        self.channels = max(1, int(channels))
        self.sample_rate = sample_rate
        self.frames_per_buffer = frames_per_buffer
        self._stream = None
        self._sd = None
        self.dropped_seconds = 0.0
        self.overflows = 0

    def __enter__(self) -> "MicrophoneStream":
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise CaptureError(
                "マイクには sounddevice が必要です（pip install sounddevice）。"
            ) from exc
        self._sd = sd
        try:
            self._stream = self._open(sd)
        except Exception as exc:  # noqa: BLE001
            if self.channels == 1:
                raise CaptureError(f"マイクを開けません: {exc}") from exc
            # the device refused that many channels at 16 kHz: one, as before
            self.channels = 1
            try:
                self._stream = self._open(sd)
            except Exception as exc2:  # noqa: BLE001
                raise CaptureError(f"マイクを開けません: {exc2}") from exc2
        return self

    def _open(self, sd):  # noqa: ANN001
        stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            blocksize=self.frames_per_buffer,
            device=self.device,
        )
        stream.start()
        return stream

    def __exit__(self, *args) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def describe(self) -> str:
        return f"device={self.device!r} channels={self.channels}"

    def frames(self, stop) -> Iterator[np.ndarray]:
        assert self._stream is not None
        while not stop.is_set():
            data, overflowed = self._stream.read(self.frames_per_buffer)
            if overflowed:
                self.overflows += 1
                self.dropped_seconds += (
                    self.frames_per_buffer / float(self.sample_rate)
                )
            arr = np.asarray(data, dtype=np.float32)
            yield arr.reshape(-1) if self.channels == 1 else arr.reshape(-1, self.channels)
