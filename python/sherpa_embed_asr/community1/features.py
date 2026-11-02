"""Speaker-embedding filterbanks (suite-compatible).

- ``log_mel_fbank``: encoder_mean path
- ``kaldi_fbank``: community1 / WeSpeaker-compatible path

Ported from whisper-diarization-suite (MIT) ``diarization/features.py``.
"""

from __future__ import annotations

import numpy as np

_WIN = 400
_HOP = 160
_N_MELS = 80
_FILTERS: np.ndarray | None = None

_KALDI_FRAME = 400
_KALDI_SHIFT = 160
_KALDI_FFT = 512
_KALDI_PREEMPH = 0.97
_KALDI_LOW_HZ = 20.0
_FLOAT_EPS = float(np.finfo(np.float32).eps)
_KALDI_FILTERS: np.ndarray | None = None


def flat_mono_f32(
    samples: np.ndarray,
    sample_rate: int,
    target_rate: int = 16000,
) -> np.ndarray:
    """Flatten to mono float32; linear-resample if rates differ."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0 or sample_rate == target_rate:
        return audio
    if sample_rate <= 0 or target_rate <= 0:
        raise ValueError("sample rates must be positive")
    duration = audio.size / float(sample_rate)
    n_out = max(1, int(round(duration * target_rate)))
    x_old = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def log_mel_fbank(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Return (frames, 80) mean-normalized log-mel."""
    samples = flat_mono_f32(audio, sample_rate)
    sample_rate = 16000
    if samples.size < _WIN:
        samples = np.pad(samples, (0, _WIN - samples.size))
    count = 1 + (samples.size - _WIN) // _HOP
    window = np.hanning(_WIN).astype(np.float32)
    framed = np.lib.stride_tricks.sliding_window_view(samples, _WIN)
    framed = framed[::_HOP][:count]
    spectrum = np.fft.rfft(framed * window, axis=1)
    power = spectrum.real.astype(np.float32) ** 2
    power += spectrum.imag.astype(np.float32) ** 2
    mel = power @ _mel_filters(power.shape[1], sample_rate).T
    log_mel = np.log(np.maximum(mel, 1e-10)).astype(np.float32)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel


def kaldi_fbank(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """Kaldi-compatible fbank (frames, 80), frame-mean subtracted."""
    samples = flat_mono_f32(audio, sample_rate).astype(np.float64) * 32768.0
    if samples.size < _KALDI_FRAME:
        samples = np.pad(samples, (0, _KALDI_FRAME - samples.size))
    count = 1 + (samples.size - _KALDI_FRAME) // _KALDI_SHIFT
    frames = np.lib.stride_tricks.sliding_window_view(
        samples, _KALDI_FRAME
    )[::_KALDI_SHIFT][:count]
    frames = frames - frames.mean(axis=1, keepdims=True)
    shifted = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - _KALDI_PREEMPH * shifted
    window = 0.54 - 0.46 * np.cos(
        2 * np.pi * np.arange(_KALDI_FRAME) / (_KALDI_FRAME - 1)
    )
    spectrum = np.fft.rfft(frames * window, n=_KALDI_FFT, axis=1)
    power = spectrum.real**2 + spectrum.imag**2
    mel = power[:, : _KALDI_FFT // 2] @ _kaldi_filters().T
    log_mel = np.log(np.maximum(mel, _FLOAT_EPS)).astype(np.float32)
    return log_mel - log_mel.mean(axis=0, keepdims=True)


def _mel_filters(n_bins: int, sample_rate: int) -> np.ndarray:
    global _FILTERS
    if _FILTERS is not None and _FILTERS.shape[1] == n_bins:
        return _FILTERS
    low = _hz_to_mel(0.0)
    high = _hz_to_mel(sample_rate / 2.0)
    points = np.linspace(low, high, _N_MELS + 2)
    hz = _mel_to_hz(points)
    bins = np.floor((n_bins - 1) * 2 * hz / sample_rate).astype(int)
    filters = np.zeros((_N_MELS, n_bins), dtype=np.float32)
    for index in range(_N_MELS):
        left = int(bins[index])
        center = int(bins[index + 1])
        right = int(bins[index + 2])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        rising = np.arange(left, center)
        falling = np.arange(center, right)
        rising = rising[(rising >= 0) & (rising < n_bins)]
        falling = falling[(falling >= 0) & (falling < n_bins)]
        if rising.size:
            filters[index, rising] = (rising - left) / float(center - left)
        if falling.size:
            filters[index, falling] = (right - falling) / float(
                right - center
            )
    _FILTERS = filters
    return filters


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _kaldi_filters() -> np.ndarray:
    global _KALDI_FILTERS
    if _KALDI_FILTERS is not None:
        return _KALDI_FILTERS
    sample_rate = 16000.0
    bins = _KALDI_FFT // 2
    width = sample_rate / _KALDI_FFT

    def mel(hz: np.ndarray | float) -> np.ndarray:
        return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)

    low, high = mel(_KALDI_LOW_HZ), mel(sample_rate / 2.0)
    delta = (high - low) / (_N_MELS + 1)
    centers = mel(width * np.arange(bins))
    filters = np.zeros((_N_MELS, bins), dtype=np.float64)
    for index in range(_N_MELS):
        left = low + index * delta
        center = left + delta
        right = center + delta
        rising = (centers - left) / (center - left)
        falling = (right - centers) / (right - center)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))
    _KALDI_FILTERS = filters
    return filters
