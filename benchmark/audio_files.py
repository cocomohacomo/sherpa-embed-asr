"""Audio files for the bench app: any format the dialogs offer, as 16 kHz float32.

Decode order: soundfile (libsndfile) → PyAV (bundled FFmpeg; AAC / M4A / MP4 …)
→ ffmpeg on PATH → stdlib wave for 16-bit PCM WAV. Split out of
zipformer_pipeline.py (which re-exports these names).
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np

_TARGET_SR = 16000
SUPPORTED_AUDIO_LABEL = "WAV / FLAC / OGG / MP3 / M4A / AAC / AIFF / CAF"
SUPPORTED_AUDIO_SUFFIXES = (
    ".wav",
    ".flac",
    ".ogg",
    ".oga",
    ".opus",
    ".mp3",
    ".m4a",
    ".mp4",
    ".aac",
    ".aiff",
    ".aif",
    ".caf",
    ".w64",
    ".rf64",
)
# libsndfile cannot read these containers / codecs: go straight to FFmpeg.
_FFMPEG_FIRST = (".m4a", ".mp4", ".aac", ".m4b", ".mov", ".webm", ".3gp", ".wma")


def load_audio_mono_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load audio as float32 mono @ 16 kHz (resample / downmix as needed)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    suffix = path.suffix.lower()
    readers = [_read_with_soundfile, _read_with_av, _read_with_ffmpeg_cli]
    if suffix in _FFMPEG_FIRST:
        readers = [_read_with_av, _read_with_ffmpeg_cli, _read_with_soundfile]
    if suffix == ".wav":
        readers.append(_read_wav_pcm)
    errors: list[str] = []
    for reader in readers:
        try:
            got = reader(path)
            pcm, sr, channels, fmt = got[:4]
            # FFmpeg readers resample themselves; they report the source rate.
            source_rate = int(got[4]) if len(got) > 4 else int(sr)
            break
        except Exception as exc:  # noqa: BLE001 — try the next decoder
            errors.append(f"{reader.__name__.removeprefix('_read_')}: {exc}")
    else:
        hint = ""
        if suffix in _FFMPEG_FIRST:
            hint = "（M4A / AAC は PyAV が必要です: pip install av）"
        raise ValueError(
            f"未対応または破損した音声です（{path.name} / {suffix or 'noext'}）。"
            f"対応: {SUPPORTED_AUDIO_LABEL}{hint}。詳細: {' / '.join(errors)}"
        )

    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    resampled = source_rate != _TARGET_SR
    if int(sr) != _TARGET_SR:
        pcm = _resample_mono(pcm, int(sr), _TARGET_SR)
    pcm = np.ascontiguousarray(pcm, dtype=np.float32)
    return pcm, {
        "source_rate": source_rate,
        "source_channels": int(channels),
        "resampled": resampled,
        "format": str(fmt or suffix.lstrip(".")).upper(),
        "path": str(path),
    }


def load_audio_channels_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Every channel at 16 kHz: (frames, channels) float32 (multichannel input,
    docs/MULTICHANNEL_PLAN.md). One channel, or a file soundfile cannot read:
    load_audio_mono_16k's 1-D array."""
    path = Path(path)
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    except Exception:  # noqa: BLE001 — FFmpeg containers etc.: mono as before
        return load_audio_mono_16k(path)
    if data.ndim != 2 or data.shape[1] < 2:
        return load_audio_mono_16k(path)
    chans = [data[:, k] if int(sr) == _TARGET_SR else _resample_mono(data[:, k], int(sr), _TARGET_SR)
             for k in range(data.shape[1])]
    n = min(len(c) for c in chans)
    pcm = np.ascontiguousarray(np.stack([c[:n] for c in chans], axis=1), dtype=np.float32)
    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    return pcm, {"source_rate": int(sr), "source_channels": int(data.shape[1]),
                 "resampled": int(sr) != _TARGET_SR, "format": path.suffix.lstrip(".").upper(), "path": str(path)}


def _read_with_soundfile(
    path: Path,
) -> tuple[np.ndarray, int, int, str]:
    try:
        import soundfile as sf
    except ImportError as exc:
        raise RuntimeError(
            "soundfile が必要です: pip install soundfile"
        ) from exc
    data, sr = sf.read(str(path), always_2d=True, dtype="float32")
    channels = int(data.shape[1]) if data.ndim == 2 else 1
    if channels > 1:
        mono = data.mean(axis=1)
    else:
        mono = data[:, 0]
    info = sf.info(str(path))
    fmt = getattr(info, "format", None) or path.suffix.lstrip(".")
    return mono.astype(np.float32, copy=False), int(sr), channels, str(fmt)


def _read_with_av(path: Path) -> tuple[np.ndarray, int, int, str, int]:
    """Decode any FFmpeg-readable file (AAC / M4A …) to float32 mono 16 kHz."""
    try:
        import av  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyAV がありません（pip install av）") from exc
    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("音声トラックがありません")
        stream = container.streams.audio[0]
        channels = int(stream.codec_context.channels or 1)
        source_rate = int(stream.codec_context.sample_rate or _TARGET_SR)
        fmt = str(stream.codec_context.name or path.suffix.lstrip(".")).upper()
        resampler = av.AudioResampler(format="flt", layout="mono", rate=_TARGET_SR)
        chunks: list[np.ndarray] = []
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush
            chunks.append(out.to_ndarray().reshape(-1))
    pcm = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)
    return pcm, _TARGET_SR, channels, fmt, source_rate


def _read_with_ffmpeg_cli(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Last resort: ``ffmpeg`` on PATH → raw float32 mono 16 kHz."""
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg が見つかりません")
    proc = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", "1",
         "-ar", str(_TARGET_SR), "-f", "f32le", "-"],
        capture_output=True, check=False, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:])
    return np.frombuffer(proc.stdout, dtype="<f4").copy(), _TARGET_SR, 1, path.suffix.lstrip(".").upper()


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Minimal stdlib fallback for 16-bit PCM WAV (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import read_wav

    with wave.open(str(path), "rb") as wf:
        channels = int(wf.getnchannels())
    pcm, sr = read_wav(path)
    return pcm, int(sr), channels, "WAV"


def _resample_mono(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase (scipy) or linear resample (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import resample

    return resample(pcm, src_sr, dst_sr)
