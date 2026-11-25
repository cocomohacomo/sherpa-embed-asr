"""Audio files for the bench app: any format the dialogs offer, as 16 kHz float32.

Decode order: the C++ library (``asr_audio_decode_file``: WAV / W64 / RF64 /
AIFF, FLAC, MP3, Ogg Vorbis, CAF; M4A / AAC / MP4 / WMA through Windows Media
Foundation) → ``ffmpeg`` on PATH (installed by the user, not shipped: M4A / AAC
outside Windows, Ogg Opus) → stdlib ``wave`` for integer PCM WAV. No LGPL / GPL
decoder ships with the app. Split out of zipformer_pipeline.py (which
re-exports these names).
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
# Decoded by the OS (Windows) or ffmpeg: FFmpeg used to resample these itself, so they keep an
# anti-aliased resampler (api.Resampler) instead of the plain one the PCM formats always used.
_OS_CODECS = {"AAC", "WMA", "ALAC", "MF"}


def _decode(path: Path) -> tuple[np.ndarray, int, int, str, bool]:
    """(frames × channels float32, rate, channels, format, anti-aliased resampling) by the first
    decoder that reads it. The last is true for what FFmpeg used to decode and resample (the OS
    codecs, and whatever the ffmpeg fallback reads); the PCM / FLAC / MP3 / Vorbis formats keep the
    resampling they always had."""
    from sherpa_embed_asr.audio_io import AudioDecodeError, decode_audio, native_decoder_available

    errors: list[str] = []
    if native_decoder_available():
        try:
            data, sr, fmt = decode_audio(path)
            return data, sr, data.shape[1], fmt, fmt.upper() in _OS_CODECS
        except AudioDecodeError as exc:
            errors.append(f"library: {exc}")
    try:
        return _read_with_ffmpeg_cli(path)
    except Exception as exc:  # noqa: BLE001 - try the next decoder
        errors.append(f"ffmpeg_cli: {exc}")
    if path.suffix.lower() == ".wav":
        try:
            mono, sr, ch, fmt = _read_wav_pcm(path)
            return mono.reshape(-1, 1), sr, ch, fmt, False
        except Exception as exc:  # noqa: BLE001
            errors.append(f"wav_pcm: {exc}")
    hint = ""
    if path.suffix.lower() in (".m4a", ".mp4", ".aac", ".m4b", ".mov", ".webm", ".3gp", ".wma", ".opus"):
        hint = "（M4A / AAC / WMA は Windows で読めます。他の OS では ffmpeg を入れるか WAV / FLAC / MP3 に変換してください）"
    raise ValueError(
        f"未対応または破損した音声です（{path.name} / {path.suffix.lower() or 'noext'}）。"
        f"対応: {SUPPORTED_AUDIO_LABEL}{hint}。詳細: {' / '.join(errors)}"
    )


def _to_16k(pcm: np.ndarray, sr: int, anti_alias: bool) -> np.ndarray:
    if int(sr) == _TARGET_SR:
        return pcm
    if anti_alias:
        from sherpa_embed_asr.api import Resampler

        return Resampler(int(sr), _TARGET_SR)(pcm)
    return _resample_mono(pcm, int(sr), _TARGET_SR)


def load_audio_mono_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Load audio as float32 mono @ 16 kHz (resample / downmix as needed)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    data, sr, channels, fmt, anti_alias = _decode(path)
    if data.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    source_rate = int(sr)  # ffmpeg without ffprobe: 16 kHz (it does not say the source rate)
    pcm = np.ascontiguousarray(_to_16k(mono, int(sr), anti_alias), dtype=np.float32)
    return pcm, {
        "source_rate": source_rate,
        "source_channels": int(channels),
        "resampled": int(sr) != _TARGET_SR,
        "format": str(fmt or path.suffix.lstrip(".")).upper(),
        "path": str(path),
    }


def load_audio_channels_16k(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """Every channel at 16 kHz: (frames, channels) float32 (multichannel input,
    docs/MULTICHANNEL_PLAN.md). One channel, or a file the decoders give as one
    channel: load_audio_mono_16k's 1-D array."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    data, sr, channels, fmt, anti_alias = _decode(path)
    if data.ndim != 2 or data.shape[1] < 2:
        return load_audio_mono_16k(path)
    chans = [_to_16k(data[:, k], int(sr), anti_alias) for k in range(data.shape[1])]
    n = min(len(c) for c in chans)
    pcm = np.ascontiguousarray(np.stack([c[:n] for c in chans], axis=1), dtype=np.float32)
    if pcm.size == 0:
        raise ValueError(f"無音または空のファイルです: {path.name}")
    return pcm, {"source_rate": int(sr), "source_channels": int(data.shape[1]),
                 "resampled": int(sr) != _TARGET_SR, "format": str(fmt or path.suffix.lstrip(".")).upper(),
                 "path": str(path)}


def _probe(exe: str, path: Path) -> tuple[int, int, str] | None:
    """(rate, channels, codec) of the first audio stream by ``ffprobe`` beside ``ffmpeg``, or None."""
    import json
    import shutil
    import subprocess

    probe = shutil.which("ffprobe") or str(Path(exe).with_name("ffprobe" + Path(exe).suffix))
    if not Path(probe).is_file() and shutil.which(probe) is None:
        return None
    try:
        out = subprocess.run([probe, "-v", "error", "-select_streams", "a:0", "-show_entries",
                              "stream=sample_rate,channels,codec_name", "-of", "json", str(path)],
                             capture_output=True, check=False, timeout=60)
        st = json.loads(out.stdout or b"{}").get("streams") or []
        if not st:
            return None
        return int(st[0]["sample_rate"]), int(st[0]["channels"]), str(st[0].get("codec_name") or "").upper()
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def _read_with_ffmpeg_cli(path: Path) -> tuple[np.ndarray, int, int, str, bool]:
    """``ffmpeg`` on PATH (the user's own install, not shipped): float32 frames at the file's own rate
    and channels when ``ffprobe`` tells them (resampled like the OS decoders' output), else mono 16 kHz."""
    import shutil
    import subprocess

    exe = shutil.which("ffmpeg")
    if exe is None:
        raise RuntimeError("ffmpeg が見つかりません")
    info = _probe(exe, path)
    rate, channels, codec = info if info else (_TARGET_SR, 1, path.suffix.lstrip(".").upper())
    proc = subprocess.run(
        [exe, "-nostdin", "-v", "error", "-i", str(path), "-vn", "-ac", str(channels),
         "-ar", str(rate), "-f", "f32le", "-"],
        capture_output=True, check=False, timeout=600,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:])
    data = np.frombuffer(proc.stdout, dtype="<f4").copy()
    data = data[: data.size - data.size % channels].reshape(-1, channels)
    return data, rate, channels, codec, True  # FFmpeg-decoded: resampled anti-aliased, as before


def _read_wav_pcm(path: Path) -> tuple[np.ndarray, int, int, str]:
    """Minimal stdlib fallback for integer PCM WAV (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import read_wav

    with wave.open(str(path), "rb") as wf:
        channels = int(wf.getnchannels())
    pcm, sr = read_wav(path)
    return pcm, int(sr), channels, "WAV"


def _resample_mono(pcm: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase (scipy) or linear resample (sherpa_embed_asr.audio_io)."""
    from sherpa_embed_asr.audio_io import resample

    return resample(pcm, src_sr, dst_sr)
