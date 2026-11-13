"""Audio file decoders that ship no codec of their own (benchmark app, file runs).

The distributed bench runtime contains no FFmpeg (PyAV) and no libsndfile: their licenses
(LGPL, GPL x264 / x265) ask for more than a notice. Instead:

* WAV / RF64 (PCM 8–32 bit, IEEE float 32 / 64, WAVE_FORMAT_EXTENSIBLE) are parsed here with
  numpy (:func:`read_wav`).
* Everything else is decoded by the operating system, whose vendor licenses the codecs
  (AAC / MP3 patents included):

  - Windows: Media Foundation's Source Reader (:func:`read_with_media_foundation`) — M4A / MP4 /
    AAC, MP3, WMA, FLAC (Windows 10+), ALAC, WAV. Windows "N" editions need the Media Feature
    Pack.
  - macOS: ``afconvert`` (:func:`read_with_afconvert`) — every Core Audio format.
  - Elsewhere there is no OS decoder: the caller falls back to ``ffmpeg`` on PATH, or to
    soundfile / PyAV when the user installed them.

Every reader returns ``(frames, sample_rate, format_name)`` with ``frames`` float32 of shape
(n, channels). Standard library + numpy only.
"""

from __future__ import annotations

import ctypes
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# --- WAV ---------------------------------------------------------------------------------

_WAVE_FORMAT_PCM = 0x0001
_WAVE_FORMAT_IEEE_FLOAT = 0x0003
_WAVE_FORMAT_EXTENSIBLE = 0xFFFE
# KSDATAFORMAT_SUBTYPE_PCM / _IEEE_FLOAT share this tail after the 2-byte format tag.
_EXTENSIBLE_TAIL = bytes.fromhex("000000001000800000aa00389b71")


def read_wav(path: Path | str) -> tuple[np.ndarray, int, str]:
    """Parse a RIFF / RF64 WAVE file into float32 (frames, channels)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) < 12 or data[8:12] != b"WAVE" or data[:4] not in (b"RIFF", b"RF64"):
        raise ValueError("WAV（RIFF/WAVE）ではありません")
    rf64_data_size: int | None = None
    fmt: tuple[int, int, int, int] | None = None  # tag, channels, rate, bits
    payload: memoryview | None = None
    pos = 12
    view = memoryview(data)
    while pos + 8 <= len(data):
        cid = data[pos:pos + 4]
        (size,) = struct.unpack_from("<I", data, pos + 4)
        body = pos + 8
        if cid == b"ds64" and size >= 16:
            (rf64_data_size,) = struct.unpack_from("<Q", data, body + 8)
        elif cid == b"fmt " and size >= 16:
            tag, channels, rate, _byte_rate, _align, bits = struct.unpack_from("<HHIIHH", data, body)
            if tag == _WAVE_FORMAT_EXTENSIBLE:
                if size < 40 or data[body + 26:body + 40] != _EXTENSIBLE_TAIL:
                    raise ValueError("未対応の WAVE_FORMAT_EXTENSIBLE です")
                (tag,) = struct.unpack_from("<H", data, body + 24)
            fmt = (tag, channels, rate, bits)
        elif cid == b"data":
            if size == 0xFFFFFFFF and rf64_data_size is not None:
                size = rf64_data_size
            payload = view[body:min(body + size, len(data))]  # tolerate a truncated last chunk
            if fmt is not None:
                break
        pos = body + size + (size & 1)
    if fmt is None or payload is None:
        raise ValueError("WAV に fmt / data チャンクがありません")
    tag, channels, rate, bits = fmt
    if channels < 1 or rate < 1:
        raise ValueError("WAV のチャンネル数 / サンプリング周波数が不正です")
    width = bits // 8
    usable = len(payload) - len(payload) % (width * channels)
    raw = bytes(payload[:usable])
    if tag == _WAVE_FORMAT_PCM and bits == 8:
        pcm = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128.0) / 128.0
    elif tag == _WAVE_FORMAT_PCM and bits == 16:
        pcm = np.frombuffer(raw, "<i2").astype(np.float32) / 32768.0
    elif tag == _WAVE_FORMAT_PCM and bits == 24:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        pcm = v.astype(np.float32) / float(1 << 23)
    elif tag == _WAVE_FORMAT_PCM and bits == 32:
        pcm = (np.frombuffer(raw, "<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
    elif tag == _WAVE_FORMAT_IEEE_FLOAT and bits == 32:
        pcm = np.frombuffer(raw, "<f4").astype(np.float32)
    elif tag == _WAVE_FORMAT_IEEE_FLOAT and bits == 64:
        pcm = np.frombuffer(raw, "<f8").astype(np.float32)
    else:
        raise ValueError(f"未対応の WAV 形式です（format {tag:#06x}, {bits} bit）")
    return pcm.reshape(-1, channels), int(rate), "WAV"


# --- Windows: Media Foundation -----------------------------------------------------------

_MF_VERSION = 0x00020070  # MF_SDK_VERSION << 16 | MF_API_VERSION
_MF_SOURCE_READER_FIRST_AUDIO_STREAM = 0xFFFFFFFD
_MF_SOURCE_READER_ALL_STREAMS = 0xFFFFFFFE
_MF_SOURCE_READERF_ENDOFSTREAM = 0x2
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106: COM already initialised as STA — usable

# vtable slots (IUnknown 0–2; IMFAttributes 3–32; IMFMediaType / IMFSample from 33)
_RELEASE = 2
_ATTR_GET_UINT32 = 7
_ATTR_GET_GUID = 10
_ATTR_SET_GUID = 24
_READER_SET_STREAM_SELECTION = 4
_READER_GET_NATIVE_MEDIA_TYPE = 5
_READER_GET_CURRENT_MEDIA_TYPE = 6
_READER_SET_CURRENT_MEDIA_TYPE = 7
_READER_READ_SAMPLE = 9
_SAMPLE_CONVERT_TO_CONTIGUOUS_BUFFER = 41
_BUFFER_LOCK = 3
_BUFFER_UNLOCK = 4

# Audio subtypes are {XXXXXXXX-0000-0010-8000-00AA00389B71} with a WAVE_FORMAT tag in Data1.
_AUDIO_SUBTYPE_NAMES = {
    0x0001: "PCM", 0x0003: "FLOAT", 0x0055: "MP3", 0x0050: "MPEG", 0x1610: "AAC", 0x1600: "AAC",
    0x0161: "WMA", 0x0162: "WMA", 0x0163: "WMA", 0xF1AC: "FLAC", 0x6C61: "ALAC", 0x704F: "OPUS",
    0x0092: "AC3",
}


_MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED = 0x20


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_uint32), ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text: str) -> _GUID:
    h = text.replace("-", "")
    g = _GUID(int(h[:8], 16), int(h[8:12], 16), int(h[12:16], 16))
    g.Data4[:] = bytes.fromhex(h[16:])
    return g


def _com_call(obj, index: int, argtypes: list, *args) -> int:
    vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, *argtypes)
    return int(proto(vtbl[index])(obj, *args))


def _check(hr: int, what: str) -> None:
    if hr < 0:
        raise OSError(f"Media Foundation: {what} が失敗しました (HRESULT {hr & 0xFFFFFFFF:#010x})")


def _release(obj) -> None:
    if obj:
        vtbl = ctypes.cast(obj, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtbl[_RELEASE])(obj)


def read_with_media_foundation(path: Path | str) -> tuple[np.ndarray, int, str]:
    """Decode the first audio stream to float32 at its own rate / channels (Windows only)."""
    if sys.platform != "win32":
        raise RuntimeError("Media Foundation は Windows 専用です")
    from ctypes import POINTER, byref, c_uint32, c_ulong, c_void_p, c_wchar_p

    ole32 = ctypes.WinDLL("ole32")
    mfplat = ctypes.WinDLL("mfplat")
    mfreadwrite = ctypes.WinDLL("mfreadwrite")
    for fn in (ole32.CoInitializeEx, mfplat.MFStartup, mfplat.MFShutdown, mfplat.MFCreateMediaType,
               mfreadwrite.MFCreateSourceReaderFromURL):
        fn.restype = ctypes.c_long
    ole32.CoInitializeEx.argtypes = [c_void_p, c_ulong]
    mfplat.MFStartup.argtypes = [c_ulong, c_ulong]
    mfplat.MFCreateMediaType.argtypes = [POINTER(c_void_p)]
    mfreadwrite.MFCreateSourceReaderFromURL.argtypes = [c_wchar_p, c_void_p, POINTER(c_void_p)]

    major_type = _guid("48eba18e-f8c9-4687-bf11-0a74c9f96a8f")   # MF_MT_MAJOR_TYPE
    subtype = _guid("f7e34c9a-42e8-4714-b74b-cb29d72c35e5")      # MF_MT_SUBTYPE
    audio = _guid("73647561-0000-0010-8000-00aa00389b71")        # MFMediaType_Audio
    float_fmt = _guid("00000003-0000-0010-8000-00aa00389b71")    # MFAudioFormat_Float
    n_channels = _guid("37e48bf5-645e-4c5b-89de-ada9e29b696a")   # MF_MT_AUDIO_NUM_CHANNELS
    rate_key = _guid("5faeeae7-0290-4c31-9e8a-c534f68d9dba")     # MF_MT_AUDIO_SAMPLES_PER_SECOND
    guid_p = POINTER(_GUID)

    hr_co = ole32.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    co_owned = hr_co >= 0
    if hr_co < 0 and hr_co != _RPC_E_CHANGED_MODE:
        _check(hr_co, "CoInitializeEx")
    _check(mfplat.MFStartup(_MF_VERSION, 0), "MFStartup（N エディションは Media Feature Pack が必要）")
    reader = c_void_p()
    native = c_void_p()
    wanted = c_void_p()
    chunks: list[np.ndarray] = []
    try:
        _check(mfreadwrite.MFCreateSourceReaderFromURL(str(Path(path).resolve()), None, byref(reader)),
               "ファイルを開く")
        _check(_com_call(reader, _READER_SET_STREAM_SELECTION, [c_ulong, ctypes.c_int],
                         _MF_SOURCE_READER_ALL_STREAMS, 0), "ストリーム選択")
        _check(_com_call(reader, _READER_SET_STREAM_SELECTION, [c_ulong, ctypes.c_int],
                         _MF_SOURCE_READER_FIRST_AUDIO_STREAM, 1), "音声トラックがありません")
        codec = "AUDIO"
        if _com_call(reader, _READER_GET_NATIVE_MEDIA_TYPE, [c_ulong, c_ulong, POINTER(c_void_p)],
                     _MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, byref(native)) >= 0:
            sub = _GUID()
            if _com_call(native, _ATTR_GET_GUID, [guid_p, guid_p], byref(subtype), byref(sub)) >= 0:
                codec = _AUDIO_SUBTYPE_NAMES.get(int(sub.Data1), codec)
        # Ask for 32-bit float at the stream's own rate / channel count (the decoder's output).
        _check(mfplat.MFCreateMediaType(byref(wanted)), "MFCreateMediaType")
        _check(_com_call(wanted, _ATTR_SET_GUID, [guid_p, guid_p], byref(major_type), byref(audio)),
               "SetGUID(major)")
        _check(_com_call(wanted, _ATTR_SET_GUID, [guid_p, guid_p], byref(subtype), byref(float_fmt)),
               "SetGUID(subtype)")
        _check(_com_call(reader, _READER_SET_CURRENT_MEDIA_TYPE, [c_ulong, c_void_p, c_void_p],
                         _MF_SOURCE_READER_FIRST_AUDIO_STREAM, None, wanted), "float 出力の設定")

        def output_format() -> tuple[int, int]:
            mt = c_void_p()
            _check(_com_call(reader, _READER_GET_CURRENT_MEDIA_TYPE, [c_ulong, POINTER(c_void_p)],
                             _MF_SOURCE_READER_FIRST_AUDIO_STREAM, byref(mt)), "出力形式の取得")
            try:
                ch = c_uint32()
                sr = c_uint32()
                _check(_com_call(mt, _ATTR_GET_UINT32, [guid_p, POINTER(c_uint32)],
                                 byref(n_channels), byref(ch)), "チャンネル数の取得")
                _check(_com_call(mt, _ATTR_GET_UINT32, [guid_p, POINTER(c_uint32)],
                                 byref(rate_key), byref(sr)), "サンプリング周波数の取得")
            finally:
                _release(mt)
            return max(1, int(ch.value)), int(sr.value)

        channels, rate = output_format()
        while True:
            stream_index = c_ulong()
            flags = c_ulong()
            timestamp = ctypes.c_longlong()
            sample = c_void_p()
            _check(_com_call(reader, _READER_READ_SAMPLE,
                             [c_ulong, c_ulong, POINTER(c_ulong), POINTER(c_ulong),
                              POINTER(ctypes.c_longlong), POINTER(c_void_p)],
                             _MF_SOURCE_READER_FIRST_AUDIO_STREAM, 0, byref(stream_index), byref(flags),
                             byref(timestamp), byref(sample)), "デコード")
            if flags.value & _MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED:
                # e.g. HE-AAC: the decoder settles on the real rate after the first frame
                new = output_format()
                if new != (channels, rate) and chunks:
                    raise OSError("Media Foundation: デコード途中で音声形式が変わりました")
                channels, rate = new
            if sample:
                buf = c_void_p()
                try:
                    _check(_com_call(sample, _SAMPLE_CONVERT_TO_CONTIGUOUS_BUFFER, [POINTER(c_void_p)],
                                     byref(buf)), "バッファ取得")
                    ptr = c_void_p()
                    max_len = c_ulong()
                    cur_len = c_ulong()
                    _check(_com_call(buf, _BUFFER_LOCK, [POINTER(c_void_p), POINTER(c_ulong), POINTER(c_ulong)],
                                     byref(ptr), byref(max_len), byref(cur_len)), "バッファのロック")
                    try:
                        n = cur_len.value - cur_len.value % 4
                        if ptr.value and n:
                            chunks.append(np.frombuffer(ctypes.string_at(ptr.value, n), "<f4").copy())
                    finally:
                        _com_call(buf, _BUFFER_UNLOCK, [])
                finally:
                    _release(buf)
                    _release(sample)
            if flags.value & _MF_SOURCE_READERF_ENDOFSTREAM:
                break
    finally:
        for obj in (wanted, native, reader):
            _release(obj)
        mfplat.MFShutdown()
        if co_owned:
            ole32.CoUninitialize()
    pcm = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    pcm = pcm[: pcm.size - pcm.size % channels]
    return pcm.reshape(-1, channels), rate, codec


# --- macOS: afconvert ---------------------------------------------------------------------


def read_with_afconvert(path: Path | str) -> tuple[np.ndarray, int, str]:
    """Core Audio's ``afconvert`` → float32 WAV at the source rate / channels (macOS only)."""
    if sys.platform != "darwin":
        raise RuntimeError("afconvert は macOS 専用です")
    exe = shutil.which("afconvert") or "/usr/bin/afconvert"
    if not os.path.exists(exe):
        raise RuntimeError("afconvert が見つかりません")
    with tempfile.TemporaryDirectory(prefix="asr-afconvert-") as tmp:
        out = Path(tmp) / "decoded.wav"
        proc = subprocess.run([exe, "-f", "WAVE", "-d", "LEF32", str(path), str(out)],
                              capture_output=True, check=False, timeout=600)
        if proc.returncode != 0 or not out.is_file():
            raise RuntimeError(proc.stderr.decode("utf-8", "replace").strip()[-300:] or "afconvert failed")
        frames, rate, _ = read_wav(out)
    return frames, rate, Path(path).suffix.lstrip(".").upper() or "AUDIO"


def read_with_os_decoder(path: Path | str) -> tuple[np.ndarray, int, str]:
    """The platform's own decoder: Media Foundation (Windows) or afconvert (macOS)."""
    if sys.platform == "win32":
        return read_with_media_foundation(path)
    if sys.platform == "darwin":
        return read_with_afconvert(path)
    raise RuntimeError("この OS には標準のデコーダがありません（ffmpeg を PATH に置いてください）")
