namespace SherpaEmbedAsr;

/// <summary>An audio file block by block (asr_audio_reader_*): WAV / FLAC / MP3 / CAF are read
/// from the file in place, Ogg Vorbis from its compressed bytes, M4A / AAC / WMA through the OS
/// decoder, so a long recording is never held whole. Same kinds, samples and errors as
/// <see cref="AudioFile.Decode"/>; a cut-off or damaged file throws at its end, after the frames
/// that were there, and every later read throws the same. One reader, one thread; an M4A / AAC /
/// WMA reader is opened, read and disposed on the same thread (a read from another throws; one left
/// to the finalizer is still released, but the opening thread's COM set-up stays). Ogg
/// files up to 512 MB.</summary>
public sealed class AudioFileReader : IDisposable
{
    private readonly AsrAudioReaderHandle _handle;
    private readonly byte[] _err = new byte[512];

    public AudioFileReader(string path)
    {
        var fmt = new byte[32];
        int rc = NativeMethods.asr_audio_reader_open(path, out _handle, out int channels, out int rate,
                                                     out long frames, fmt, fmt.Length, _err, _err.Length);
        if (rc != 0)
        {
            _handle.Dispose();
            throw new AsrException($"asr_audio_reader_open failed: {Utf8(_err)}", (AsrErrorCode)rc);
        }
        Channels = channels;
        SampleRate = rate;
        Frames = frames;
        Format = Utf8(fmt);
    }

    public int Channels { get; }
    public int SampleRate { get; }
    /// <summary>The length the file states; -1 when it does not (MP3, Ogg).</summary>
    public long Frames { get; }
    public string Format { get; }

    /// <summary>Up to buffer.Length / Channels interleaved frames into buffer; the frames
    /// read, 0 at the end.</summary>
    public int Read(float[] buffer)
    {
        ObjectDisposedException.ThrowIf(_handle.IsClosed, this);
        long max = buffer.Length / Math.Max(1, Channels);
        if (max <= 0) throw new ArgumentException("buffer holds no whole frame", nameof(buffer));
        int rc = NativeMethods.asr_audio_reader_read(_handle, buffer, max, out long got, _err, _err.Length);
        if (rc != 0)
        {
            throw new AsrException($"asr_audio_reader_read failed: {Utf8(_err)}", (AsrErrorCode)rc);
        }
        return (int)got;
    }

    /// <summary>Reading / Ended (the whole file, its end checks passed) / Failed; frames read;
    /// frames of silence put in for gaps the OS decoder reported (the time axis kept).</summary>
    public (AudioReaderState State, long FramesRead, long SilenceFrames) Status()
    {
        ObjectDisposedException.ThrowIf(_handle.IsClosed, this);
        NativeMethods.asr_audio_reader_status(_handle, out int st, out long n, out long silence);
        return ((AudioReaderState)st, n, silence);
    }

    public void Dispose() => _handle.Dispose();

    private static string Utf8(byte[] b)
    {
        int n = Array.IndexOf(b, (byte)0);
        return System.Text.Encoding.UTF8.GetString(b, 0, n < 0 ? b.Length : n);
    }
}

/// <summary>asr_audio_reader_status states (ASR_AUDIO_*).</summary>
public enum AudioReaderState
{
    Reading = 0,
    Ended = 1,
    Failed = 2,
}
