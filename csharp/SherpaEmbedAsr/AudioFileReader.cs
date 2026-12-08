namespace SherpaEmbedAsr;

/// <summary>An audio file block by block (asr_audio_reader_*): WAV / FLAC / MP3 / CAF are read
/// from the file in place, so a long recording is never held whole. Same kinds, samples and
/// errors as <see cref="AudioFile.Decode"/>; a cut-off file throws at its end, after the frames
/// that were there. One reader, one thread.</summary>
public sealed class AudioFileReader : IDisposable
{
    private IntPtr _handle;

    public AudioFileReader(string path)
    {
        var fmt = new byte[32];
        var err = new byte[512];
        int rc = NativeMethods.asr_audio_reader_open(path, out _handle, out int channels, out int rate,
                                                     out long frames, fmt, fmt.Length, err, err.Length);
        if (rc != 0)
        {
            throw new AsrException($"asr_audio_reader_open failed: {Utf8(err)}", (AsrErrorCode)rc);
        }
        Channels = channels;
        SampleRate = rate;
        Frames = frames;
        Format = Utf8(fmt);
    }

    public int Channels { get; }
    public int SampleRate { get; }
    /// <summary>The length the file states; -1 when it does not (MP3).</summary>
    public long Frames { get; }
    public string Format { get; }

    /// <summary>Up to buffer.Length / Channels interleaved frames into buffer; the frames
    /// read, 0 at the end.</summary>
    public int Read(float[] buffer)
    {
        if (_handle == IntPtr.Zero) throw new ObjectDisposedException(nameof(AudioFileReader));
        long max = buffer.Length / Math.Max(1, Channels);
        if (max <= 0) throw new ArgumentException("buffer holds no whole frame", nameof(buffer));
        var err = new byte[512];
        int rc = NativeMethods.asr_audio_reader_read(_handle, buffer, max, out long got, err, err.Length);
        if (rc != 0)
        {
            throw new AsrException($"asr_audio_reader_read failed: {Utf8(err)}", (AsrErrorCode)rc);
        }
        return (int)got;
    }

    public void Dispose()
    {
        if (_handle != IntPtr.Zero)
        {
            NativeMethods.asr_audio_reader_close(_handle);
            _handle = IntPtr.Zero;
        }
        GC.SuppressFinalize(this);
    }

    ~AudioFileReader()
    {
        if (_handle != IntPtr.Zero) NativeMethods.asr_audio_reader_close(_handle);
    }

    private static string Utf8(byte[] b)
    {
        int n = Array.IndexOf(b, (byte)0);
        return System.Text.Encoding.UTF8.GetString(b, 0, n < 0 ? b.Length : n);
    }
}
