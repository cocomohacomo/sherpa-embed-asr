namespace SherpaEmbedAsr;

/// <summary>An audio file decoded by the native library (asr_audio_decode_file): interleaved
/// float frames at the file's own rate and channel count.</summary>
public sealed class AudioFile
{
    private AudioFile(float[] samples, int channels, int sampleRate, string format)
    {
        Samples = samples;
        Channels = channels;
        SampleRate = sampleRate;
        Format = format;
    }

    /// <summary>Interleaved frames in [-1, 1].</summary>
    public float[] Samples { get; }
    public int Channels { get; }
    public int SampleRate { get; }
    /// <summary>"WAV", "FLAC", "MP3", "OGG", "AIFF", "CAF", "AAC", "WMA" ...</summary>
    public string Format { get; }
    public long Frames => Channels > 0 ? Samples.LongLength / Channels : 0;

    /// <summary>The channels' mean (for <see cref="AsrEngine.PushPcm"/>, at <see cref="SampleRate"/>).</summary>
    public float[] Mono()
    {
        if (Channels <= 1) return Samples;
        var mono = new float[Frames];
        for (long i = 0; i < mono.LongLength; i++)
        {
            float sum = 0;
            for (int c = 0; c < Channels; c++) sum += Samples[i * Channels + c];
            mono[i] = sum / Channels;
        }
        return mono;
    }

    /// <summary>Decode a file. Throws <see cref="AsrException"/> (Code: NotFound, Io, Format, Unsupported ...).</summary>
    public static AudioFile Decode(string path)
    {
        var fmt = new byte[32];
        var err = new byte[512];
        int rc = NativeMethods.asr_audio_decode_file(path, out IntPtr buf, out long frames, out int channels,
                                                     out int rate, fmt, fmt.Length, err, err.Length);
        if (rc != 0)
        {
            throw new AsrException($"asr_audio_decode_file failed: {Utf8(err)}", (AsrErrorCode)rc);
        }
        try
        {
            var samples = new float[checked(frames * channels)];
            System.Runtime.InteropServices.Marshal.Copy(buf, samples, 0, samples.Length);
            return new AudioFile(samples, channels, rate, Utf8(fmt));
        }
        finally
        {
            NativeMethods.asr_buffer_free(buf);
        }
    }

    private static string Utf8(byte[] b)
    {
        int n = Array.IndexOf(b, (byte)0);
        return System.Text.Encoding.UTF8.GetString(b, 0, n < 0 ? b.Length : n);
    }
}
