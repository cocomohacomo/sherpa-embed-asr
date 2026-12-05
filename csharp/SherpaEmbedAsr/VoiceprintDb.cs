using System.Text;

namespace SherpaEmbedAsr;

/// <summary>
/// The voiceprint store alone, without an engine (docs/VOICEPRINT_DB.md). The library keeps the
/// voiceprints (encrypted, in the user folder by default); the app only says who to enroll, rename,
/// switch off or delete — one person at a time, each change written at once. An engine with the
/// same voiceprint_store sees the change on its next Reset / ResetDiarization or
/// <see cref="AsrEngine.ReloadVoiceprints"/>.
/// </summary>
/// <example>
/// using var db = new VoiceprintDb();                 // &lt;user folder&gt;/voiceprints.oed
/// db.EnrollFile("yamada", "yamada.wav", "山田");
/// Console.WriteLine(db.List());                      // [{"id","name","samples","seconds","status"}]
/// db.Delete("yamada");
/// </example>
public sealed class VoiceprintDb : IDisposable
{
    private IntPtr _handle;
    private readonly object _gate = new();

    /// <param name="options">"k=v;k=v" with the engine's names: voiceprint_store (relative = under the
    /// user folder; default voiceprints.oed), user_dir, voiceprint_encrypt, voiceprint_key_file, root,
    /// embedding_model (the engine's speaker model, for enroll).</param>
    public VoiceprintDb(string? options = null)
    {
        _handle = NativeMethods.asr_voiceprint_db_open(options);
        if (_handle == IntPtr.Zero)
        {
            throw new OutOfMemoryException("asr_voiceprint_db_open failed");
        }
    }

    public string LastError =>
        _handle == IntPtr.Zero ? "" : NativeMethods.PtrToUtf8(NativeMethods.asr_voiceprint_db_last_error(_handle));

    /// <summary>The store file (absolute).</summary>
    public string Path => Read((b, n) => NativeMethods.asr_voiceprint_db_path(_handle, b, n), "asr_voiceprint_db_path");

    /// <summary>False when the file exists but cannot be opened (another user / PC, a missing key,
    /// altered): it is shown empty and never overwritten.</summary>
    public bool Writable
    {
        get
        {
            lock (_gate)
            {
                ThrowIfDisposed();
                return NativeMethods.asr_voiceprint_db_status(_handle) == 0;
            }
        }
    }

    /// <summary>Every person: JSON [{"id","name","samples","seconds","status"}].</summary>
    public string List() => Read((b, n) => NativeMethods.asr_voiceprint_db_list(_handle, b, n), "asr_voiceprint_db_list");

    /// <summary>One person with every sample (JSON with "sample_list"), or null when there is none.</summary>
    public string? Get(string speakerId)
    {
        try
        {
            return Read((b, n) => NativeMethods.asr_voiceprint_db_get(_handle, speakerId, b, n), "asr_voiceprint_db_get");
        }
        catch (AsrException e) when (e.Code == AsrErrorCode.NotFound)
        {
            return null;
        }
    }

    /// <summary>Add mono PCM in [-1, 1] at sampleRate for the person; returns the samples added.</summary>
    public int Enroll(string speakerId, float[] samples, int sampleRate = 16000, string? displayName = null) =>
        Check(() => NativeMethods.asr_voiceprint_db_enroll(_handle, samples, samples.Length, sampleRate, speakerId,
            displayName), "asr_voiceprint_db_enroll");

    /// <summary>Add an audio file (WAV / FLAC / MP3 / Ogg ...) for the person; returns the samples added.</summary>
    public int EnrollFile(string speakerId, string path, string? displayName = null) =>
        Check(() => NativeMethods.asr_voiceprint_db_enroll_file(_handle, path, speakerId, displayName),
            "asr_voiceprint_db_enroll_file");

    public void Delete(string speakerId) =>
        Check(() => NativeMethods.asr_voiceprint_db_delete(_handle, speakerId), "asr_voiceprint_db_delete");

    public void RemoveSample(string speakerId, string sampleId) =>
        Check(() => NativeMethods.asr_voiceprint_db_remove_sample(_handle, speakerId, sampleId),
            "asr_voiceprint_db_remove_sample");

    public void Rename(string speakerId, string displayName) =>
        Check(() => NativeMethods.asr_voiceprint_db_rename(_handle, speakerId, displayName), "asr_voiceprint_db_rename");

    public void SetActive(string speakerId, bool active) =>
        Check(() => NativeMethods.asr_voiceprint_db_set_active(_handle, speakerId, active ? 1 : 0),
            "asr_voiceprint_db_set_active");

    public void Reload() => Check(() => NativeMethods.asr_voiceprint_db_reload(_handle), "asr_voiceprint_db_reload");

    private int Check(Func<int> call, string name)
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            var rc = call();
            if (rc < 0)
            {
                throw new AsrException($"{name} failed: {LastError}", (AsrErrorCode)rc);
            }
            return rc;
        }
    }

    private string Read(Func<byte[]?, int, int> call, string name)
    {
        lock (_gate)
        {
            ThrowIfDisposed();
            var buf = new byte[1 << 16];
            var n = call(buf, buf.Length);
            if (n >= buf.Length)
            {
                buf = new byte[n + 1];
                n = call(buf, buf.Length);
            }
            if (n < 0)
            {
                throw new AsrException($"{name} failed: {LastError}", (AsrErrorCode)n);
            }
            return Encoding.UTF8.GetString(buf, 0, Math.Min(n, buf.Length - 1));
        }
    }

    private void ThrowIfDisposed()
    {
        if (_handle == IntPtr.Zero)
        {
            throw new ObjectDisposedException(nameof(VoiceprintDb));
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_handle != IntPtr.Zero)
            {
                NativeMethods.asr_voiceprint_db_close(_handle);
                _handle = IntPtr.Zero;
            }
        }
    }
}
