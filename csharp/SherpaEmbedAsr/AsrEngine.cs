using System.Text;
using System.Runtime.InteropServices;

namespace SherpaEmbedAsr;

/// <summary>
/// Managed wrapper around <c>sherpa_embed_asr</c> C ABI for Windows DX.
/// </summary>
public sealed class AsrEngine : IDisposable
{
    private AsrEngineHandle _handle;
    private NativeMethods.AsrEventCallback? _nativeCallback;
    private readonly List<GCHandle> _pinned = new();
    private bool _disposed;

    public event EventHandler<AsrEventArgs>? EventReceived;
    public event EventHandler<AsrEventArgs>? Partial;
    public event EventHandler<AsrEventArgs>? Final;
    [Obsolete("In-process polish is retired; never raised. Use llm_context (docs/LLM_INTERFACE.md).")]
    public event EventHandler<AsrEventArgs>? Polished { add { } remove { } }
    public event EventHandler<AsrEventArgs>? Metrics;
    public event EventHandler<AsrEventArgs>? Error;
    public event EventHandler<AsrEventArgs>? Speaker;
    public event EventHandler<AsrEventArgs>? Turn;

    public AsrEngine(AsrEngineOptions? options = null)
    {
        options ??= AsrEngineOptions.CreateDefaults();
        var native = BuildNativeConfig(options);
        _handle = NativeMethods.asr_engine_create_ex(ref native, options.NativeOptions);
        if (_handle.IsInvalid)
        {
            throw new InvalidOperationException("asr_engine_create_ex returned null");
        }
        var nativeSize = NativeMethods.asr_event_struct_size();
        var configSize = NativeMethods.asr_config_struct_size();
        if (configSize != Marshal.SizeOf<AsrConfigNative>())
        {
            _handle.Dispose();
            throw new InvalidOperationException(
                $"AsrConfig layout mismatch: native {configSize} bytes, managed {Marshal.SizeOf<AsrConfigNative>()}");
        }
        if (nativeSize != Marshal.SizeOf<AsrEventNative>())
        {
            _handle.Dispose();
            throw new InvalidOperationException(
                $"AsrEvent layout mismatch: native {nativeSize} bytes, managed {Marshal.SizeOf<AsrEventNative>()}");
        }
        if (NativeMethods.asr_engine_is_ready(_handle) == 0)
        {
            var error = LastError;
            _handle.Dispose();
            throw new InvalidOperationException($"engine init failed: {error}");
        }
        InitWarnings = ReadInitWarnings();
        _nativeCallback = OnNativeEvent;
        NativeMethods.asr_engine_set_callback(_handle, _nativeCallback, IntPtr.Zero);
    }

    public static string Version => NativeMethods.LibraryVersion();

    /// <summary>Non-fatal init warnings (missing optional models, ...).</summary>
    public string InitWarnings { get; private set; } = "";

    private string ReadInitWarnings()
    {
        var n = NativeMethods.asr_engine_init_warnings(_handle, null, 0);
        if (n <= 0)
        {
            return "";
        }
        var buf = new byte[n + 1];
        NativeMethods.asr_engine_init_warnings(_handle, buf, buf.Length);
        return NativeMethods.Utf8ZToString(buf);
    }

    /// <summary>Files missing from the install bundle (empty = complete).</summary>
    public static string[] BundleCheck(string? root = null)
    {
        var buf = new byte[8192];
        var n = NativeMethods.asr_bundle_check(root, buf, buf.Length);
        return n == 0
            ? Array.Empty<string>()
            : NativeMethods.Utf8ZToString(buf).Split('\n', StringSplitOptions.RemoveEmptyEntries);
    }

    /// <summary>Apply a suite-format term dictionary (aliases + katakana fuzzy).</summary>
    public static string ApplyDictionary(string dictionaryPath, string text)
    {
        var size = Math.Max(256, Encoding.UTF8.GetByteCount(text) * 4 + 64);
        while (true)
        {
            var buf = new byte[size];
            var n = NativeMethods.asr_dictionary_apply(dictionaryPath, text, buf, buf.Length);
            if (n < 0)
            {
                throw new InvalidOperationException(NativeMethods.Utf8ZToString(buf));
            }
            if (n < buf.Length)
            {
                return Encoding.UTF8.GetString(buf, 0, n);
            }
            size = n + 1; // result longer than the guess (long terms): retry
        }
    }

    [Obsolete("In-process polish is retired; always false. Use llm_context.")]
    public static bool PolishAvailable => false;

    public static bool DiarizationAvailable =>
        NativeMethods.asr_diarization_available() != 0;

    public string LastError =>
        NativeMethods.PtrToUtf8(NativeMethods.asr_engine_last_error(_handle));

    public string ProviderUsed =>
        NativeMethods.PtrToUtf8(NativeMethods.asr_engine_provider_used(_handle));

    public bool FellBackToCpu =>
        NativeMethods.asr_engine_fell_back_to_cpu(_handle) != 0;

    public double Rtf => NativeMethods.asr_engine_rtf(_handle);

    public long SegmentCount => NativeMethods.asr_engine_segment_count(_handle);

    public int SpeakerCount =>
        NativeMethods.asr_diarization_speaker_count(_handle);

    public bool VoiceprintAvailable =>
        NativeMethods.asr_engine_voiceprint_available(_handle) != 0;

    public void SetDiarizationSoftCap(int maxPrototypes)
    {
        ThrowIfDisposed();
        NativeMethods.asr_diarization_set_soft_cap(_handle, maxPrototypes);
    }

    /// <summary>
    /// Push several time-aligned channels, interleaved (frame 0 of every channel, then frame 1, ...).
    /// Option input_mode=mix (default) pushes their mean; input_mode=separate (one microphone per
    /// speaker) transcribes each channel on its own with speaker id = the channel
    /// (docs/MULTICHANNEL_PLAN.md).
    /// </summary>
    public void PushPcmInterleaved(ReadOnlySpan<float> frames, int channels)
    {
        ThrowIfDisposed();
        if (channels <= 0 || frames.Length % channels != 0)
        {
            throw new ArgumentException("frames.Length must be a multiple of channels", nameof(frames));
        }
        if (frames.IsEmpty)
        {
            return;
        }
        var buf = frames.ToArray();
        var rc = NativeMethods.asr_engine_push_pcm_interleaved(_handle, buf, buf.Length / channels, channels);
        if (rc != 0)
        {
            throw new InvalidOperationException(
                $"asr_engine_push_pcm_interleaved failed: {LastError}");
        }
    }

    /// <summary>Push mono PCM float samples in [-1, 1] at config sample rate.</summary>
    public void PushPcm(ReadOnlySpan<float> samples)
    {
        ThrowIfDisposed();
        if (samples.IsEmpty)
        {
            return;
        }
        var buf = samples.ToArray();
        var rc = NativeMethods.asr_engine_push_pcm(_handle, buf, buf.Length);
        if (rc != 0)
        {
            throw new InvalidOperationException(
                $"asr_engine_push_pcm failed: {LastError}");
        }
    }

    /// <summary>Emit Relabel events (offline re-clustering of the session).</summary>
    public int Relabel()
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_relabel(_handle);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_relabel failed: {LastError}");
        }
        return n;
    }

    /// <summary>Re-cluster the session by voice features to exactly
    /// <paramref name="numSpeakers"/> speakers (0 = automatic); emits Relabel events.</summary>
    public int RelabelSpeakers(int numSpeakers)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_relabel_speakers(_handle, numSpeakers);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_relabel_speakers failed: {LastError}");
        }
        return n;
    }

    /// <summary>Name the piece overlapping [t0, t1] (not PCM split). Emits Relabel events.</summary>
    public int LabelSpeaker(double t0, double t1, string speakerId, string? displayName = null)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_label_speaker(_handle, t0, t1, speakerId, displayName);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_label_speaker failed: {LastError}");
        }
        return n;
    }

    /// <summary>This piece is not <paramref name="speakerId"/>.</summary>
    public int RejectSpeaker(double t0, double t1, string speakerId)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_reject_speaker(_handle, t0, t1, speakerId);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_reject_speaker failed: {LastError}");
        }
        return n;
    }

    /// <summary>Drop the user name on the piece overlapping [t0, t1].</summary>
    public int UnlabelSpeaker(double t0, double t1)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_unlabel_speaker(_handle, t0, t1);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_unlabel_speaker failed: {LastError}");
        }
        return n;
    }

    /// <summary>One person was split in two: every piece of <paramref name="fromId"/> becomes
    /// <paramref name="intoId"/> (with or without voiceprint). Emits a "user" relabel batch.</summary>
    public int MergeSpeakers(string fromId, string intoId)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_merge_speakers(_handle, fromId, intoId);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_merge_speakers failed: {LastError}");
        }
        return n;
    }

    /// <summary>The piece overlapping [t0, t1] is <paramref name="speakerId"/>'s (null = a new
    /// speaker). Returns the speaker id it now has.</summary>
    public string MoveSegment(double t0, double t1, string? speakerId)
    {
        ThrowIfDisposed();
        var buf = new byte[256];
        var n = NativeMethods.asr_engine_move_segment(_handle, t0, t1, speakerId, buf, buf.Length);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_move_segment failed: {LastError}");
        }
        var len = Array.IndexOf(buf, (byte)0);
        return Encoding.UTF8.GetString(buf, 0, len < 0 ? buf.Length : len);
    }

    /// <summary>Display name of a speaker ("" clears); events carry it in SpeakerName.</summary>
    public int RenameSpeaker(string speakerId, string? displayName)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_rename_speaker(_handle, speakerId, displayName ?? "");
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_rename_speaker failed: {LastError}");
        }
        return n;
    }

    /// <summary>JSON [{id,name,seconds,pieces,first,last}] by speaking time.</summary>
    public string SpeakersJson() => ReadJson(NativeMethods.asr_engine_speakers_json, "asr_engine_speakers_json");

    /// <summary>Hotwords for the rest of the session (one term per line, optional ":score");
    /// replaces the previous list. Returns how many terms the model can spell.</summary>
    public int SetHotwords(string terms)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_set_hotwords(_handle, terms);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_set_hotwords failed: {LastError}");
        }
        return n;
    }

    /// <summary>The user corrected the final overlapping [t0, t1]: the transcript takes
    /// <paramref name="text"/>; with <paramref name="learnHotwords"/> the words the edit introduced
    /// become live hotwords. Returns the JSON array of the terms added.</summary>
    public string EditFinal(double t0, double t1, string text, bool learnHotwords = true)
    {
        ThrowIfDisposed();
        var buf = new byte[4096];
        var n = NativeMethods.asr_engine_edit_final(_handle, t0, t1, text, learnHotwords ? 1 : 0, buf, buf.Length);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_edit_final failed: {LastError}");
        }
        var len = Array.IndexOf(buf, (byte)0);
        return Encoding.UTF8.GetString(buf, 0, len < 0 ? buf.Length : len);
    }

    /// <summary>JSON {terms, rejected, active, pending, dictionary}.</summary>
    public string HotwordsJson() => ReadJson(NativeMethods.asr_engine_hotwords_json, "asr_engine_hotwords_json");

    /// <summary>Pending same-reading choices, JSON [{id, final, at, len, reading, current, options:[{text,p}]}]
    /// (docs/HOMOPHONE.md): show them as [原価/喧嘩/other].</summary>
    public string HomophonesJson() => ReadJson(NativeMethods.asr_engine_homophones_json, "asr_engine_homophones_json");

    /// <summary>The user's pick for a pending choice (an option's text or any other text). The finals that
    /// change arrive as Normalized events. Returns their number.</summary>
    public int ChooseHomophone(long choiceId, string text)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_choose_homophone(_handle, choiceId, text);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_choose_homophone failed: {LastError}");
        }
        return n;
    }

    /// <summary>The user's homophone picks ("reading\tspelling\tnats" lines) to save for a later session.</summary>
    public string HomophoneEvidence() => ReadJson(NativeMethods.asr_engine_homophone_evidence, "asr_engine_homophone_evidence");

    /// <summary>Give back picks saved from an earlier session. Returns the lines taken.</summary>
    public int AddHomophoneEvidence(string lines)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_add_homophone_evidence(_handle, lines);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_add_homophone_evidence failed: {LastError}");
        }
        return n;
    }

    private string ReadJson(Func<AsrEngineHandle, byte[]?, int, int> read, string name)
    {
        ThrowIfDisposed();
        var n = read(_handle, null, 0);
        if (n < 0)
        {
            throw new InvalidOperationException($"{name} failed: {LastError}");
        }
        var buf = new byte[n + 1];
        read(_handle, buf, buf.Length);
        return Encoding.UTF8.GetString(buf, 0, n);
    }

    /// <summary>Pre-enroll from mono PCM (engine sample rate). Returns samples added.</summary>
    public int EnrollSpeaker(float[] samples, string speakerId, string? displayName = null)
    {
        ThrowIfDisposed();
        if (samples is null || samples.Length == 0)
        {
            throw new ArgumentException("enroll requires pcm", nameof(samples));
        }
        var n = NativeMethods.asr_engine_enroll_speaker(
            _handle, samples, samples.Length, speakerId, displayName);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_enroll_speaker failed: {LastError}");
        }
        return n;
    }

    /// <summary>JSON suggestions for pieces whose label would help most.</summary>
    public string VoiceprintSuggest(int k = 3)
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_voiceprint_suggest(_handle, k, null, 0);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_voiceprint_suggest failed: {LastError}");
        }
        var buf = new byte[n + 1];
        NativeMethods.asr_engine_voiceprint_suggest(_handle, k, buf, buf.Length);
        return Encoding.UTF8.GetString(buf, 0, n);
    }

    /// <summary>Persist the OEDSTOR2 store (empty path uses the configured store).</summary>
    public void SaveVoiceprint(string? path = null)
    {
        ThrowIfDisposed();
        if (NativeMethods.asr_engine_voiceprint_save(_handle, path) != 0)
        {
            throw new InvalidOperationException($"asr_engine_voiceprint_save failed: {LastError}");
        }
    }

    /// <summary>Erase one enrolled speaker from the (encrypted) voiceprint store at once.</summary>
    public void DeleteVoiceprint(string speakerId)
    {
        ThrowIfDisposed();
        if (NativeMethods.asr_engine_voiceprint_delete(_handle, speakerId) != 0)
        {
            throw new InvalidOperationException($"asr_engine_voiceprint_delete failed: {LastError}");
        }
    }

    /// <summary>Write the SEASET01 settings pack (dictionary, live terms, homophone picks,
    /// speaker names, voiceprints, options). flags: ASR_SETTINGS_* bitmask (0 = all) | ASR_STORE_*.
    /// A relative path is under the user data folder; a passphrase seals the pack so that it
    /// opens anywhere with it (docs/STORAGE.md).</summary>
    public void ExportSettings(string path, int flags = 0, string? passphrase = null) =>
        Storage(() => NativeMethods.asr_engine_export_settings_ex(_handle, path, flags, passphrase), "export_settings");

    /// <summary>Apply a SEASET01 settings pack (validated before anything changes).</summary>
    public void ImportSettings(string path, int flags = 0, string? passphrase = null) =>
        Storage(() => NativeMethods.asr_engine_import_settings_ex(_handle, path, flags, passphrase), "import_settings");

    /// <summary>Save the transcription so far (SEASES01: transcript, speakers with their voice
    /// features, recorded audio with session_audio=1, text settings); always sealed.
    /// flags: ASR_SESSION_* (0 = all).</summary>
    public void ExportSession(string path, int flags = 0, string? passphrase = null) =>
        Storage(() => NativeMethods.asr_engine_export_session(_handle, path, flags, passphrase), "export_session");

    /// <summary>Replace this engine's session with a saved one (no stream open);
    /// the next audio continues it.</summary>
    public void ImportSession(string path, int flags = 0, string? passphrase = null) =>
        Storage(() => NativeMethods.asr_engine_import_session(_handle, path, flags, passphrase), "import_session");

    /// <summary>The recorded session audio (session_audio=1) as one 16 kHz mono WAV.</summary>
    public void SaveSessionAudio(string path) =>
        Storage(() => NativeMethods.asr_engine_save_session_audio(_handle, path), "save_session_audio");

    /// <summary>The user data folder for <paramref name="userDir"/> (null = env / platform default).</summary>
    public static string UserDir(string? userDir = null)
    {
        int n = NativeMethods.asr_user_dir(userDir, null, 0);
        if (n < 0) throw new InvalidOperationException("asr_user_dir failed");
        var buf = new byte[n + 1];
        NativeMethods.asr_user_dir(userDir, buf, buf.Length);
        return System.Text.Encoding.UTF8.GetString(buf, 0, n);
    }

    /// <summary>Write <paramref name="data"/> sealed (the device key of the user folder, or the
    /// passphrase): a host's own file kept the library's way (docs/STORAGE.md).</summary>
    public static void SealFile(string path, byte[] data, string? userDir = null, string? passphrase = null)
    {
        var err = new byte[512];
        if (NativeMethods.asr_file_seal(userDir, path, data, data.LongLength, passphrase, err, err.Length) != 0)
        {
            throw new InvalidOperationException($"asr_file_seal failed: {Utf8(err)}");
        }
    }

    /// <summary>The bytes of a file written by <see cref="SealFile"/>.</summary>
    public static byte[] UnsealFile(string path, string? userDir = null, string? passphrase = null)
    {
        var err = new byte[512];
        if (NativeMethods.asr_file_unseal(userDir, path, passphrase, out IntPtr buf, out long n, err, err.Length) != 0)
        {
            throw new InvalidOperationException($"asr_file_unseal failed: {Utf8(err)}");
        }
        try
        {
            var data = new byte[n];
            System.Runtime.InteropServices.Marshal.Copy(buf, data, 0, checked((int)n));
            return data;
        }
        finally
        {
            NativeMethods.asr_buffer_free(buf);
        }
    }

    private static string Utf8(byte[] buf)
    {
        int n = Array.IndexOf(buf, (byte)0);
        return System.Text.Encoding.UTF8.GetString(buf, 0, n < 0 ? buf.Length : n);
    }

    private void Storage(Func<int> call, string what)
    {
        ThrowIfDisposed();
        if (call() != 0)
        {
            throw new InvalidOperationException($"asr_engine_{what} failed: {LastError}");
        }
    }

    /// <summary>JSON array of enrolled profiles.</summary>
    public string VoiceprintProfiles()
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_voiceprint_profiles(_handle, null, 0);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_voiceprint_profiles failed: {LastError}");
        }
        var buf = new byte[n + 1];
        NativeMethods.asr_engine_voiceprint_profiles(_handle, buf, buf.Length);
        return Encoding.UTF8.GetString(buf, 0, n);
    }

    /// <summary>Session transcript: "json" (with char times), "srt", "vtt" or "txt".</summary>
    public string Export(string format = "json")
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_export(_handle, format, null, 0);
        if (n < 0)
        {
            throw new ArgumentException($"unknown transcript format: {format}", nameof(format));
        }
        // A final can arrive between the size query and the copy: retry
        // until the whole transcript fitted (never return a cut-off one).
        while (true)
        {
            var buf = new byte[n + 1];
            var m = NativeMethods.asr_engine_export(_handle, format, buf, buf.Length);
            if (m < 0)
            {
                throw new ArgumentException($"unknown transcript format: {format}", nameof(format));
            }
            if (m < buf.Length)
            {
                return Encoding.UTF8.GetString(buf, 0, m);
            }
            n = m;
        }
    }

    /// <summary>New meeting: speakers restart at spk_0; the session transcript and open
    /// turns are cleared (Reset alone keeps the speakers so a live session can go on).</summary>
    public void ResetDiarization()
    {
        ThrowIfDisposed();
        if (NativeMethods.asr_engine_reset_diarization(_handle) != 0)
        {
            throw new InvalidOperationException($"asr_engine_reset_diarization failed: {LastError}");
        }
    }

    /// <summary>Option parallel_workers != 1: wait until every queued final has been
    /// emitted (events of finals then come from the engine's worker thread).</summary>
    public void Drain()
    {
        ThrowIfDisposed();
        if (NativeMethods.asr_engine_drain(_handle) != 0)
        {
            throw new InvalidOperationException($"asr_engine_drain failed: {LastError}");
        }
    }

    /// <summary>Audio (s) queued for the finalization worker, not yet emitted.</summary>
    public double PendingSeconds => NativeMethods.asr_engine_pending_sec(_handle);

    /// <summary>llm_session record (JSON: schema, language, ASR model, term
    /// dictionary); send it once before the LlmContext events.</summary>
    /// <summary>Change the partial cadence at run time ("emit_partials=0;partial_interval_sec=0.3").
    /// Only emit_partials / partial_interval_sec / partial_clock / partial_max_duty /
    /// partial_growth may change; any other key throws and nothing changes.</summary>
    public void SetOptions(string options)
    {
        ThrowIfDisposed();
        if (NativeMethods.asr_engine_set_options(_handle, options) != 0)
        {
            throw new ArgumentException($"asr_engine_set_options failed: {LastError}", nameof(options));
        }
    }

    /// <summary>Cumulative counters as JSON: audio_sec, asr_wall_sec, diarization_wall_sec,
    /// punctuation_wall_sec, segments, embed_calls, embed_cache_hits, seg_calls, seg_skips.</summary>
    public string StatsJson()
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_stats_json(_handle, null, 0);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_stats_json failed: {LastError}");
        }
        var buf = new byte[n + 64]; // counters may grow between the two calls
        var m = NativeMethods.asr_engine_stats_json(_handle, buf, buf.Length);
        return Encoding.UTF8.GetString(buf, 0, Math.Min(m, buf.Length - 1));
    }

    public string LlmSessionJson()
    {
        ThrowIfDisposed();
        var n = NativeMethods.asr_engine_llm_session_json(_handle, null, 0);
        if (n < 0)
        {
            throw new InvalidOperationException($"asr_engine_llm_session_json failed: {LastError}");
        }
        var buf = new byte[n + 1];
        NativeMethods.asr_engine_llm_session_json(_handle, buf, buf.Length);
        return Encoding.UTF8.GetString(buf, 0, n);
    }

    /// <summary>Forget the collected transcript (new meeting).</summary>
    public void ClearTranscript()
    {
        ThrowIfDisposed();
        NativeMethods.asr_engine_transcript_clear(_handle);
    }

    public void Flush()
    {
        ThrowIfDisposed();
        var rc = NativeMethods.asr_engine_flush(_handle);
        if (rc != 0)
        {
            throw new InvalidOperationException(
                $"asr_engine_flush failed: {LastError}");
        }
    }

    public void Reset()
    {
        ThrowIfDisposed();
        var rc = NativeMethods.asr_engine_reset(_handle);
        if (rc != 0)
        {
            throw new InvalidOperationException(
                $"asr_engine_reset failed: {LastError}");
        }
    }

    /// <summary>Retired (in-process polish): always false. An external LLM reads llm_context.</summary>
    [Obsolete("In-process polish is retired; always false. Use llm_context (docs/LLM_INTERFACE.md).")]
    public bool RequestPolish(AsrPolishLevel level, string text)
    {
        ThrowIfDisposed();
        return false;
    }

    /// <summary>An exception thrown by an event handler (it must not unwind
    /// into native code). The engine keeps running.</summary>
    public event EventHandler<Exception>? CallbackError;

    private void OnNativeEvent(ref AsrEventNative ev, IntPtr userData)
    {
        try
        {
            Dispatch(ref ev);
        }
        catch (Exception ex)
        {
            try
            {
                CallbackError?.Invoke(this, ex);
            }
            catch
            {
                // never let an exception reach the native caller
            }
        }
    }

    private void Dispatch(ref AsrEventNative ev)
    {
        var args = AsrEventArgs.FromNative(ref ev);
        EventReceived?.Invoke(this, args);
        switch (args.Type)
        {
            case AsrEventType.Partial:
                Partial?.Invoke(this, args);
                break;
            case AsrEventType.Final:
                Final?.Invoke(this, args);
                break;
            case AsrEventType.Metrics:
                Metrics?.Invoke(this, args);
                break;
            case AsrEventType.Error:
                Error?.Invoke(this, args);
                break;
            case AsrEventType.Speaker:
                Speaker?.Invoke(this, args);
                break;
            case AsrEventType.Turn:
                Turn?.Invoke(this, args);
                break;
        }
    }

    private AsrConfigNative BuildNativeConfig(AsrEngineOptions options)
    {
        // Start from product defaults so unset fields match C ABI.
        var native = default(AsrConfigNative);
        NativeMethods.asr_config_init_defaults(ref native);

        native.ModelDir = PinUtf8(options.ModelDir);
        native.VadModelPath = PinUtf8(options.VadModelPath);
        native.TokensPath = PinUtf8(options.TokensPath);
        native.EncoderPath = PinUtf8(options.EncoderPath);
        native.DecoderPath = PinUtf8(options.DecoderPath);
        native.JoinerPath = PinUtf8(options.JoinerPath);
        native.Provider = PinUtf8(options.Provider);
        native.OpenvinoConfig = PinUtf8(options.OpenvinoConfig);

        if (options.SampleRate > 0)
        {
            native.SampleRate = options.SampleRate;
        }
        if (options.NumThreadsAsr > 0)
        {
            native.NumThreadsAsr = options.NumThreadsAsr;
        }
        native.EnableDiarization = options.EnableDiarization ? 1 : 0;
        native.MaxSpeakers = options.MaxSpeakers;
        native.PolishLevel = options.PolishLevel;
        if (options.MaxSpeechSec > 0)
        {
            native.MaxSpeechSec = options.MaxSpeechSec;
        }
        if (options.RtfWarnThreshold > 0)
        {
            native.RtfWarnThreshold = options.RtfWarnThreshold;
        }
        native.Debug = options.Debug ? 1 : 0;
        return native;
    }

    private IntPtr PinUtf8(string? value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return IntPtr.Zero;
        }
        var bytes = NativeMethods.Utf8Z(value);
        var handle = GCHandle.Alloc(bytes, GCHandleType.Pinned);
        _pinned.Add(handle);
        return handle.AddrOfPinnedObject();
    }

    private void ThrowIfDisposed()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_handle.IsInvalid || _handle.IsClosed)
        {
            throw new ObjectDisposedException(nameof(AsrEngine));
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }
        _disposed = true;
        _handle.Dispose();
        _nativeCallback = null;
        foreach (var h in _pinned)
        {
            if (h.IsAllocated)
            {
                h.Free();
            }
        }
        _pinned.Clear();
        GC.SuppressFinalize(this);
    }
}
