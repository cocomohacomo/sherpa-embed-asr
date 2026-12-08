using System.Runtime.InteropServices;
using System.Text;

namespace SherpaEmbedAsr;

/// <summary>Raw P/Invoke surface for <c>sherpa_embed_asr.dll</c>.</summary>
internal static class NativeMethods
{
    private const string Dll = "sherpa_embed_asr";

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    public delegate void AsrEventCallback(ref AsrEventNative ev, IntPtr userData);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_version();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_config_init_defaults(ref AsrConfigNative config);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_config_init_low_mem(ref AsrConfigNative config);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern AsrEngineHandle asr_engine_create(ref AsrConfigNative config);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern AsrEngineHandle asr_engine_create_ex(
        ref AsrConfigNative config,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_destroy(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl, EntryPoint = "asr_engine_set_callback")]
    public static extern void asr_engine_clear_callback(IntPtr engine, IntPtr callback, IntPtr userData);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_is_ready(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_set_options(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_stats_json(AsrEngineHandle engine, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_init_warnings(AsrEngineHandle engine, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_event_struct_size();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_config_struct_size();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_set_callback(
        AsrEngineHandle engine,
        AsrEventCallback callback,
        IntPtr userData);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_push_pcm(
        AsrEngineHandle engine,
        float[] samples,
        int numSamples);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_push_pcm_interleaved(
        AsrEngineHandle engine,
        float[] frames,
        int numFrames,
        int numChannels);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_flush(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_relabel(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_export(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string format,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reset_diarization(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_relabel_speakers(AsrEngineHandle engine, int numSpeakers);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_drain(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern double asr_engine_pending_sec(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_llm_session_json(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_transcript_clear(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reset(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_engine_last_error(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_last_error_code(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_engine_provider_used(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_fell_back_to_cpu(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern double asr_engine_rtf(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern long asr_engine_segment_count(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_diarization_available();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_diarization_set_soft_cap(
        AsrEngineHandle engine,
        int maxPrototypes);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_diarization_speaker_count(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_available(AsrEngineHandle engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_label_speaker(
        AsrEngineHandle engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reject_speaker(
        AsrEngineHandle engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_unlabel_speaker(
        AsrEngineHandle engine,
        double t0,
        double t1);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_merge_speakers(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string fromId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string intoId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_move_segment(
        AsrEngineHandle engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? speakerId,
        byte[]? newId,
        int newIdLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_rename_speaker(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_speakers_json(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_set_hotwords(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? terms);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_edit_final(
        AsrEngineHandle engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        int learnHotwords,
        byte[]? addedJson,
        int addedLen);

    // text core alone (docs/HOMOPHONE.md): 正文化, masked estimate, homophone choices
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_text_create([MarshalAs(UnmanagedType.LPUTF8Str)] string options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_text_destroy(IntPtr text);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_text_last_error(IntPtr text);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_text_normalize(
        IntPtr text, [MarshalAs(UnmanagedType.LPUTF8Str)] string finalText, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_text_choose(
        IntPtr text, long choiceId, [MarshalAs(UnmanagedType.LPUTF8Str)] string choice, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_text_pending(IntPtr text, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_text_final(IntPtr text, long finalId, int marked, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_text_mask_probs(
        IntPtr text,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string left,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string options,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string right,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_text_reset(IntPtr text);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_homophones_json(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_choose_homophone(
        AsrEngineHandle engine,
        long choiceId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_homophone_evidence(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_add_homophone_evidence(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string lines);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_hotwords_json(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_enroll_speaker(
        AsrEngineHandle engine,
        float[] samples,
        int numSamples,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_suggest(
        AsrEngineHandle engine,
        int k,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_save(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? path);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_delete(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_reload(AsrEngineHandle engine);

    // voiceprint store alone (docs/VOICEPRINT_DB.md)
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_voiceprint_db_open([MarshalAs(UnmanagedType.LPUTF8Str)] string? options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_voiceprint_db_close(IntPtr db);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_voiceprint_db_last_error(IntPtr db);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_status(IntPtr db);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_path(IntPtr db, byte[]? out_, int outLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_reload(IntPtr db);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_list(IntPtr db, byte[]? out_, int outLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_get(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId, byte[]? out_, int outLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_enroll(IntPtr db, float[] samples, long numSamples, int sampleRate,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId, [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_enroll_file(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId, [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_delete(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_remove_sample(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string sampleId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_rename(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_voiceprint_db_set_active(IntPtr db, [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId, int active);

    /// <summary>SEASET01 settings pack (docs/SETTINGS_PACK.md); flags 0 = all.</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_export_settings(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_import_settings(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags);

    /// <summary>Storage (docs/STORAGE.md): passphrase-sealed settings packs and saved sessions.
    /// A null passphrase seals for this user on this machine (where the file is sealed).</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_export_settings_ex(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_import_settings_ex(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_export_session(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_import_session(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        int flags,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_save_session_audio(
        AsrEngineHandle engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_user_dir(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? userDir,
        byte[]? output,
        int outputLength);

    /// <summary>Host files sealed the library's way (docs/STORAGE.md).</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_seal_available();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_file_seal(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? userDir,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        byte[] data,
        long length,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase,
        byte[]? error,
        int errorLength);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_file_unseal(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? userDir,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? passphrase,
        out IntPtr output,
        out long length,
        byte[]? error,
        int errorLength);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_buffer_free(IntPtr buffer);

    /// <summary>Audio files without an engine (WAV / FLAC / MP3 / Ogg Vorbis / AIFF / CAF; M4A / AAC / WMA on Windows).</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_audio_decode_file(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        out IntPtr samples,
        out long frames,
        out int channels,
        out int sampleRate,
        byte[]? format,
        int formatLength,
        byte[]? error,
        int errorLength);

    /// <summary>An audio file block by block (asr_audio_reader_open / _read / _close).</summary>
    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_audio_reader_open(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string path,
        out AsrAudioReaderHandle reader,
        out int channels,
        out int sampleRate,
        out long frames,
        byte[]? format,
        int formatLength,
        byte[]? error,
        int errorLength);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_audio_reader_read(
        AsrAudioReaderHandle reader,
        [Out] float[] buffer,
        long maxFrames,
        out long got,
        byte[]? error,
        int errorLength);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_audio_reader_status(
        AsrAudioReaderHandle reader,
        out int state,
        out long framesRead,
        out long silenceFrames);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_audio_reader_close(IntPtr reader);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_profiles(
        AsrEngineHandle engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_bundle_check(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? root,
        byte[] missing,
        int missingLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_dictionary_apply(
        [MarshalAs(UnmanagedType.LPUTF8Str)] string dictionaryPath,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string text,
        byte[] output,
        int outputLen);

    public static string Utf8ZToString(byte[] buffer)
    {
        var n = Array.IndexOf(buffer, (byte)0);
        return Encoding.UTF8.GetString(buffer, 0, n < 0 ? buffer.Length : n);
    }

    public static string PtrToUtf8(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero)
        {
            return "";
        }
        // Native strings are UTF-8; Marshal.PtrToStringUTF8 is net5+.
        return Marshal.PtrToStringUTF8(ptr) ?? "";
    }

    public static string LibraryVersion()
    {
        return PtrToUtf8(asr_version());
    }

    public static byte[] Utf8Z(string? value)
    {
        if (string.IsNullOrEmpty(value))
        {
            return new byte[] { 0 };
        }
        var bytes = Encoding.UTF8.GetBytes(value);
        var withNul = new byte[bytes.Length + 1];
        Buffer.BlockCopy(bytes, 0, withNul, 0, bytes.Length);
        return withNul;
    }
}

/// <summary>Owns a native engine: released once, even without Dispose
/// (finalizer). The callback is detached first so the native worker never
/// calls a delegate the GC may already have collected.</summary>
public sealed class AsrEngineHandle : Microsoft.Win32.SafeHandles.SafeHandleZeroOrMinusOneIsInvalid
{
    public AsrEngineHandle() : base(true)
    {
    }

    protected override bool ReleaseHandle()
    {
        NativeMethods.asr_engine_clear_callback(handle, IntPtr.Zero, IntPtr.Zero);
        NativeMethods.asr_engine_destroy(handle);
        return true;
    }
}

/// <summary>An open asr_audio_reader_*, closed when released (no finalizer of our own).</summary>
public sealed class AsrAudioReaderHandle : Microsoft.Win32.SafeHandles.SafeHandleZeroOrMinusOneIsInvalid
{
    public AsrAudioReaderHandle() : base(true)
    {
    }

    protected override bool ReleaseHandle()
    {
        NativeMethods.asr_audio_reader_close(handle);
        return true;
    }
}
