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
    public static extern IntPtr asr_engine_create(ref AsrConfigNative config);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_engine_create_ex(
        ref AsrConfigNative config,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_destroy(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_is_ready(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_set_options(
        IntPtr engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string options);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_stats_json(IntPtr engine, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_init_warnings(IntPtr engine, byte[]? output, int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_event_struct_size();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_set_callback(
        IntPtr engine,
        AsrEventCallback callback,
        IntPtr userData);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_push_pcm(
        IntPtr engine,
        float[] samples,
        int numSamples);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_flush(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_relabel(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_export(
        IntPtr engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string format,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reset_diarization(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_relabel_speakers(IntPtr engine, int numSpeakers);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_drain(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern double asr_engine_pending_sec(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_llm_session_json(
        IntPtr engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_engine_transcript_clear(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reset(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_engine_last_error(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_engine_provider_used(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_fell_back_to_cpu(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern double asr_engine_rtf(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern long asr_engine_segment_count(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_diarization_available();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern void asr_diarization_set_soft_cap(
        IntPtr engine,
        int maxPrototypes);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_diarization_speaker_count(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_available(IntPtr engine);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_label_speaker(
        IntPtr engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_reject_speaker(
        IntPtr engine,
        double t0,
        double t1,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_unlabel_speaker(
        IntPtr engine,
        double t0,
        double t1);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_enroll_speaker(
        IntPtr engine,
        float[] samples,
        int numSamples,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string speakerId,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? displayName);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_suggest(
        IntPtr engine,
        int k,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_save(
        IntPtr engine,
        [MarshalAs(UnmanagedType.LPUTF8Str)] string? path);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_engine_voiceprint_profiles(
        IntPtr engine,
        byte[]? output,
        int outputLen);

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_polish_available();

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern int asr_polish_request(
        IntPtr engine,
        AsrPolishLevel level,
        IntPtr utf8Text);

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
