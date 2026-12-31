using System.Runtime.InteropServices;

namespace SherpaEmbedAsr;

/// <summary>Matches <c>AsrEventType</c> in asr_c_api.h.</summary>
public enum AsrEventType
{
    Partial = 1,
    Final = 2,
    Speaker = 3,
    Polished = 4,
    Metrics = 5,
    Error = 6,
    Turn = 7,
    /// <summary>Second simultaneous voice: SpkId = partner, OtherSpkId = primary.</summary>
    Overlap = 8,
    /// <summary>Phase 17 session re-labeling: SpkId = corrected, OtherSpkId = live.</summary>
    Relabel = 9,
    /// <summary>Option llm_context=1: right after each final, Text = llm_context JSON
    /// (docs/LLM_INTERFACE.md; "reading" is null, the host adds a kana reading).</summary>
    LlmContext = 10,
    /// <summary>Context correction (on by default, docs/LIGHT_CORRECTION.md): Text = corrected or
    /// suggested text, RawText = the final, CorrectionApplied = 1 when already applied to the
    /// exports, else a suggestion for the user to accept.</summary>
    Correction = 11,
    /// <summary>正文化 of a final: Text = written style, RawText = the final, CorrectionOptions = edits JSON.</summary>
    Normalized = 12,
}

/// <summary>Retired (in-process polish): anything but Off makes init warn polish_retired.</summary>
public enum AsrPolishLevel
{
    Off = 0,
    Keba = 1,
    Filler = 2,
    Normalize = 3,
    Summarize = 4,
    Clean = 5,   // keba → filler
    Formal = 6,  // keba → filler → normalize
    A = 1,
    B = 2,
    C = 3,
}

/// <summary>Native <c>AsrConfig</c> (UTF-8 path pointers owned by caller).</summary>
[StructLayout(LayoutKind.Sequential)]
public struct AsrConfigNative
{
    public IntPtr ModelDir;
    public IntPtr VadModelPath;
    public IntPtr TokensPath;
    public IntPtr EncoderPath;
    public IntPtr DecoderPath;
    public IntPtr JoinerPath;
    public IntPtr Provider;
    public IntPtr OpenvinoConfig;
    public int SampleRate;
    public int NumThreadsAsr;
    public int EnableDiarization;
    public int MaxSpeakers;
    public AsrPolishLevel PolishLevel;
    public float MaxSpeechSec;
    public float RtfWarnThreshold;
    public int Debug;
}

/// <summary>Native <c>AsrEvent</c> passed to the unmanaged callback.</summary>
[StructLayout(LayoutKind.Sequential)]
public struct AsrEventNative
{
    public AsrEventType Type;
    public IntPtr Text;
    public IntPtr SpkId;
    public double T0Sec;
    public double T1Sec;
    public double Rtf;
    public double AudioSec;
    public double WallSec;
    public long RssBytes;
    public IntPtr ProviderUsed;
    public int FellBackToCpu;
    public int TurnIndex;
    public int SpeakerCount;
    // ---- Phase 14 (appended in asr_c_api.h; same order/types) ----
    public double SpeechT0Sec;
    public double SpeechT1Sec;
    public int Overlapped;
    public int Backchannel;
    public IntPtr RawText;
    public IntPtr OtherSpkId;
    // ---- Phase 19 (appended) ----
    public IntPtr CharTimes; // const double*
    public int CharCount;
    // ---- Voiceprint (appended) ----
    public IntPtr SpeakerStatus;
    public IntPtr SpeakerAssignment;
    public IntPtr SpeakerName;
    public double SpeakerConfidence;
    public IntPtr SpeakerCandidates;
    // ---- Unique timestamps (appended) ----
    public double T0Unix;
    public double T1Unix;
    // ---- Context correction (appended) ----
    public int CorrectionApplied;
    public double CorrectionProb;
    public IntPtr CorrectionOptions;
    // ---- Multichannel input (appended) ----
    public int Channel;
    // ---- Language profiles (appended) ----
    public IntPtr Language;
    // ---- Input integrity (appended) ----
    public double LostHeadSec;
}

/// <summary>Managed mirror of a native ASR event.</summary>
public sealed class AsrEventArgs : EventArgs
{
    public AsrEventType Type { get; init; }
    public string Text { get; init; } = "";
    public string SpkId { get; init; } = "";
    public double T0Sec { get; init; }
    public double T1Sec { get; init; }
    public double Rtf { get; init; }
    public double AudioSec { get; init; }
    public double WallSec { get; init; }
    public long RssBytes { get; init; }
    public string ProviderUsed { get; init; } = "";
    public bool FellBackToCpu { get; init; }
    public int TurnIndex { get; init; } = -1;
    public int SpeakerCount { get; init; }
    /// <summary>Unpadded speech span (speaker-turn timing).</summary>
    public double SpeechT0Sec { get; init; }
    public double SpeechT1Sec { get; init; }
    public bool Overlapped { get; init; }
    public bool Backchannel { get; init; }
    /// <summary>Final: ASR text before punctuation.</summary>
    public string RawText { get; init; } = "";
    /// <summary>Overlap: the primary speaker. Relabel: the live id.</summary>
    public string OtherSpkId { get; init; } = "";
    /// <summary>Final: absolute start time of each non-punctuation character of RawText.</summary>
    public double[] CharTimes { get; init; } = Array.Empty<double>();
    /// <summary>identified | unknown | unidentifiable (empty when identification is off).</summary>
    public string SpeakerStatus { get; init; } = "";
    public string SpeakerAssignment { get; init; } = "";
    public string SpeakerName { get; init; } = "";
    public double SpeakerConfidence { get; init; }
    /// <summary>JSON array of candidates; empty when unused.</summary>
    public string SpeakerCandidates { get; init; } = "";
    /// <summary>Seconds since 1970, unique across reset / flush (0 = unknown).</summary>
    public double T0Unix { get; init; }
    public double T1Unix { get; init; }
    /// <summary>T0Unix as a local date-time (null when unknown).</summary>
    /// <summary>Correction: true = decided by the library (replace the final), false = suggestion.</summary>
    public bool CorrectionApplied { get; init; }
    /// <summary>Correction: probability of the new text (0 for a marked suggestion).</summary>
    public double CorrectionProb { get; init; }
    /// <summary>Correction: JSON [{"text","prob"}]; empty when none.</summary>
    public string CorrectionOptions { get; init; } = "";
    /// <summary>Final / speaker / partial: the input channel (0 for single-channel input).</summary>
    public int Channel { get; init; }

    /// <summary>The language whose model decoded a final (option language, or one of asr_languages).</summary>
    public string Language { get; init; } = "";
    /// <summary>Seconds of the utterance's start the ring no longer held (0 = complete).</summary>
    public double LostHeadSec { get; init; }
    public DateTimeOffset? Start => T0Unix > 0 ? DateTimeOffset.FromUnixTimeMilliseconds((long)(T0Unix * 1000)) : null;

    internal static AsrEventArgs FromNative(ref AsrEventNative ev)
    {
        return new AsrEventArgs
        {
            Type = ev.Type,
            Text = NativeMethods.PtrToUtf8(ev.Text),
            SpkId = NativeMethods.PtrToUtf8(ev.SpkId),
            T0Sec = ev.T0Sec,
            T1Sec = ev.T1Sec,
            Rtf = ev.Rtf,
            AudioSec = ev.AudioSec,
            WallSec = ev.WallSec,
            RssBytes = ev.RssBytes,
            ProviderUsed = NativeMethods.PtrToUtf8(ev.ProviderUsed),
            FellBackToCpu = ev.FellBackToCpu != 0,
            TurnIndex = ev.TurnIndex,
            SpeakerCount = ev.SpeakerCount,
            SpeechT0Sec = ev.SpeechT0Sec,
            SpeechT1Sec = ev.SpeechT1Sec,
            Overlapped = ev.Overlapped != 0,
            Backchannel = ev.Backchannel != 0,
            RawText = NativeMethods.PtrToUtf8(ev.RawText),
            OtherSpkId = NativeMethods.PtrToUtf8(ev.OtherSpkId),
            CharTimes = CopyTimes(ev.CharTimes, ev.CharCount),
            SpeakerStatus = NativeMethods.PtrToUtf8(ev.SpeakerStatus),
            SpeakerAssignment = NativeMethods.PtrToUtf8(ev.SpeakerAssignment),
            SpeakerName = NativeMethods.PtrToUtf8(ev.SpeakerName),
            SpeakerConfidence = ev.SpeakerConfidence,
            SpeakerCandidates = NativeMethods.PtrToUtf8(ev.SpeakerCandidates),
            T0Unix = ev.T0Unix,
            T1Unix = ev.T1Unix,
            CorrectionApplied = ev.CorrectionApplied != 0,
            CorrectionProb = ev.CorrectionProb,
            CorrectionOptions = NativeMethods.PtrToUtf8(ev.CorrectionOptions),
            Channel = ev.Channel,
            Language = NativeMethods.PtrToUtf8(ev.Language),
            LostHeadSec = ev.LostHeadSec,
        };
    }

    private static double[] CopyTimes(IntPtr ptr, int count)
    {
        if (ptr == IntPtr.Zero || count <= 0)
        {
            return Array.Empty<double>();
        }
        var times = new double[count];
        Marshal.Copy(ptr, times, 0, count);
        return times;
    }
}

/// <summary>Managed engine configuration before marshaling to native.</summary>
public sealed class AsrEngineOptions
{
    public string? ModelDir { get; set; }
    public string? VadModelPath { get; set; }
    public string? TokensPath { get; set; }
    public string? EncoderPath { get; set; }
    public string? DecoderPath { get; set; }
    public string? JoinerPath { get; set; }
    public string? Provider { get; set; }
    /// <summary>Ignored (OpenVINO is not on the product path); kept for the struct layout.</summary>
    public string? OpenvinoConfig { get; set; }
    /// <summary>Hz of the audio pushed to the engine (converted to 16 kHz inside); default 16000.</summary>
    public int SampleRate { get; set; }
    public int NumThreadsAsr { get; set; }
    public bool EnableDiarization { get; set; }
    public int MaxSpeakers { get; set; }
    public AsrPolishLevel PolishLevel { get; set; } = AsrPolishLevel.Off;
    public float MaxSpeechSec { get; set; }
    public float RtfWarnThreshold { get; set; }
    public bool Debug { get; set; }

    /// <summary>
    /// Extra native options (<c>asr_engine_create_ex</c>), e.g.
    /// <c>embedding_model=models/x.onnx;segmentation_model=...;early_commit_sec=8</c>.
    /// </summary>
    public string? ExtraOptions { get; set; }

    /// <summary>
    /// Settings file (<c>configs/asr_diarization.json</c> etc.), read through the
    /// schema shared with the Python harness. Its values override the fields
    /// above; <see cref="ExtraOptions"/> override the file. Relative paths
    /// resolve against the install root.
    /// </summary>
    public string? ConfigPath { get; set; }

    /// <summary><see cref="ExtraOptions"/> with <c>config=</c> prepended.</summary>
    internal string? NativeOptions =>
        string.IsNullOrEmpty(ConfigPath)
            ? ExtraOptions
            : $"config={ConfigPath};{ExtraOptions}";

    /// <summary>Product defaults (CPU provider).</summary>
    public static AsrEngineOptions CreateDefaults()
    {
        var native = default(AsrConfigNative);
        NativeMethods.asr_config_init_defaults(ref native);
        return FromNativeDefaults(ref native);
    }

    /// <summary>~3.8 GB laptop profile (1 ASR thread).</summary>
    public static AsrEngineOptions CreateLowMem()
    {
        var native = default(AsrConfigNative);
        NativeMethods.asr_config_init_low_mem(ref native);
        return FromNativeDefaults(ref native);
    }

    private static AsrEngineOptions FromNativeDefaults(ref AsrConfigNative native)
    {
        // Native default setters store string literals; copy to managed.
        return new AsrEngineOptions
        {
            ModelDir = NativeMethods.PtrToUtf8(native.ModelDir),
            VadModelPath = NativeMethods.PtrToUtf8(native.VadModelPath),
            Provider = NativeMethods.PtrToUtf8(native.Provider),
            SampleRate = native.SampleRate,
            NumThreadsAsr = native.NumThreadsAsr,
            EnableDiarization = native.EnableDiarization != 0,
            MaxSpeakers = native.MaxSpeakers,
            PolishLevel = native.PolishLevel,
            MaxSpeechSec = native.MaxSpeechSec,
            RtfWarnThreshold = native.RtfWarnThreshold,
            Debug = native.Debug != 0,
        };
    }
}
