namespace SherpaEmbedAsr;

/// <summary>AsrErrorCode of asr_c_api.h: why a call failed. New codes may be added;
/// treat an unknown negative value as <see cref="Failed"/>.</summary>
public enum AsrErrorCode
{
    Ok = 0,
    Failed = -1,
    InvalidArgument = -2,
    NotReady = -3,
    Busy = -4,
    NotFound = -5,
    Io = -6,
    Format = -7,
    Unsupported = -8,
    CryptoUnavailable = -9,
    PassphraseRequired = -10,
    AccessDenied = -11,
    Internal = -12,
}

/// <summary>A native call failed; <see cref="Code"/> says why (the message is the library's text).
/// Derives from InvalidOperationException, which earlier versions threw.</summary>
public sealed class AsrException : InvalidOperationException
{
    public AsrException(string message, AsrErrorCode code) : base(message) => Code = code;

    public AsrErrorCode Code { get; }
}
