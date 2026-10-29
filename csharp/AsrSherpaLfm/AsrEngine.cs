// Phase 5 stub — P/Invoke sketch for Windows DX.
using System;
using System.Runtime.InteropServices;

namespace AsrSherpaLfm;

public static class NativeMethods
{
    private const string Dll = "asr_sherpa_lfm";

    [DllImport(Dll, CallingConvention = CallingConvention.Cdecl)]
    public static extern IntPtr asr_version();

    // Full AsrConfig / callbacks land in Phase 5.
}
