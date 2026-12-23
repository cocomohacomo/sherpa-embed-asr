using System.Runtime.InteropServices;
using System.Text;

namespace SherpaEmbedAsr;

/// <summary>
/// The text core alone, without a recognizer (docs/HOMOPHONE.md): 正文化, the masked estimate and the
/// homophone choices on text the host has. Results are JSON as documented in <c>asr_c_api.h</c>.
/// </summary>
public sealed class AsrTextCore : IDisposable
{
    private IntPtr _handle;

    /// <param name="root">Install root (models/, configs/).</param>
    /// <param name="options">Extra options "k=v;k=v" (the engine's option names), or empty.</param>
    public AsrTextCore(string root, string options = "")
    {
        var opts = "root=" + root + (string.IsNullOrEmpty(options) ? "" : ";" + options);
        _handle = NativeMethods.asr_text_create(opts);
        if (_handle == IntPtr.Zero)
        {
            throw new InvalidOperationException("asr_text_create failed");
        }
        var err = LastError;
        if (!string.IsNullOrEmpty(err))
        {
            Dispose();
            throw new InvalidOperationException(err);
        }
    }

    public string LastError =>
        _handle == IntPtr.Zero ? "" : NativeMethods.PtrToUtf8(NativeMethods.asr_text_last_error(_handle));

    /// <summary>One final through 正文化: {"final","text","marked","edits","choices"}.</summary>
    public string Normalize(string finalText) =>
        Read((buf, n) => NativeMethods.asr_text_normalize(_handle, finalText, buf, n), "asr_text_normalize");

    /// <summary>The user's pick: [{"final","by","before","text","choices"}] (the picked final first).</summary>
    public string Choose(long choiceId, string choice) =>
        Read((buf, n) => NativeMethods.asr_text_choose(_handle, choiceId, choice, buf, n), "asr_text_choose");

    /// <summary>Every pending choice of the session.</summary>
    public string Pending() => Read((buf, n) => NativeMethods.asr_text_pending(_handle, buf, n), "asr_text_pending", true);

    /// <summary>A final's current text; marked: pending points as [a/b/other].</summary>
    public string Final(long finalId, bool marked = false) =>
        Read((buf, n) => NativeMethods.asr_text_final(_handle, finalId, marked ? 1 : 0, buf, n), "asr_text_final", true);

    /// <summary>Masked estimate: JSON [p, …] for the options (one per line) between left and right.</summary>
    public string MaskProbs(string left, IEnumerable<string> options, string right) =>
        Read((buf, n) => NativeMethods.asr_text_mask_probs(_handle, left, string.Join("\n", options), right, buf, n),
            "asr_text_mask_probs", true);

    /// <summary>New meeting: forget the window, the choices and the user's picks.</summary>
    public void Reset()
    {
        ThrowIfDisposed();
        NativeMethods.asr_text_reset(_handle);
    }

    // normalize / choose change the session (repeatable false): one call only, into a buffer for
    // any usual result. A longer one is an error, never a cut-off JSON; a plain query is asked again.
    private string Read(Func<byte[], int, int> call, string name, bool repeatable = false)
    {
        ThrowIfDisposed();
        var buf = new byte[1 << 16];
        while (true)
        {
            var n = call(buf, buf.Length);
            if (n < 0)
            {
                throw new InvalidOperationException($"{name} failed: {LastError}");
            }
            if (n < buf.Length)
            {
                return Encoding.UTF8.GetString(buf, 0, n);
            }
            if (!repeatable)
            {
                throw new InvalidOperationException($"{name}: the result ({n} bytes) is longer than the buffer");
            }
            buf = new byte[n + 1];
        }
    }

    private void ThrowIfDisposed()
    {
        if (_handle == IntPtr.Zero)
        {
            throw new ObjectDisposedException(nameof(AsrTextCore));
        }
    }

    public void Dispose()
    {
        if (_handle != IntPtr.Zero)
        {
            NativeMethods.asr_text_destroy(_handle);
            _handle = IntPtr.Zero;
        }
    }
}
