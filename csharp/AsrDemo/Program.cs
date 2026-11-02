using System.Buffers.Binary;
using SherpaEmbedAsr;

namespace AsrDemo;

/// <summary>
/// File demo mirroring apps/asr_demo_file.cpp for Windows DX / C#.
/// </summary>
internal static class Program
{
    private static int Main(string[] args)
    {
        if (args.Length < 1)
        {
            Console.Error.WriteLine(
                "Usage: AsrDemo <wav16mono.wav> [--provider cpu|openvino:...] " +
                "[--polish keba|filler|normalize|summarize] [--low-mem]");
            return 1;
        }

        var wav = args[0];
        string? provider = null;
        var polish = AsrPolishLevel.Off;
        var lowMem = false;
        for (var i = 1; i < args.Length; i++)
        {
            var a = args[i];
            if (a == "--provider" && i + 1 < args.Length)
            {
                provider = args[++i];
            }
            else if (a == "--polish" && i + 1 < args.Length)
            {
                polish = ParsePolish(args[++i]);
            }
            else if (a == "--low-mem")
            {
                lowMem = true;
            }
        }

        if (!TryLoadWav16Mono(wav, out var pcm, out var sampleRate))
        {
            Console.Error.WriteLine($"Failed to load 16-bit mono WAV: {wav}");
            return 1;
        }
        if (sampleRate != 16000)
        {
            Console.Error.WriteLine($"Expected 16 kHz WAV, got {sampleRate}");
            return 1;
        }

        var options = lowMem
            ? AsrEngineOptions.CreateLowMem()
            : AsrEngineOptions.CreateDefaults();
        if (!string.IsNullOrEmpty(provider))
        {
            options.Provider = provider;
        }
        options.PolishLevel = polish;

        Console.WriteLine($"sherpa-embed-asr {AsrEngine.Version}");
        Console.WriteLine($"polish_available={AsrEngine.PolishAvailable}");
        Console.WriteLine($"low_mem={lowMem} threads={options.NumThreadsAsr}");

        using var engine = new AsrEngine(options);
        engine.Partial += (_, e) => Console.WriteLine($"[partial] {e.Text}");
        engine.Final += (_, e) =>
            Console.WriteLine($"[final]   {e.Text}  rtf={e.Rtf}");
        engine.Polished += (_, e) => Console.WriteLine($"[polish]  {e.Text}");
        engine.Metrics += (_, e) =>
            Console.WriteLine(
                $"[metrics] {e.Text} provider={e.ProviderUsed} " +
                $"fallback_cpu={e.FellBackToCpu} rtf={e.Rtf}");
        engine.Speaker += (_, e) => Console.WriteLine($"[speaker] {e.SpkId}");
        engine.Error += (_, e) => Console.Error.WriteLine($"[error]   {e.Text}");

        if (string.IsNullOrEmpty(engine.ProviderUsed) &&
            !string.IsNullOrEmpty(engine.LastError))
        {
            Console.Error.WriteLine($"Init error: {engine.LastError}");
            return 2;
        }

        const int chunk = 1600; // 100 ms @ 16 kHz
        for (var i = 0; i < pcm.Length; i += chunk)
        {
            var n = Math.Min(chunk, pcm.Length - i);
            engine.PushPcm(pcm.AsSpan(i, n));
        }
        engine.Flush();

        if (polish != AsrPolishLevel.Off && AsrEngine.PolishAvailable)
        {
            Console.WriteLine("(waiting briefly for async polish…)");
            Thread.Sleep(TimeSpan.FromSeconds(15));
        }

        Console.WriteLine(
            $"segments={engine.SegmentCount} aggregate_rtf={engine.Rtf} " +
            $"provider={engine.ProviderUsed} fallback_cpu={engine.FellBackToCpu}");
        return 0;
    }

    private static AsrPolishLevel ParsePolish(string value) =>
        value.ToLowerInvariant() switch
        {
            "keba" or "a" => AsrPolishLevel.Keba,
            "filler" or "b" => AsrPolishLevel.Filler,
            "normalize" or "c" or "seibun" => AsrPolishLevel.Normalize,
            "summarize" or "summary" => AsrPolishLevel.Summarize,
            _ => AsrPolishLevel.Off,
        };

    private static bool TryLoadWav16Mono(
        string path,
        out float[] pcm,
        out int sampleRate)
    {
        pcm = Array.Empty<float>();
        sampleRate = 0;
        try
        {
            var bytes = File.ReadAllBytes(path);
            if (bytes.Length < 44)
            {
                return false;
            }
            if (System.Text.Encoding.ASCII.GetString(bytes, 0, 4) != "RIFF" ||
                System.Text.Encoding.ASCII.GetString(bytes, 8, 4) != "WAVE")
            {
                return false;
            }

            var offset = 12;
            ushort audioFormat = 0;
            ushort channels = 0;
            ushort bits = 0;
            var dataOffset = -1;
            var dataSize = 0;
            while (offset + 8 <= bytes.Length)
            {
                var id = System.Text.Encoding.ASCII.GetString(bytes, offset, 4);
                var size = BinaryPrimitives.ReadInt32LittleEndian(
                    bytes.AsSpan(offset + 4, 4));
                offset += 8;
                if (id == "fmt " && size >= 16)
                {
                    audioFormat = BinaryPrimitives.ReadUInt16LittleEndian(
                        bytes.AsSpan(offset, 2));
                    channels = BinaryPrimitives.ReadUInt16LittleEndian(
                        bytes.AsSpan(offset + 2, 2));
                    sampleRate = BinaryPrimitives.ReadInt32LittleEndian(
                        bytes.AsSpan(offset + 4, 4));
                    bits = BinaryPrimitives.ReadUInt16LittleEndian(
                        bytes.AsSpan(offset + 14, 2));
                }
                else if (id == "data")
                {
                    dataOffset = offset;
                    dataSize = size;
                    break;
                }
                offset += size;
            }

            if (audioFormat != 1 || channels != 1 || bits != 16 ||
                dataOffset < 0 || dataSize <= 0)
            {
                return false;
            }

            var n = dataSize / 2;
            pcm = new float[n];
            for (var i = 0; i < n; i++)
            {
                var s = BinaryPrimitives.ReadInt16LittleEndian(
                    bytes.AsSpan(dataOffset + i * 2, 2));
                pcm[i] = s / 32768f;
            }
            return true;
        }
        catch
        {
            return false;
        }
    }
}
