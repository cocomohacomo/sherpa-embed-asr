"""The C# AudioFileReader and the Python AudioReader give the same samples
(byte for byte) for every container the native decoder reads. Needs the .NET
SDK, ffmpeg and the native library; skipped otherwise."""
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sherpa_embed_asr import audio_io
from sherpa_embed_asr.native_abi import find_library

ROOT = Path(__file__).resolve().parents[2]
CSPROJ = ROOT / "csharp" / "SherpaEmbedAsr" / "SherpaEmbedAsr.csproj"

PROGRAM = """using SherpaEmbedAsr;
foreach (var p in args) {
  try {
    using var r = new AudioFileReader(p);
    var buf = new float[777 * r.Channels]; var all = new List<float>(); int n;
    while ((n = r.Read(buf)) > 0) all.AddRange(buf.AsSpan(0, n * r.Channels).ToArray());
    var bytes = new byte[all.Count * 4]; Buffer.BlockCopy(all.ToArray(), 0, bytes, 0, bytes.Length);
    Console.WriteLine($"{r.Channels} {r.SampleRate} {Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes)).ToLowerInvariant()}");
  } catch (AsrException e) { Console.WriteLine($"ERR {e.Code}"); }
}
"""

# (extension, ffmpeg codec arguments)
FORMATS = (("wav", ["-c:a", "pcm_s24le"]), ("flac", []), ("mp3", []), ("ogg", ["-c:a", "libvorbis"]),
           ("caf", ["-c:a", "pcm_s16be"]), ("aiff", []))


@unittest.skipUnless(shutil.which("dotnet") and shutil.which("ffmpeg"), ".NET SDK or ffmpeg not installed")
@unittest.skipUnless(os.name != "nt", "the library search path is set for Linux / macOS")
class CSharpReaderParityTests(unittest.TestCase):
    def test_same_samples_as_python(self) -> None:
        lib = find_library(ROOT)
        if lib is None or not audio_io.native_decoder_available():
            self.skipTest("native library not built")
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            app = td_p / "app"
            app.mkdir()
            (app / "parity.csproj").write_text(
                '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                "<TargetFramework>net8.0</TargetFramework><Nullable>enable</Nullable>"
                "<ImplicitUsings>enable</ImplicitUsings></PropertyGroup>"
                f'<ItemGroup><ProjectReference Include="{CSPROJ}" /></ItemGroup></Project>')
            (app / "Program.cs").write_text(PROGRAM)
            out = td_p / "bin"
            b = subprocess.run(["dotnet", "build", str(app), "-nologo", "-v", "q", "-o", str(out)],
                               capture_output=True, text=True, timeout=600)
            if b.returncode != 0:
                self.fail("dotnet build failed:\n" + b.stdout[-2000:] + b.stderr[-2000:])

            t = np.arange(44100 * 2) / 44100.0
            wav = td_p / "src.wav"
            import soundfile  # noqa: F401  (test dependency of the suite)

            stereo = np.stack([0.3 * np.sin(2 * np.pi * 440 * t), 0.2 * np.sin(2 * np.pi * 660 * t)], 1)
            soundfile.write(wav, stereo.astype(np.float32), 44100, subtype="PCM_16")
            files = []
            for ext, args in FORMATS:
                f = td_p / f"a.{ext}"
                subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(wav), *args, str(f)], check=True)
                files.append(f)

            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib.parent), env.get("LD_LIBRARY_PATH", "")])
            env["DYLD_LIBRARY_PATH"] = os.pathsep.join([str(lib.parent), env.get("DYLD_LIBRARY_PATH", "")])
            r = subprocess.run(["dotnet", str(out / "parity.dll"), *map(str, files)], capture_output=True, text=True,
                               env=env, timeout=300)
            self.assertEqual(r.returncode, 0, r.stderr)
            lines = r.stdout.strip().splitlines()
            self.assertEqual(len(lines), len(files), r.stdout)
            for f, line in zip(files, lines):
                with self.subTest(fmt=f.suffix):
                    with audio_io.AudioReader(f) as rd:
                        pcm = np.concatenate(list(rd.blocks(1000)))
                        want = f"{rd.channels} {rd.sample_rate} " + hashlib.sha256(
                            np.ascontiguousarray(pcm, dtype="<f4").tobytes()).hexdigest()
                    self.assertEqual(line, want)


if __name__ == "__main__":
    unittest.main()
