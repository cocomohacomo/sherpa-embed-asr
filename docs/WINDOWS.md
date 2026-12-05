# Windows DX path — `D:\DX\sherpa-embed-asr`

実機での一通りの確認（ビルド・テスト・速度とメモリの計測・配布・UI）は [CURSOR_REAL_MACHINE_TEST.md](CURSOR_REAL_MACHINE_TEST.md)。
Cursor では「実機テスト」と頼むと `.cursor/rules/real-machine-test.mdc` が読み込まれる。

## Layout

Mirror this repository under `D:\DX\sherpa-embed-asr`. GitHub product name target: **sherpa-embed-asr** (current remote may still be `sherpa-embed-asr` / zipformer until rename).

## Quick start

```powershell
cd D:\DX\sherpa-embed-asr
git pull   # need Phase 2 on main (CER + diarization)
.\scripts\windows\fetch_models.ps1
python -m pip install -e .\python
python -m pip install -e ".\python[cer]"
.\benchmark\run_benchmark.ps1 -Wav .\testdata\fixtures\sample_16k.wav
.\scripts\windows\pack_distro.ps1

# Suite UI ベンチ（ダブルクリック可）
.\ベンチマーク起動.cmd
# または .\asr-bench-web.cmd / .\asr-bench-console.cmd / .\asr-bench.cmd
```

## Prebuilt Windows zip (from Linux CI / cloud)

On a Linux host with MinGW-w64:

```bash
./scripts/pack_distro_windows_cross.sh
# → dist/sherpa-embed-asr-0.13.0-phase19-windows-x64.zip
```

Unpack on the PC, then run `bin\asr_bundle_check.exe`. Requires **VC++ 2015–2022 x64** redistributable (`https://aka.ms/vs/17/release/vc_redist.x64.exe`) for `onnxruntime.dll`. Native `pack_distro.ps1` embeds those CRT DLLs when packing on Windows with Visual Studio (C++ workload) installed: they are copied from its `VC\Redist\MSVC` folder, the only copies its license lets us redistribute (`scripts/windows/vc_redist.ps1`); without Visual Studio they are left out with a warning. The bench launchers check for the runtime (in `bin\` or installed) and, when it is missing, offer to open Microsoft's installer instead of failing on a DLL error.

## Same-machine vs whisper-diarization-suite

Set the suite checkout (often nearby under `D:\DX\`):

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
cd D:\DX\sherpa-embed-asr
.\scripts\windows\compare_vs_suite.ps1 `
  -Wav .\testdata\fixtures\sample_16k.wav `
  -Provider 'openvino:configs\openvino-gpu.config' `
  -SuiteAsrDevice GPU `
  -CerEval -CerLimit 20
```

Artifacts land in `benchmark_out\target_pc_compare\` (`compare.json`, `host_info.json`, `cer_*.json`, `report.html`).  
Cloud/VM numbers are **not** a substitute for this host — only results from this laptop count for RTF ≤ 1.2 / CER < 0.1 gates.

Eval corpora (JSUT / CV-JA) alone:

```powershell
.\scripts\windows\fetch_eval_data.ps1 -Limit 50 -Corpus jsut_basic5000
```

## OpenVINO ORT (Python) + sherpa-onnx

```powershell
# (A) Python ORT EP only — host_info / suite tools (does NOT fix sherpa Zipformer)
.\scripts\windows\setup_openvino_ort.ps1
python -m sherpa_embed_asr.host_info   # openvino_ep_available should be true

# (B) Product Zipformer on OpenVINO — rebuild sherpa against Intel OV ORT NuGet
.\scripts\windows\build_sherpa_openvino.ps1
# → ready.json. OV is opt-in: set SHERPA_ONNX_OPENVINO=1 / call env.bat
# Default ベンチマーク起動.cmd stays on CPU ORT (no OV provider DLL injection).
.\scripts\windows\switch_sherpa_ort.ps1 -Mode Cpu      # safe default
.\scripts\windows\switch_sherpa_ort.ps1 -Mode OpenVino # opt-in only
```

詳細: [SHERPA_OPENVINO.md](SHERPA_OPENVINO.md)

- `onnxruntime-openvino` enables **Python** `OpenVINOExecutionProvider` (host_info / suite-adjacent tooling).
- **pip `sherpa-onnx` is CPU-only** by default. OV rebuild is opt-in via `SHERPA_ONNX_OPENVINO=1`.
- Do not mix pip OpenVINO **2026.x** preload with NuGet OV EP (**ORT 1.24 / OV 2025.4**) — entry-point dialog on `providers_openvino.dll`.
- DLL isolation (suite lesson): `sherpa_embed_asr.dll_guard` pins VC++ + `sherpa_onnx/lib/onnxruntime.dll` by full path before other natives, demotes PATH dirs that contain a foreign `onnxruntime.dll` (e.g. stray `Python311\Scripts\onnxruntime.dll`). Do not `import onnxruntime` before sherpa in the bench process (pip ORT 1.31 capi also ships `providers_openvino.dll`). Probe: `python scripts/windows/_probe_loaded_dlls.py`.

## Native DLL for C# (Phase 5)

1. Build sherpa-onnx (OpenVINO EP preferred) and set `SHERPA_ONNX_ROOT`.
2. `cmake -S . -B build -A x64 && cmake --build build --config Release`
3. `dotnet build csharp/SherpaEmbedAsr.sln -c Release`
4. Run `AsrDemo` with DLL on PATH / beside the exe:

```powershell
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

See [PHASE5_CSHARP_LOW_MEM.md](PHASE5_CSHARP_LOW_MEM.md). Low-mem compare:

```powershell
.\scripts\windows\compare_vs_suite.ps1 -LowMem -SkipSuite
```

## Python ↔ C++ parity tests on Windows

`python/tests/native_build.py` finds the MSVC build in `build\Release\` (or `build-dist\Release\`)
and puts the sherpa-onnx DLLs on the search path (from `build\CMakeCache.txt` and the `sherpa_onnx` wheel).
Another folder: `$env:SHERPA_EMBED_ASR_BUILD_DIR = "<folder with sherpa_embed_asr.dll and the tools>"`.

```powershell
cmake -S . -B build -A x64 && cmake --build build --config Release
cd python; python -m pytest -q tests -rs   # -rs lists what was skipped and why
```
Earlier versions looked only for `build/libsherpa_embed_asr.so`, so on Windows every parity test was skipped.
Expected skips on Windows: the Linux distro / release archive / `cc` + `pkg-config` example tests.

## 配布パッケージを作る（Windows 実機）

```powershell
# sherpa-onnx の C API フォルダ（例: OpenVINO 版を自前ビルドした install-openvino）
.\scripts\windows\pack_distro.ps1 -SherpaOnnxRoot D:\path\to\install-openvino
# 省略時は $env:SHERPA_ONNX_ROOT、無ければ build\CMakeCache.txt の SHERPA_ONNX_ROOT
# → dist\sherpa-embed-asr\ と dist\sherpa-embed-asr-<版>-windows-x64.zip（+ .sha256）
```

中身: `bin\`（sherpa_embed_asr.dll・sherpa-onnx / onnxruntime・VC++ ランタイム・`asr_bundle_check.exe` ほか）、
`models\`、`configs\`、`csharp\`、`python\`（埋め込み CPython 3.11）、`benchmark\`、起動用 `.cmd`、
`sherpa_embed_asr_manifest.json`（全ファイルの sha256）。`-NoModels` でモデル無し。

作成の最後に、詰めたフォルダで次の確認が通らないと zip を作らない:
`bin\asr_bundle_check.exe` と、埋め込み Python での `benchmark\smoke_engine.py --engine native`
（`bin\` の C++ エンジンを読み、`testdata\fixtures\mic_clip_5s.wav` を書き起こす）。
受け取った PC でも同じ確認ができる: `python\python.exe benchmark\smoke_engine.py`。

## ベンチの認識エンジン

既定は `auto`: C++ ライブラリ（配布パックの `bin\`、`SHERPA_EMBED_ASR_LIB`、開発中は `build\Release\`）が
見つかれば C++ エンジン、無ければ Python の参照実装。起動時の診断に「エンジン: C++」/「エンジン: Python」と出る。

```powershell
.\asr-bench-web.cmd --engine python     # 参照実装に固定（$env:ASR_ENGINE = "python" と同じ）
.\asr-bench-web.cmd --engine native     # C++ に固定（ライブラリが無ければ起動時にエラー）
```
詳細は [ENGINE.md](ENGINE.md)。

## ベンチの話者分離 ON / OFF

起動後に切り替えられる: ブラウザ版はヘッダーの「話者分離」、ウィンドウ版も同じ位置のチェック、コンソール版はメニュー `d`
（Web API `POST /api/diarization {"on": true|false}`）。切り替えるとモデルを読み直す（数秒〜十数秒）。
ファイル処理中・リアルタイム中・読み込み中は切り替えられない。起動時の既定は従来どおり `--diarization` /
`--no-diarization` / `ASR_ENABLE_DIARIZATION`。

## ベンチのファイル処理：話者と操作

- **ファイルごとに新しい会議**として扱う。話者は毎回 spk_0 から（前のファイルの話者は引き継がない）。
  リアルタイムも開始のたびに新しい会議。エンジン側は `reset_diarization`（C ABI `asr_engine_reset_diarization`）。
- **話者の番号**: 結果には会議の終わりの振り直し（`speaker_relabel` final）を当て、文字を持つ話者だけを
  出てきた順に spk_0, spk_1, … と詰めて付ける（エンジン内部の番号は、統合・取り消しで欠けが出ても詰め直さない。
  同じ番号は再利用しない）。処理中の表示も出てきた順に番号を振る。
- **操作**（ブラウザ版・ウィンドウ版のボタン、コンソール版のキー）:
  | 操作 | ボタン / キー | 結果 |
  |---|---|---|
  | 一時停止 / 再開 | 「一時停止」「再開」 / `p` | 音声の送り込みを止める・続きから |
  | 停止 | 「停止」 / `s` | ここまで処理した部分の結果を残して終える（「途中で停止しました（x / y 秒を処理）」） |
  | キャンセル | 「キャンセル」 / `c` | 結果を残さずに取り消す（話者もリセット） |

  一時停止は送り込みを止める操作で、すでに送った音声の確定（非同期確定）は続けて出る。
  Web API: `POST /api/file/pause` / `resume` / `stop` / `cancel`。状態は `/api/state` の `file.paused`・
  `position_seconds` / `duration_seconds`・`state`（running / done / failed / cancelled）、結果の `stopped`。

## Capture note

WASAPI shared 16 kHz mono is preferred for mic capture (Phase 1 ships file/PCM push; mic demo follows with PortAudio/WASAPI).
