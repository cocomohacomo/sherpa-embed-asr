# Build guide — sherpa-embed-asr

## Product vs harness

| Layer | Role |
|-------|------|
| C++ + C ABI (`include/sherpa_embed_asr/asr_c_api.h`) | **Product** embed API |
| C# (`csharp/SherpaEmbedAsr` + `AsrDemo`) | Windows DX consumer (Phase 5) |
| Python (`python/sherpa_embed_asr`) | RTF / CER / suite 比較のみ |
| `benchmark/` | 配布セット同梱ベンチアプリ |

## Native (Linux / Windows)

```bash
# Prerequisite: sherpa-onnx C API installed, or set SHERPA_ONNX_ROOT
# Linux: OpenSSL headers for the encrypted voiceprint store (Debian / Ubuntu: apt install libssl-dev);
# Windows uses CNG / DPAPI (no extra package). docs/VOICEPRINT_ENCRYPTION.md
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
./build/asr_demo_file /path/to/16k_mono.wav --provider cpu
```

Without sherpa-onnx, CMake still builds an ABI shell; `asr_engine_create` returns errors directing you to install sherpa or use the Python harness.

### OpenVINO

OpenVINO is not on the product path. `provider` must be `cpu`. A value such as
`openvino:<config>` fails engine init. The `AsrConfig` fields stay so existing
hosts keep the same struct layout. Spike notes remain in
[PHASE6_OPENVINO_EP.md](PHASE6_OPENVINO_EP.md).

Target laptop: Intel i5-10310U / UHD / ~3.8 GB — keep `num_threads_asr` at 1–2.
Use `configs/asr_low_mem.json` / `asr_config_init_low_mem` / C# `--low-mem` for the
1-thread profile (see [PHASE5_CSHARP_LOW_MEM.md](PHASE5_CSHARP_LOW_MEM.md)).

### C# (Windows)

```powershell
dotnet build csharp/SherpaEmbedAsr.sln -c Release
dotnet run --project csharp/AsrDemo -c Release -- `
  .\testdata\fixtures\sample_16k.wav --provider cpu --low-mem
```

Native `sherpa_embed_asr.dll` must be discoverable (same folder as the exe or PATH).

### Proxy / offline builds (CAM++ trunk dependencies)

With sherpa-onnx found, CMake fetches `kaldi-native-fbank` (git) and it fetches `kissfft` as a GitHub
**archive** — proxies that allow git but not archive downloads (403) fail there. Point CMake at local
checkouts instead (standard `FETCHCONTENT_SOURCE_DIR_<NAME>`):

```bash
git clone https://github.com/mborgerding/kissfft.git /src/kissfft
git -C /src/kissfft checkout febd4caeed32e33ad8b2e0bb5ea77542c40f18ec
cmake -S . -B build -DSHERPA_ONNX_ROOT="$SHERPA_ROOT" -DFETCHCONTENT_SOURCE_DIR_KISSFFT=/src/kissfft
```

`-DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_FBANK=<dir>` (tag v1.23.0) makes the build fully offline.

### Text stages (正文化 / context correction)

Both are on by default and need no LLM: the character n-gram in `configs/seibunka_ngram.bin` and a
session keyword graph do the scoring ([LIGHT_CORRECTION.md](LIGHT_CORRECTION.md),
[SEIBUNKA_TINY.md](SEIBUNKA_TINY.md)). There is no llama.cpp in the build any more: external LLMs
read **LLM-Context** ([LLM_INTERFACE.md](LLM_INTERFACE.md)). 正文化 needs the kana-kanji table besides,
built once from the open-source Mozc dictionary (license text is written next to it as NOTICE — ship both):

```bash
python scripts/fetch_text_assets.py      # download Mozc + build models/seibunka/kana_kanji.tsv (skips it when present)
# or, from a local copy:
python scripts/build_kana_kanji_dict.py --mozc <mozc/src/data/dictionary_oss> --out models/seibunka/kana_kanji.tsv
```

## Python harness

```bash
./scripts/fetch_models.sh
python -m pip install -e ./python
python -m sherpa_embed_asr.harness testdata/fixtures/sample_16k.wav \
  --config configs/asr_default.json --provider cpu
```

## 種類ごとのビルド方法（lib / Python / bench）

3 種類とも**同じ C++ エンジン**（`sherpa_embed_asr` の共有ライブラリ）を使い、上に何を載せるかだけが違う。
共通の前提: sherpa-onnx の C API（`SHERPA_ONNX_ROOT`）、CMake 3.20 以上、C++17 コンパイラ（Windows は Visual Studio 2022）、
Linux は OpenSSL のヘッダ（`libssl-dev`）。モデルと正文化の表は先に取得する:

```bash
./scripts/fetch_models.sh                 # Windows: .\scripts\windows\fetch_models.ps1
python scripts/fetch_text_assets.py       # models/seibunka/kana_kanji.tsv（正文化・同音異義）
```

### lib（最小ライブラリ版: C / C++ / C# から組み込む）

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DSHERPA_ONNX_ROOT=<sherpa-onnx>
cmake --build build --parallel
ctest --test-dir build                    # 単体テスト
cmake --install build --prefix <出力先>    # lib/（libsherpa_embed_asr.so、CMake / pkg-config）、bin/（CLI）、include/、examples/
./build/asr_events_jsonl testdata/fixtures/ja_meeting_synth_16k.wav --options "emit_partials=0"   # 確定が出れば OK
```

Windows（開発者用 PowerShell）:

```powershell
cmake -S . -B build -A x64 -DSHERPA_ONNX_ROOT=<sherpa-onnx>
cmake --build build --config Release --parallel
cmake --install build --config Release --prefix <出力先>   # bin\sherpa_embed_asr.dll ほか
dotnet build csharp/SherpaEmbedAsr.sln -c Release          # C# から使うとき
```

Linux のライブラリが外に出す記号は C ABI（`asr_*`）だけ（`cmake/sherpa_embed_asr.map`、Windows の DLL と同じ）。C++ の内部を呼ぶ
開発用ツール（`asr_parity_tool`・`punct_loglinear_tool` など、インストールしない）はエンジンのオブジェクト（`sherpa_embed_asr_core`）を直接リンクする。
sherpa-onnx・onnxruntime の共有ライブラリとモデルは `cmake --install` では集めない（実行時に見つかる場所に置く。まとめて集めるのが `pack_distro --flavor lib`）。
アプリは C ABI（`include/sherpa_embed_asr/asr_c_api.h`、`find_package(sherpa_embed_asr)` または pkg-config）を呼ぶ。モデルの場所は `models/` を含むフォルダを root として渡す
（`examples/c/`、`csharp/AsrDemo`）。

### Python 版（自分の Python から使う）

lib を上のとおりビルドしてから、Python パッケージを入れる。Python パッケージは C++ エンジンを ctypes で読む（Python 3.10 以上）。

```bash
python -m pip install -e ./python               # 開発用（ソースのまま）。配る wheel は: python -m pip wheel --no-deps ./python -w dist/
export SHERPA_EMBED_ASR_LIB=$PWD/build/libsherpa_embed_asr.so   # 見つからないときだけ（Windows: $env:SHERPA_EMBED_ASR_LIB = "build\Release\sherpa_embed_asr.dll"）
python benchmark/smoke_engine.py --root . --engine native --expect-seibunka   # "ok": true で OK（配布物では scripts/smoke_engine.py）
```

ライブラリは `SHERPA_EMBED_ASR_LIB`、次に root の `bin/`・`lib/`・`build/`・`build/Release/`・`build-dist/Release/` の順に探す。依存 DLL のフォルダは
`SHERPA_EMBED_ASR_DLL_DIRS` / `SHERPA_ONNX_ROOT` から足す。使い方は `sherpa_embed_asr.native_engine.NativeStreamingAsr`（[README](../README.md)）。

### bench（ベンチアプリ: ブラウザ版の文字起こし・計測）

Python 版にベンチアプリの依存を足して起動する。

```bash
python -m pip install -r benchmark/requirements-dist.txt   # numpy・sounddevice（音声ファイルは C++ ライブラリが読む）
./benchmark/launchers/asr-bench.sh                          # ブラウザ版（127.0.0.1）。コンソール版は asr-bench-console.sh
```

Windows: `pip install -r benchmark\requirements-dist.txt` のあと `benchmark\launchers\asr-bench-web.cmd`。
起動オプションは [benchmark/README.md](../benchmark/README.md)。

### 配布物にする（3 種類とも 1 コマンド）

上の手順をまとめて行い、モデル・ライセンスを集め、動作確認（smoke）までするのが `pack_distro`（次節）。

| 種類 | Linux | Windows |
|---|---|---|
| lib | `./scripts/pack_distro.sh --flavor lib` | `.\scripts\windows\pack_distro.ps1 -Flavor lib` |
| Python 版 | `./scripts/pack_distro.sh --flavor python` | `.\scripts\windows\pack_distro.ps1 -Flavor python` |
| bench（既定） | `./scripts/pack_distro.sh` | `.\scripts\windows\pack_distro.ps1` |

ビルドは `build-dist/`（開発用の `build/` とは別）で行う。Windows の python 版は wheel の作成と smoke に `$env:ASR_PYTHON` の Python を使う。

## 配布セット（スタンドアロン、3 種類）

```bash
SHERPA_ONNX_ROOT=<sherpa-onnx> ./scripts/pack_distro.sh [--flavor bench|python|lib]
# bench（既定）→ dist/sherpa-embed-asr/        と dist/sherpa-embed-asr-<ver>-linux-<arch>.tar.gz
# python      → dist/sherpa-embed-asr-python/ と dist/sherpa-embed-asr-python-<ver>-linux-<arch>.tar.gz
# lib         → dist/sherpa-embed-asr-lib/    と dist/sherpa-embed-asr-lib-<ver>-linux-<arch>.tar.gz
```

| 種類 | 中身 | 向いている使い方 |
|---|---|---|
| `lib`（最小ライブラリ版） | `lib/`（ライブラリ・同梱の sherpa-onnx / onnxruntime）、`bin/`（CLI）、`include/`、`csharp/`、`examples/c/`、モデル、`configs/`、ライセンス | C / C++ / C# のアプリに組み込む。Python は入らない |
| `python`（Python 版） | `lib` ＋ `python/`（`sherpa_embed_asr` のソースと wheel）、`scripts/smoke_engine.py`・`eval_user_recordings.py` | 手元の Python から使う（`pip install python/*.whl`） |
| `bench`（ベンチアプリ同梱版） | `python` ＋ `benchmark/`、`runtime/python/`（再配置可能な CPython と依存）、`asr-bench*.sh` | 展開してすぐブラウザ版を試す |

- どの種類にも**モデル一式**（ASR・VAD・話者分離・かな漢字表）を集めて同梱する（`--no-models` で外す）。足りないモデルは
  `scripts/fetch_models.sh` / `scripts/fetch_text_assets.py` で取得する。LLM は入らない（外部 LLM は `llm_context`）。
- **`runtime/python/`** に再配置可能な CPython 3.11（python-build-standalone）とベンチマークの依存を入れる。
  展開して `./asr-bench.sh` でブラウザ版が起動する（システムの Python は不要）。`asr-bench-console.sh` はコンソール版。
  numpy は BLAS なしでソースからビルドする（manylinux の wheel が同梱する libgfortran / libquadmath を避けるため。
  C/C++ コンパイラが要り数分かかる）。Berkeley DB を含む `_dbm` は削除し、ランタイムのライセンス文
  （`scripts/licenses/python-build-standalone/`）を `licenses/python-runtime/` に入れる。ランタイムの版を上げるときは両方を一緒に替える
  （`check_licenses.py` が食い違いを止める）。
- 同梱の認識モデルのエンコーダは、同梱する onnxruntime で 1 回だけ最適化したものに置き換える（`bin/asr_optimize_model`。
  出力は同じでエンジンの起動が約 3 割短い。docs/DOWNSIZING.md §5）。失敗したら元のまま（警告）。
- 最後に、配布物が C++ エンジンで認識することを確かめる: `bench` / `python` は `scripts/smoke_engine.py --expect-seibunka`
  （配布物の `python/` を先に読む）、`lib` は `bin/asr_events_jsonl` で同梱の WAV から確定が出ること。
- 検査: OpenSSL のヘッダが無いと止まる（声紋 DB を暗号化して保存できないため。`PACK_ALLOW_NO_CRYPTO=1` で警告にする）。
  `lib/` と `bin/` のすべてで共有ライブラリが解決できること（`ldd` に not found が無いこと）を確かめる。
  実行時に OS から使うのは glibc / libstdc++ と OpenSSL 3 の `libcrypto.so.3`（Ubuntu 22.04 以降・Debian 12 以降・RHEL 9 以降に標準）。
  最後に `scripts/check_distro_licenses.py` が配布物の中身を調べ、通知だけで再配布できない部品（espeak-ng・Berkeley DB・
  libgfortran / libquadmath・FFmpeg・libsndfile・PortAudio ASIO・llama.cpp / LFM・CC BY-NC のサンプル）があれば止める。
- オプション: `--flavor bench|python|lib`、`--no-models`、`--no-runtime`（bench でシステムの python3 を使う）、`--no-fetch`（取得しない）、`--out DIR`。
  オフラインのビルドは `PACK_CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_KISSFFT=… -DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_FBANK=… -DFETCHCONTENT_SOURCE_DIR_EIGEN=…"`。

Windows: `scripts/windows/pack_distro.ps1 [-Flavor bench|python|lib]`（bench は埋め込み CPython ＋ `.cmd` ランチャー。
同じモデル一式、エンコーダの事前最適化。zip の名前は Linux と同じ規則）。Linux からのクロス（`scripts/pack_distro_windows_cross.sh`）は
埋め込み CPython とエンコーダの事前最適化を含まない（Windows の実行ファイルを動かせないため）。
sherpa-onnx は TTS なしの版を使う（1.x の標準版は espeak-ng（GPL-3.0）を静的に含む。クロスは `-no-tts` のアーカイブを取得する。
`pack_distro.ps1` の `-SherpaOnnxRoot` も `-no-tts` 版か `-DSHERPA_ONNX_ENABLE_TTS=OFF` のビルド。CI で確かめているのは
`sherpa-onnx-v2.0.1-win-x64-shared-MD-Release-no-tts` と `sherpa-onnx-v1.12.23-win-x64-shared-no-tts`）。VC++ ランタイムの DLL は
Visual Studio の `VC\Redist\MSVC` から入れる（`scripts/windows/vc_redist.ps1`。System32 のものは再配布できない）。
入れられないパッケージ（Linux からのクロスなど）では、起動用 `.cmd` が VC++ ランタイムの有無を調べ、無ければ Microsoft の
インストーラ（`https://aka.ms/vs/17/release/vc_redist.x64.exe`）へ案内する。Python パッケージもライブラリを読めないときにそれを示す。
Windows の bench 版の numpy も BLAS なしでソースからビルドする（win_amd64 の wheel の OpenBLAS DLL は libgfortran のランタイムを
含むため）。ホストの Python 3.11（`C:\py311` か `ASR_PYTHON`）と Visual Studio の C++ ツールで 1 回だけビルドし、
`.cache\python-embed\wheelhouse-numpy-noblas` に置いて次回とオフラインのパックで使い回す。
