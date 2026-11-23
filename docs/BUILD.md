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

### OpenVINO (opt-in; CPU is product default)

1. Default provider: **`cpu`** (`configs/asr_default.json`).
2. For OpenVINO EP: rebuild sherpa against Intel OV ORT NuGet, then opt in
   (`SHERPA_ONNX_OPENVINO=1`, `switch_sherpa_ort.ps1 -Mode OpenVino`).
   See [SHERPA_OPENVINO.md](SHERPA_OPENVINO.md) and
   [PHASE6_OPENVINO_EP.md](PHASE6_OPENVINO_EP.md).
3. Zipformer may need a **static-T encoder** to avoid dynamic-rank compile
   failures; provider string must keep the `openvino:config` suffix.
4. On init failure the harness falls back to `cpu` and sets `fell_back_to_cpu`.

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
- 同梱の認識モデルのエンコーダは、同梱する onnxruntime で 1 回だけ最適化したものに置き換える（`bin/asr_optimize_model`。
  出力は同じでエンジンの起動が約 3 割短い。docs/DOWNSIZING.md §5）。失敗したら元のまま（警告）。
- 最後に、配布物が C++ エンジンで認識することを確かめる: `bench` / `python` は `scripts/smoke_engine.py --expect-seibunka`
  （配布物の `python/` を先に読む）、`lib` は `bin/asr_events_jsonl` で同梱の WAV から確定が出ること。
- 検査: OpenSSL のヘッダが無いと止まる（声紋 DB を暗号化して保存できないため。`PACK_ALLOW_NO_CRYPTO=1` で警告にする）。
  `lib/` と `bin/` のすべてで共有ライブラリが解決できること（`ldd` に not found が無いこと）を確かめる。
  実行時に OS から使うのは glibc / libstdc++ と OpenSSL 3 の `libcrypto.so.3`（Ubuntu 22.04 以降・Debian 12 以降・RHEL 9 以降に標準）。
- オプション: `--flavor bench|python|lib`、`--no-models`、`--no-runtime`（bench でシステムの python3 を使う）、`--no-fetch`（取得しない）、`--out DIR`。
  オフラインのビルドは `PACK_CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_KISSFFT=… -DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_FBANK=… -DFETCHCONTENT_SOURCE_DIR_EIGEN=…"`。

Windows: `scripts/windows/pack_distro.ps1 [-Flavor bench|python|lib]`（bench は埋め込み CPython ＋ `.cmd` ランチャー。
同じモデル一式、エンコーダの事前最適化。zip の名前は Linux と同じ規則）。Linux からのクロス（`scripts/pack_distro_windows_cross.sh`）は
埋め込み CPython とエンコーダの事前最適化を含まない（Windows の実行ファイルを動かせないため）。
