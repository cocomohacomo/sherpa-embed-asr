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

### Context correction with LFM2.5 (legacy opt-in: llama.cpp in-process)

The context correction is on by default and needs no llama.cpp: the character
n-gram and a session keyword graph do the scoring ([LIGHT_CORRECTION.md](LIGHT_CORRECTION.md)).
External LLMs use **LLM-Context** only ([LLM_INTERFACE.md](LLM_INTERFACE.md)).
In-process LFM / llm-jp scoring is a legacy opt-in (`correction_lm=lfm` /
`llm`, [LFM_CORRECTION.md](LFM_CORRECTION.md)) and is **off** unless you pass
both `-DSHERPA_EMBED_ASR_WITH_LLAMA=ON` and `LLAMA_CPP_ROOT`:

```bash
cmake -S . -B build -DSHERPA_ONNX_ROOT="$SHERPA_ROOT" \
  -DSHERPA_EMBED_ASR_WITH_LLAMA=ON -DLLAMA_CPP_ROOT=/path/to/llama.cpp
# LLAMA_CPP_ROOT/include/llama.h (+ ggml headers) and LLAMA_CPP_ROOT/lib/libllama.so | llama.lib
python scripts/prune_lfm_vocab.py models/lfm/LFM2.5-230M-Q8_0.gguf models/lfm/LFM2.5-230M-ja-Q8_0.gguf
```
`pack_distro.sh --with-llm` / `pack_distro.ps1 -WithLlm` sets the same flags.

正文化 (on by default) needs only the kana-kanji table — its scorer is the character n-gram in
`configs/seibunka_ngram.bin` (no llama.cpp, docs/SEIBUNKA_TINY.md). The table is built once from the
open-source Mozc dictionary (license text is written next to it as NOTICE — ship both):

```bash
python scripts/build_kana_kanji_dict.py --mozc <mozc/src/data/dictionary_oss> --out models/seibunka/kana_kanji.tsv
```

`python scripts/fetch_text_assets.py` does both steps (download + prune the GGUF, download Mozc +
build the table, fetch the LFM license) and skips what is already present.

Header and library must be the same llama.cpp version. Ship `llama` / `ggml*` shared libraries next to
`sherpa_embed_asr`. Without `LLAMA_CPP_ROOT` the build is unchanged and the option reports
`correction_unavailable` in the init warnings.

## Python harness

```bash
./scripts/fetch_models.sh
python -m pip install -e ./python
python -m sherpa_embed_asr.harness testdata/fixtures/sample_16k.wav \
  --config configs/asr_default.json --provider cpu
```

## 配布セット（スタンドアロン）

```bash
SHERPA_ONNX_ROOT=<sherpa-onnx> LLAMA_CPP_ROOT=<llama.cpp> ./scripts/pack_distro.sh
# → dist/sherpa-embed-asr/ と dist/sherpa-embed-asr-<ver>-linux-<arch>.tar.gz
```

- ライブラリ・CLI・C# バインディングに加え、**モデル一式**（ASR・VAD・話者分離・LFM2.5-230M-ja・かな漢字表）を
  集めて同梱する。足りないモデルは `scripts/fetch_models.sh` / `scripts/fetch_text_assets.py` で取得する。
- llama.cpp / ggml の共有ライブラリは `lib/` に置く（`$ORIGIN` で解決）。`LLAMA_CPP_ROOT` が無いと文脈補正（LFM）の無い配布物になる
  （正文化は文字 n-gram で動く。未指定で `.cache/llama_sdk` があればそれを使う）。
- **`runtime/python/`** に再配置可能な CPython 3.11（python-build-standalone）とベンチマークの依存を入れる。
  展開して `./asr-bench.sh` でブラウザ版が起動する（システムの Python は不要）。`asr-bench-console.sh` はコンソール版。
- 同梱の認識モデルのエンコーダは、同梱する onnxruntime で 1 回だけ最適化したものに置き換える（`bin/asr_optimize_model`。
  出力は同じでエンジンの起動が約 3 割短い。docs/DOWNSIZING.md §5）。失敗したら元のまま（警告）。
- 最後に `benchmark/smoke_engine.py --expect-seibunka` で、展開した配布物が C++ エンジンで認識し、正文化が動くことを確かめる。
- 検査: OpenSSL のヘッダが無いと止まる（声紋 DB を暗号化して保存できないため。`PACK_ALLOW_NO_CRYPTO=1` で警告にする）。
  `lib/` と `bin/` のすべてで共有ライブラリが解決できること（`ldd` に not found が無いこと）を確かめる。
  実行時に OS から使うのは glibc / libstdc++ と OpenSSL 3 の `libcrypto.so.3`（Ubuntu 22.04 以降・Debian 12 以降・RHEL 9 以降に標準）。
- オプション: `--no-models`、`--no-runtime`（システムの python3 を使う）、`--no-fetch`（取得しない）、`--with-lfm`、`--out DIR`。
  オフラインのビルドは `PACK_CMAKE_ARGS="-DFETCHCONTENT_SOURCE_DIR_KISSFFT=… -DFETCHCONTENT_SOURCE_DIR_KALDI_NATIVE_FBANK=… -DFETCHCONTENT_SOURCE_DIR_EIGEN=…"`。

Windows: `scripts/windows/pack_distro.ps1`（埋め込み CPython ＋ `.cmd` ランチャー、同じモデル一式、エンコーダの事前最適化。
LFM を入れるときだけ `-WithLfm -LlamaCppRoot <llama.cpp>`）。Linux からのクロス（`scripts/pack_distro_windows_cross.sh`）は
埋め込み CPython とエンコーダの事前最適化を含まない（Windows の実行ファイルを動かせないため）。
