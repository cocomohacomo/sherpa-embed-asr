# 動作速度と配布サイズのダウンサイジング（2026-11-12、0.14.0）

配布物（Linux、`scripts/pack_distro.sh`）の中身を測り、精度を落とさずに減らせるものを減らした。
LFM（文脈補正・正文化の LLM 採点）は同梱しない（2026-11-13 に `--with-lfm` / `-WithLfm` も廃止。LFM Open License の商用条件のため）。

## 1. 実施したこと

| 変更 | 減った量 | 精度・速度への影響 |
|---|---|---|
| LFM2.5-230M と llama.cpp / ggml / libgomp を同梱しない | 184 MB ＋ 7 MB | 既定の正文化・軽量補正は n-gram ／ ランカーで動く（変化なし） |
| デコーダを int8 版に（`decoder-epoch-99-avg-1.int8.onnx`、既定を変更） | 12 MB → 3 MB | CER は**むしろ良い**: JVNV 150 で 12.25% → 11.70%、ReazonSpeech 60 で 21.25% → 20.73%（正文化なし）。RTF は同じ（0.033〜0.038） |
| CAM++ の分割版があれば、分割前の全体モデルは同梱しない | 27 MB | なし（C++ エンジンは分割版を使い、全体モデルは分割版が無いときの予備）。同梱物の検査は「どちらか」があれば OK |
| ベンチ用 Python から sherpa-onnx の wheel を外す | 42 MB | なし（C++ エンジンが sherpa-onnx の C API を同梱。wheel は Python 参照実装用）。ベンチの動作条件の表示も、C++ エンジンがあれば必須にしない |
| 使っていない `configs/asr_int8.json` を削除 | — | 既定が int8 デコーダになったため |

結果（Linux x86_64、ベンチ用 Python 込み）:

| | 0.14.0 前 | 0.14.0 |
|---|---|---|
| 展開後 | 792 MB | **511 MB** |
| tar.gz | 471 MB | **245 MB** |
| models/ | 415 MB | 197 MB |
| ベンチ用 Python（runtime/） | 269 MB | 227 MB |
| lib/ | 40 MB | 33 MB |

組み込みに必要なのは lib/ ＋ models/ ＋ configs/ で約 **240 MB**（話者分離なしなら約 205 MB）。ベンチアプリが要らなければ `--no-runtime`。

## 2. 次の候補（未実施。効果と注意）

### サイズ

| 候補 | 見込み | 注意・必要なこと |
|---|---|---|
| ベンチ用 Python から PyAV（M4A / AAC の読み込み）を外す、または選択式に | −103 MB | **2026-11-13 に実施**（ライセンス: FFmpeg は LGPL、ホイールに GPL の x264 / x265）。M4A / AAC は Windows の Media Foundation・macOS の afconvert で読む（`benchmark/audio_decoders.py`） |
| 認識モデルのエンコーダ（155 MB、全体の 8 割）を 4 bit 量子化（ONNX Runtime の MatMulNBits） | −50〜70 MB | CER の悪化を JVNV / ReazonSpeech / 会議で確かめる必要。ORT の版と CPU（AVX2 / VNNI）で速さが変わる |
| かな漢字表（`kana_kanji.tsv` 10.5 MB）を二進形式に | −6〜7 MB | 読み込み処理の変更。正文化の結果は変わらない形で |
| 配布を「ライブラリ」と「ベンチ」の 2 つに分ける | ライブラリのみ 約 110 MB（tar.gz） | パッケージの作り方と案内の変更 |

### 速さ・メモリ

| 候補 | 見込み | 注意 |
|---|---|---|
| 補正の聞き直し用の認識器と、会議中の用語追加・辞書用の認識器（どちらもビームサーチ）を 1 つにまとめる | 両方使うとき（辞書あり、または会議中に用語を追加）メモリ −約 250 MB | スレッド数（聞き直しは 1、認識は 2）・ビーム幅・用語の重みが違う。同じ認識器を ASR と聞き直しが同時に使うと CPU を取り合う。目標機で RTF を測ってから |
| 起動時間（目標機 18〜20 秒の大半はエンコーダ 155 MB の読み込みと最適化） | 4 bit 化で読み込みが短くなる。ORT の最適化済みモデルの保存は sherpa-onnx の C API に無い | 話者分離のモデルは既に並列に読む |
| 途中経過（partial）のデコード | `partial_max_duty` で上限あり。目標機で重いときは `partial_interval_sec` を延ばす | 表示の更新が遅くなる |

## 再現

- デコーダの比較: C++ エンジン（`NativeStreamingAsr`、正文化・補正なし、`configs/asr_default.json`）で、
  `cfg.decoder` だけを替えて JVNV 150 発話（`.cache/eval/jvnv`）と ReazonSpeech 60 発話（`.cache/reazon_ci`）を流し、
  `scripts/eval_noise_robustness.py` の `load_corpus` と `sherpa_embed_asr.cer` で CER を出した。
- 配布物:

```bash
SHERPA_ONNX_ROOT=<sherpa-onnx> ./scripts/pack_distro.sh             # LFM なし（既定）
SHERPA_ONNX_ROOT=<sherpa-onnx> ./scripts/pack_distro.sh --with-lfm  # LFM あり（+190 MB）
```
