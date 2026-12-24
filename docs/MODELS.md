# モデルの換装

エンジンが読むモデルと、その差し替え方。ASR モデルの扱いは `src/asr_model.{hpp,cpp}` の 1 か所にまとまっている
（ファイルの探し方・認識器の作り方・1 回のデコード）。主モデル・聞き直し用・ほかの言語（`asr_languages`）は同じ関数を使う。
各モデルのライセンスと、差し替えたモデルを配布するときに確認すること: [MODEL_LICENSES.md](MODEL_LICENSES.md)。

## ASR（sherpa-onnx のオフライン transducer = Zipformer）

| 何を変えるか | 設定 | 
|---|---|
| モデル一式 | `asr.model_dir`（C: `AsrConfig.model_dir`）にフォルダを指定する |
| 個別のファイル | `asr.encoder` / `asr.decoder` / `asr.joiner` / `asr.tokens`（フォルダ内の名前、または絶対パス） |
| ほかの言語 | `asr_languages=en:<フォルダ>,ko:<フォルダ>`（[MULTILINGUAL.md](MULTILINGUAL.md)） |

ファイルの決め方（C++ `FindTransducer`、Python `find_model_part` で同じ規則）:

1. 指定の名前（既定は ReazonSpeech の `encoder-epoch-99-avg-1.int8.onnx` など）がフォルダにあればそれを使う。
2. 無ければ、フォルダの `encoder*.onnx` / `decoder*.onnx` / `joiner*.onnx` を使う（`.int8.`・`.q8.` を優先、同じ優先度なら名前順）。
   `tokens.txt` は同じフォルダ。

なので、別の sherpa-onnx Zipformer（ファイル名が違ってもよい）は **`model_dir` を変えるだけ**で動く。
`model_dir` は設定 JSON（`asr.model_dir`）か `AsrConfig` の項目で、`--options` のキーではない（書いても無視され、警告が出る）。
指定の名前が見つからずにフォルダのファイルを使ったときは、初期化の警告に `asr_model_file: <指定> not found, using <使ったファイル>` が出る。
4 つのどれかが無ければ初期化が失敗し、エラーに足りない部分（`encoder decoder` など）が出る。

**製品の既定モデルを換えるとき**は `python/sherpa_embed_asr/config_schema.json` の `model_dir` / `encoder` / `decoder` / `joiner` /
`tokens` の既定値を書き換える。コード・テスト・取得／パックのスクリプト・CI はここから読む（Python は `install_root.asr_model_dir`、
シェルは `scripts/default_model.py`、PowerShell は `scripts/windows/default_model.ps1`）。ほかに手で直すのは、
sherpa-onnx の `asr-models` リリースに無いモデルの取得元（`fetch_models.sh` / `.ps1`）、ライセンス表記、文書。

前提（変えるならコードの 1 か所）:

- 16 kHz、80 次元 fbank（`kAsrSampleRate` / `kAsrFeatureDim`）。sherpa-onnx の Zipformer はこれ。
- transducer（encoder / decoder / joiner）。CTC や Paraformer など別の種類は `CreateRecognizer` に分岐を足す。
- 確定の認識はビームサーチ（`asr_beam_search`）、greedy のときだけ `asr_blank_penalty` が効く（[COVERAGE.md](COVERAGE.md) §12）。

日本語以外のモデルを主モデルにするときは `language` も合わせる（日本語向けの後処理 — 正文化・句読点モデル・数字 — は
`language=ja` のときだけ動く）。

## 日本語モデルの比較（2026-12-24、換装は見送り）

`model-compare.yml` で、放送（ReazonSpeech）・読み上げ（JSUT）・演技（JVNV）を、そのまま・背景の話し声・雑音の 9 組で測った（seed 3）。

**認識器だけ**（正解の発話区間で 1 本ずつ、greedy、2,067 本）。CER と、今のモデルを 1 とした処理時間:

| モデル | 放送 | 読み上げ | 演技 | 処理時間 | ライセンス |
|---|---|---|---|---|---|
| ReazonSpeech k2-v2（既定） | **9.77** | 8.42 | 9.51 | 1 | Apache-2.0 |
| [Kanaria v1.0](https://huggingface.co/Parakeet-Inc/kanaria) | 18.66 | 7.79 | **8.56** | 1.2〜1.3 | Apache-2.0 |
| [Haas-ja v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0)（int8、コードの追加が要る） | 11.38 | **7.28** | 9.02 | 2.5〜3.2 | Apache-2.0 |
| Parakeet TDT-CTC 0.6B ja（int8、CTC、コードの追加が要る） | 10.80 | 7.67 | 11.84 | 0.9〜2.2 | CC-BY-4.0 |

**エンジン全体**（VAD・聞き直し・後処理込み、既定のビーム）。CER（挿入）:

| | 既定 | Kanaria |
|---|---|---|
| 放送 / 話し声 / 雑音 | **14.88**（11.72）/ **19.28**（10.58）/ **19.21**（7.95） | 17.58（12.65）/ 22.95（14.23）/ 22.70（10.79） |
| 読み上げ / 話し声 / 雑音 | 7.72（1.61）/ 10.30（2.48）/ 10.52（1.51） | **6.53**（0.87）/ 10.35（3.32）/ **9.31**（1.16） |
| 演技 / 話し声 / 雑音 | 12.11（8.50）/ **14.79**（10.47）/ 14.72（5.28） | **6.21**（4.13）/ 18.82（14.93）/ **12.84**（4.57） |
| そのまま / 話し声 / 雑音 の合計 | 12.17 / **15.51** / **15.51** | **10.83** / 18.45 / 15.94 |
| 全体 | **14.40** | 15.07 |
| 最大メモリ（途中経過・話者分離つき） | 約 540 MB | 約 700〜730 MB |

- Kanaria は静かな読み上げ・演技では良いが、周りに話し声があると挿入が増え、放送では置換も増える。全体では既定に届かないので換装しない。
- 静かな場所で 1 人が話す用途なら、設定で Kanaria を選べる: `encoder.q8.onnx`・`decoder.onnx`・`joiner.onnx`・`tokens.txt` を
  1 つのフォルダに置き、`asr.model_dir` に指定する（コードの変更は不要、動作は確認済み）。
- 後処理のしきい値は既定のモデルで選んだもの。放送の成績は、同じ系列のデータで学習した既定のモデルに有利。実際の会議では測っていない。

## そのほかのモデル

| モデル | 設定（既定） | 備考 |
|---|---|---|
| VAD | `vad_model_path`（`models/silero_vad.int8.onnx`） | Silero VAD（sherpa-onnx の形式） |
| 話者の埋め込み | `diarization.embedding_model`、分割版は `diarization.trunk_model` / `head_model` | 3D-Speaker CAM++。分割版が無ければ分割前を使う |
| 句読点 | `punct_model` / `punct_nn_model` | 無ければ規則で句読点を付ける（警告 `punct_model_missing`） |
| 正文化 | `seibunka.dict`（かな漢字表）、`seibunka.lm`（文字 n-gram）、`seibunka.ranker` | 表が無ければ正文化は止まる（[SEIBUNKA.md](SEIBUNKA.md)） |

パスはすべて UTF-8。相対パスはインストールのルート（`root`）から解決する。
