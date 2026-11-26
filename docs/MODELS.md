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
2. 無ければ、フォルダの `encoder*.onnx` / `decoder*.onnx` / `joiner*.onnx` を使う（`.int8.` を優先、同じ優先度なら名前順）。
   `tokens.txt` は同じフォルダ。

なので、別の sherpa-onnx Zipformer（ファイル名が違ってもよい）は **`model_dir` を変えるだけ**で動く。
指定の名前が見つからずにフォルダのファイルを使ったときは、初期化の警告に `asr_model_file: <指定> not found, using <使ったファイル>` が出る。
4 つのどれかが無ければ初期化が失敗し、エラーに足りない部分（`encoder decoder` など）が出る。

前提（変えるならコードの 1 か所）:

- 16 kHz、80 次元 fbank（`kAsrSampleRate` / `kAsrFeatureDim`）。sherpa-onnx の Zipformer はこれ。
- transducer（encoder / decoder / joiner）。CTC や Paraformer など別の種類は `CreateRecognizer` に分岐を足す。
- 確定の認識はビームサーチ（`asr_beam_search`）、greedy のときだけ `asr_blank_penalty` が効く（[COVERAGE.md](COVERAGE.md) §12）。

日本語以外のモデルを主モデルにするときは `language` も合わせる（日本語向けの後処理 — 正文化・句読点モデル・数字 — は
`language=ja` のときだけ動く）。

## そのほかのモデル

| モデル | 設定（既定） | 備考 |
|---|---|---|
| VAD | `vad_model_path`（`models/silero_vad.int8.onnx`） | Silero VAD（sherpa-onnx の形式） |
| 話者の埋め込み | `diarization.embedding_model`、分割版は `diarization.trunk_model` / `head_model` | 3D-Speaker CAM++。分割版が無ければ分割前を使う |
| 句読点 | `punct_model` / `punct_nn_model` | 無ければ規則で句読点を付ける（警告 `punct_model_missing`） |
| 正文化 | `seibunka.dict`（かな漢字表）、`seibunka.lm`（文字 n-gram）、`seibunka.ranker` | 表が無ければ正文化は止まる（[SEIBUNKA.md](SEIBUNKA.md)） |

パスはすべて UTF-8。相対パスはインストールのルート（`root`）から解決する。
