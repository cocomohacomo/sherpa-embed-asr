# モデル・データファイルのライセンス

本ライブラリ（コード）は MIT ですが、読み込むモデルとデータファイルはそれぞれ別のライセンスです。
配布物に含める際の条件は下表のとおりです。ライセンス本文・表記は `licenses/` にあり、配布パッケージ
（`scripts/pack_distro.sh`）は `licenses/` をそのまま同梱します。一覧（英語）は
`licenses/THIRD_PARTY_NOTICES.md`。

確認日: 2026-11-26（3D-Speaker の issue 回答も同日確認）。根拠の欄は、実際に確認した一次情報（モデルファイル内のメタデータ、配布元の
モデルカード、LICENSE ファイル）です。

## 1. 既定で読み込み、配布パッケージに入るもの

| ファイル | 用途 | 元のモデル / 配布元 | ライセンス | 根拠 | 同梱する表記 |
|---|---|---|---|---|---|
| `models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/`（encoder / joiner int8、decoder fp32、tokens.txt） | 音声認識 | ReazonSpeech `reazon-research/reazonspeech-k2-v2`（Reazon Holdings）を k2-fsa が sherpa-onnx 形式で配布 | **Apache-2.0** | HF モデルカード `license: apache-2.0`、同梱 README の License 節 | `Apache-2.0.txt`、モデル同梱の `README.md` |
| `models/silero_vad.int8.onnx` | 音声区間検出 | Silero VAD v4（Silero Team）。k2-fsa が 16 kHz 分岐のみ ONNX 化・INT8 量子化 | **MIT**（© 2020-present Silero Team） | ONNX メタデータ `license` / `comment`、上流 LICENSE | `silero_vad.LICENSE.txt` |
| `models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 重なり発話・相づち検出 | pyannote `segmentation-3.0`（CNRS）。k2-fsa が ONNX 化 | **MIT**（© 2022 CNRS） | HF モデルカード `license: mit`、モデル同梱 `LICENSE`、ONNX メタデータ | `pyannote_segmentation3.LICENSE.txt`、モデル同梱 `LICENSE` |
| `models/campplus_split/campplus_{trunk,head}.onnx`（無い場合は `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`） | 話者埋め込み（話者分離・声紋） | 3D-Speaker CAM++ `iic/speech_campplus_sv_zh-cn_16k-common`（Alibaba / ModelScope）。k2-fsa が ONNX 化。trunk / head は本リポジトリの `scripts/split_campplus_trunk.py` で統計プーリング位置で 2 分割した**改変物** | **Apache-2.0** | 3D-Speaker リポジトリ LICENSE（Apache-2.0）、メンテナ回答（下記「3D-Speaker のモデル重み」）、ONNX メタデータの出典 URL | `3dspeaker.NOTICE.txt`、`Apache-2.0.txt` |
| `models/seibunka/kana_kanji.tsv` | 正文化（かな→漢字候補） | Google Mozc の OSS 辞書（`src/data/dictionary_oss`）。語彙は IPAdic 2.7.0 + 沖縄辞書。本リポジトリで読み・表記の表に変換し、配布時に `prune_kana_kanji.py` で縮小 | **IPAdic ライセンス**（NAIST。著作権表示と無保証条項を残せば利用・改変・再配布可）+ 沖縄辞書は**パブリックドメイン** | Mozc `dictionary_oss/README.txt` | `mozc_dictionary_oss.NOTICE.txt`（= `models/seibunka/NOTICE`、pack が複製） |
| `configs/punct_ja_conv.bin`, `configs/punct_ja_gru.bin` | 句読点付与 | 本リポジトリで学習。学習テキスト: RealPersonaChat / JMultiWOZ / Multi-Relational Multi-Party Chat（名大 nu-dialogue、CC BY-SA 4.0）、日本語 Wikipedia（CC BY-SA 4.0）、Common Voice 文（CC0） | **CC BY-SA 4.0** | 学習元のライセンス（継承） | `punct_ja_conv.NOTICE.txt`、`seibunka_ngram.NOTICE.txt` |
| `configs/seibunka_ngram.bin`, `configs/seibunka_keep.tsv`, `configs/seibunka_ranker.bin` | 正文化のスコア・候補順位付け | 本リポジトリで学習（上と同じ CC BY-SA 4.0 の対話・Wikipedia テキスト） | **CC BY-SA 4.0** | 同上 | `seibunka_ngram.NOTICE.txt` |
| `configs/punct_ja_cv.tsv` | 句読点付与（CC0 だけで済ませたい場合の代替） | Common Voice 8.0 日本語文から集計 | **CC0 1.0** | Common Voice の文は CC0 | `punct_ja_cv.NOTICE.txt` |

## 2. 設定で選んだときだけ使うもの（既定の配布物には入らない）

| ファイル | 使う設定 | ライセンス | 備考 |
|---|---|---|---|
| `models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | `configs/asr_diarization_accurate.json` | **Apache-2.0**（3D-Speaker） | `ASR_FETCH_EMBEDDING=1` と `ASR_EMB_URL` で取得。根拠は CAM++ と同じ |
| `models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.int8.onnx` | `embedding_model` で指定 | **Apache-2.0** | `scripts/quantize_campplus_int8.py` で作る改変物（INT8 量子化） |
| Zipformer の fp32 encoder / joiner | `configs/asr_int8_fp32.json` など | **Apache-2.0** | 上の ReazonSpeech と同じモデル |

## 3. 研究・評価用で、ライブラリは読み込まず配布もしないもの

`models/` にあっても、ライブラリ・配布パッケージとは無関係です（`.gitignore` 済み、pack も複製しない）。

- `models/whisper/`（Whisper / kotoba-whisper）: 比較評価用。
- `models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/`: 雑音耐性の検証用。同梱 LICENSE は
  FunASR のモデルライセンス（独自条件）を参照しており、**再配布する場合は別途確認が必要**。
- `models/denoise/`（DPDFNet / GTCRN）: 雑音除去の検証用。
- 評価コーパス・音声（`.cache/`、`testdata/` のうち本リポジトリ作成以外のもの）。

## 4. 配布時に守ること

1. **Apache-2.0**（Zipformer、CAM++、ERes2NetV2）: ライセンス本文（`Apache-2.0.txt`）と NOTICE を
   同梱する。CAM++ の trunk / head 分割と INT8 量子化は改変物なので、改変した旨を
   `3dspeaker.NOTICE.txt` に記載済み（Apache-2.0 第 4 条 (b)）。
2. **MIT**（Silero VAD、pyannote segmentation-3.0）: 著作権表示と許諾文を同梱する。
3. **IPAdic / Mozc 辞書**: NAIST の著作権表示と無保証条項（NOTICE 全文）を同梱する。
4. **CC BY-SA 4.0**（句読点・正文化モデル）: クレジット（学習元）、ライセンス名と URL、変更点を表示する
   （各 NOTICE に記載済み）。これらのファイルを改変して配布する場合も CC BY-SA 4.0 で提供する。
   ライブラリのコード（MIT）や、利用者のアプリ・出力テキストにはこの条件は及ばない。
   CC BY-SA を避けたい場合は `punct_model=configs/punct_ja_cv.tsv`（CC0）に切り替え、正文化を無効にして
   `seibunka_*` を同梱しない構成にできる。
   CC BY-SA を含まないテキストで学習し直す検討と結果は [PERMISSIVE_TEXT_MODELS.md](PERMISSIVE_TEXT_MODELS.md)（既定は変えていない）。
5. **学習データについての注意**: ReazonSpeech コーパス自体は CDLA-Sharing-1.0 で「著作権法 30 条の 4 の
   目的に限る」条件付きだが、本ライブラリが配布するのはコーパスではなく Apache-2.0 で公開された学習済み
   モデルのみ。コーパスは同梱しない。

## 3D-Speaker のモデル重み（CAM++ / ERes2NetV2）

3D-Speaker の README は「プロジェクトは Apache-2.0」としか書いておらず、モデル重みのライセンスは
明記していない。重みについては、リポジトリの Collaborator（yfchenlucky）が issue で次のように回答している。

- [modelscope/3D-Speaker#19](https://github.com/modelscope/3D-Speaker/issues/19)（2023-08-15）:
  「github代码以及modelscope开源模型满足Apache-2.0协议。语音语料库不可商用，可用于学术交流。」
  （GitHub のコードと ModelScope で公開しているモデルは Apache-2.0。音声コーパスは商用不可で、学術目的のみ。）
- [modelscope/3D-Speaker#268](https://github.com/modelscope/3D-Speaker/issues/268)（2026-10-19）:
  チェックポイントの重みは Apache-2.0（モデルカードとリポジトリに記載のとおり）。ONNX への変換、
  公開・商用での配布、アプリでの初回ダウンロードとキャッシュは Apache-2.0 の範囲で許される。
  Apache-2.0 第 4 条に従い、ライセンス本文の同梱と「Derived from / based on 3D-Speaker by ModelScope,
  licensed under Apache-2.0」のような帰属表示を求めている。推奨モデルとして
  `speech_eres2netv2_sv_zh-cn_16k-common`、`speech_campplus_sv_zh-cn_16k-common` を挙げている。

本ライブラリが使う CAM++ / ERes2NetV2 はどちらも ModelScope 公開モデルなので Apache-2.0。
帰属表示は `licenses/3dspeaker.NOTICE.txt` に入れている。

注意:
- Apache-2.0 なのはモデルだけで、**3D-Speaker の音声コーパス（3D-Speaker dataset）は商用不可**（#19）。
  本ライブラリはコーパスを使わず、同梱もしない。
- #268 の回答は個別の変換済み ONNX（sherpa-onnx 配布物）のハッシュまでは確認していない。
  sherpa-onnx の配布ページは「各モデルのライセンスは元リポジトリを参照」としている。
- ModelScope のモデルカード本体（`modelscope.cn`）はこの作業環境から取得できず、直接は読めていない。
