# モデル・データファイルのライセンス

本ライブラリ（コード）は MIT ですが、読み込むモデルとデータファイルはそれぞれ別のライセンスです。
配布物に含める際の条件は下表のとおりです。ライセンス本文・表記は `licenses/` にあり、配布パッケージ
（`scripts/pack_distro.sh`）は `licenses/` をそのまま同梱します。一覧（英語）は
`licenses/THIRD_PARTY_NOTICES.md`。

確認日: 2026-11-26。根拠の欄は、実際に確認した一次情報（モデルファイル内のメタデータ、配布元の
モデルカード、LICENSE ファイル）です。

## 1. 既定で読み込み、配布パッケージに入るもの

| ファイル | 用途 | 元のモデル / 配布元 | ライセンス | 根拠 | 同梱する表記 |
|---|---|---|---|---|---|
| `models/sherpa-onnx-zipformer-ja-reazonspeech-2024-08-01/`（encoder / joiner int8、decoder fp32、tokens.txt） | 音声認識 | ReazonSpeech `reazon-research/reazonspeech-k2-v2`（Reazon Holdings）を k2-fsa が sherpa-onnx 形式で配布 | **Apache-2.0** | HF モデルカード `license: apache-2.0`、同梱 README の License 節 | `Apache-2.0.txt`、モデル同梱の `README.md` |
| `models/silero_vad.int8.onnx` | 音声区間検出 | Silero VAD v4（Silero Team）。k2-fsa が 16 kHz 分岐のみ ONNX 化・INT8 量子化 | **MIT**（© 2020-present Silero Team） | ONNX メタデータ `license` / `comment`、上流 LICENSE | `silero_vad.LICENSE.txt` |
| `models/sherpa-onnx-pyannote-segmentation-3-0/model.onnx` | 重なり発話・相づち検出 | pyannote `segmentation-3.0`（CNRS）。k2-fsa が ONNX 化 | **MIT**（© 2022 CNRS） | HF モデルカード `license: mit`、モデル同梱 `LICENSE`、ONNX メタデータ | `pyannote_segmentation3.LICENSE.txt`、モデル同梱 `LICENSE` |
| `models/campplus_split/campplus_{trunk,head}.onnx`（無い場合は `3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`） | 話者埋め込み（話者分離・声紋） | 3D-Speaker CAM++ `iic/speech_campplus_sv_zh-cn_16k-common`（Alibaba / ModelScope）。k2-fsa が ONNX 化。trunk / head は本リポジトリの `scripts/split_campplus_trunk.py` で統計プーリング位置で 2 分割した**改変物** | **Apache-2.0** | 3D-Speaker リポジトリ LICENSE（Apache-2.0）、ONNX メタデータの出典 URL。※ModelScope のモデルカードはこの環境から取得できず未再確認（下記「要確認」） | `3dspeaker.NOTICE.txt`、`Apache-2.0.txt` |
| `models/seibunka/kana_kanji.tsv` | 正文化（かな→漢字候補） | Google Mozc の OSS 辞書（`src/data/dictionary_oss`）。語彙は IPAdic 2.7.0 + 沖縄辞書。本リポジトリで読み・表記の表に変換し、配布時に `prune_kana_kanji.py` で縮小 | **IPAdic ライセンス**（NAIST。著作権表示と無保証条項を残せば利用・改変・再配布可）+ 沖縄辞書は**パブリックドメイン** | Mozc `dictionary_oss/README.txt` | `mozc_dictionary_oss.NOTICE.txt`（= `models/seibunka/NOTICE`、pack が複製） |
| `configs/punct_ja_conv.bin`, `configs/punct_ja_gru.bin` | 句読点付与 | 本リポジトリで学習。学習テキスト: RealPersonaChat / JMultiWOZ / Multi-Relational Multi-Party Chat（名大 nu-dialogue、CC BY-SA 4.0）、日本語 Wikipedia（CC BY-SA 4.0）、Common Voice 文（CC0） | **CC BY-SA 4.0** | 学習元のライセンス（継承） | `punct_ja_conv.NOTICE.txt`、`seibunka_ngram.NOTICE.txt` |
| `configs/seibunka_ngram.bin`, `configs/seibunka_keep.tsv`, `configs/seibunka_ranker.bin` | 正文化のスコア・候補順位付け | 本リポジトリで学習（上と同じ CC BY-SA 4.0 の対話・Wikipedia テキスト） | **CC BY-SA 4.0** | 同上 | `seibunka_ngram.NOTICE.txt` |
| `configs/punct_ja_cv.tsv` | 句読点付与（CC0 だけで済ませたい場合の代替） | Common Voice 8.0 日本語文から集計 | **CC0 1.0** | Common Voice の文は CC0 | `punct_ja_cv.NOTICE.txt` |

## 2. 設定で選んだときだけ使うもの（既定の配布物には入らない）

| ファイル | 使う設定 | ライセンス | 備考 |
|---|---|---|---|
| `models/3dspeaker_speech_eres2netv2_sv_zh-cn_16k-common.onnx` | `configs/asr_diarization_accurate.json` | **Apache-2.0**（3D-Speaker） | `ASR_FETCH_EMBEDDING=1` と `ASR_EMB_URL` で取得。CAM++ と同じく ModelScope カードは未再確認 |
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
5. **学習データについての注意**: ReazonSpeech コーパス自体は CDLA-Sharing-1.0 で「著作権法 30 条の 4 の
   目的に限る」条件付きだが、本ライブラリが配布するのはコーパスではなく Apache-2.0 で公開された学習済み
   モデルのみ。コーパスは同梱しない。

## 要確認（この環境では一次情報を再取得できなかったもの）

- 3D-Speaker の CAM++ / ERes2NetV2 の ModelScope モデルカード（`modelscope.cn`）はこの作業環境から
  名前解決できず、カード上のライセンス表記を直接再確認できていない。根拠はプロジェクトの
  LICENSE（Apache-2.0）と sherpa-onnx の配布ページ（「各モデルのライセンスは元リポジトリを参照」）。
  正式リリース前に
  <https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common> と
  <https://www.modelscope.cn/models/iic/speech_eres2netv2_sv_zh-cn_16k-common> のライセンス欄を確認すること。
