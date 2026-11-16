# 多言語（言語プロファイルと確定ごとの振り分け）

日本語の経路（Zipformer ReazonSpeech と日本語の後処理）はそのままに、**言語プロファイル**（Zipformer 1 つ＋その言語の後処理の組）を足せるようにした。
確定（チャンク）ごとに、どの言語のモデルで書き起こすかを決める。

## 設定

| オプション | 既定 | 内容 |
|---|---|---|
| `language` | `ja` | 主モデル（`model_dir`）の言語。`ja` 以外にすると、日本語専用の段（句読点モデル・正文化・数字・同音異義・文脈補正）を使わず、その言語の後処理になる |
| `asr_languages` | なし | ほかの言語: `en:models/sherpa-onnx-zipformer-en-2023-06-26,ko:models/…`（sherpa-onnx のオフライン Zipformer のフォルダ。int8 を優先して読む） |
| `language_route_logprob` | −0.3 | 主モデルのトークン対数確率の平均がこれ未満の確定だけ、ほかの言語でもデコードする |
| `language_route_margin` | 0.1 | ほかの言語の平均がこれだけ上回ったときに切り替える |

確定イベントの `language`（C の `AsrEvent.language`、Python は日本語以外のときだけ `language` キー、C# `Language`）に、その確定を書き起こした言語が入る。
統計 `language_decodes` は、ほかの言語でもデコードした確定の数。

## 振り分け（`Engine::RouteLanguage`）

1. 確定はまず主モデルでデコードする（今までどおり）。
2. 主モデルが自信を持っている（平均対数確率 ≥ `language_route_logprob`）か、0.8 秒未満なら終わり。追加の費用はゼロ。
3. そうでなければ、各言語のモデルでもデコードし、平均対数確率が最も高い（主モデル＋`language_route_margin` を超える）ものを採る。
4. ほかの言語に決まった確定は、その言語の後処理の組を通る。日本語の欠落ガード・正文化・補正・用語学習の対象にはしない（トークンも辞書も別物のため）。

途中経過（partial）は主モデルだけで出す。確定で言語が決まる。

## 後処理の組

| 言語 | 後処理 |
|---|---|
| `ja` | 従来どおり（句読点モデル・`punct_tidy`・辞書・数字・正文化・同音異義・文脈補正） |
| ラテン文字・キリル文字（en de fr es it pt nl sv da no pl cs ru uk） | 空白の整理、文頭だけ大文字（単独の I は大文字）、文末の句点 |
| そのほか（zh ko など） | 空白の整理 |

言語ごとの句読点モデルなどは、`PostprocessLang` に組を足して増やす。

## 評価（2026-11-16）

英語モデル: `sherpa-onnx-zipformer-en-2023-06-26`（int8、約 70 MB。製品バンドルには入れない。必要なら利用者が置く）。

- 英語の音声（同梱の test_wavs）は英語モデルに振り分けられ、「After early nightfall the yellow lamps would light up …」のように出る。
- 日本語の音声の結果は振り分けなしと同じ（`python/tests/test_language_route.py`）。
- 日本語の評価セットでの影響は下の表（ゲート: 日本語の CER は同じ、または良いこと）。
