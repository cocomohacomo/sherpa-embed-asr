# CC BY-SA 4.0 のモデルの代替検討（2026-11-26）

## 結論

> 追記: その後、既定の配布パッケージは CC BY-SA と IPAdic を含まない構成（句読点はルール方式 / CC0、正文化は無効）に
> 変わった（[MODEL_LICENSES.md](MODEL_LICENSES.md)）。以下の「既定」「今」は、この検討時点の CC BY-SA モデルを指す。

- **既定は変えない。** CC BY-SA を含まないテキストだけで学習し直すと、句読点は会話で明らかに悪化した。
  正文化は CER ではほぼ同じだが、意味を壊す変換が増えた。「間違いなく改善するもののみ採用」の基準を満たさない。
- CC BY-SA を避けたい場合の現実的な選択肢は次の 3 つ（§5）。
  1. 今のファイルをそのまま使い、CC BY-SA の条件を守る。条件はモデルファイルだけにかかり、ライブラリのコード（MIT）、
     アプリ本体、出力テキストには及ばない。
  2. 句読点は `punct_model=configs/punct_ja_cv.tsv`（CC0）に替え、BiGRU は外し（`punct_nn_model=`）、正文化は止める
     （`seibunka=0`）。品質は下がる。
  3. 本検討の学習スクリプトで、CC BY-SA を含まない版を自分で作る（§4）。句読点は 2 より良く、今の既定より悪い。

## 1. 対象

| ファイル | 役割 | 学習元（CC BY-SA の部分） |
|---|---|---|
| `configs/punct_ja_conv.bin` | 句読点（対数線形） | nu-dialogue の対話コーパス、日本語 Wikipedia |
| `configs/punct_ja_gru.bin` | 句読点（BiGRU、上と混合） | 同上 |
| `configs/seibunka_ngram.bin` | 正文化の採点（文字 3-gram） | 同上 |
| `configs/seibunka_keep.tsv` | 正文化でかなのまま残す組 | 対話コーパス（人が打った雑談） |
| `configs/seibunka_ranker.bin` | 正文化の候補順位（BiGRU） | 同上 |

## 2. 代わりの学習テキスト（どれも継承条件なし）

| 出典 | ライセンス | 量（学習分） | 性質 |
|---|---|---|---|
| 国会会議録（`Soma8622/kokkai_speech`、国立国会図書館 API から収集） | 公開の政治上の演説として著作権法 40 条 1 項により利用可（データセット表記 MIT） | 69 万文 | 話し言葉、改まった言い方、読点が多い |
| `Aratako/Synthetic-Japanese-Roleplay-SFW-DeepSeek-V3-0324-20k` | MIT（生成元 DeepSeek-V3 も MIT） | 65 万文 | LLM が作った会話文（くだけた言い方） |
| `Aratako/Synthetic-JP-Conversations-Magpie-Nemotron-4-10k` | Apache-2.0（生成元 Nemotron-4 は出力の利用を制限しない） | 12 万文 | LLM の質問応答 |
| `Aratako/Magpie-Tanuki-8B-97k`（前半） | Apache-2.0（生成元 Tanuki-8B も Apache-2.0） | 27 万文 | LLM の質問応答（書き言葉寄り） |

- 国会会議録の利用根拠（著作権法 40 条）と Nemotron の出力条件は、この作業環境から一次資料を取得できず、条文・規約の
  原文は再確認していない。採用する場合は事前に確認すること。
- Common Voice の文（CC0）も使う予定だったが、手元のコーパスに無かったため今回は入れていない。
- 評価に使う文（句読点の dev / test、正文化の評価文）は学習から除いた。

## 3. 結果

### 3.1 句読点（対数線形、`scripts/eval_punct_conv.py tune`）

どのモデルも同じ dev（テキスト ＋ 実 ASR 出力）で閾値を調整した値。テキストの評価文（rpc / jmw / wiki）は今のモデルの学習元と同じ種類で
今のモデルに有利なので、下表は ASR 出力の組だけ（「、」F1 ／ 文中の文末 F1 ／ 末尾記号の正解率）。

| モデル | JSUT（読み上げ） | ReazonSpeech（放送） | JVNV（会話） | 2 文 JVNV |
|---|---|---|---|---|
| **今（CC BY-SA）** | 0.55 ／ — ／ 0.93 | 0.23 ／ — ／ 0.86 | **0.53** ／ 0.67 ／ **0.94** | **0.51** ／ **0.78** |
| 代替 cap（会議録 13 万・会話 13 万・応答 9 万） | 0.61 ／ — ／ 0.96 | 0.23 ／ — ／ 0.88 | 0.36 ／ 0.51 ／ 0.88 | 0.34 ／ 0.72 |
| 代替 A（cap ＋「〜か！？」を疑問として扱う修正） | **0.63** ／ — ／ 0.94 | 0.21 ／ — ／ 0.89 | 0.30 ／ 0.51 ／ 0.88 | 0.26 ／ 0.71 |
| 代替 B（会話を多めに） | 0.58 ／ — ／ 0.96 | 0.20 ／ — ／ 0.89 | 0.23 ／ 0.50 ／ 0.86 | 0.21 ／ 0.71 |
| 参考: `punct_ja_cv.tsv`（CC0、閾値調整なし） | 0.42 ／ — ／ 0.98 | 0.22 ／ — ／ 0.76 | 0.29 ／ 0.58 ／ 0.94 | 0.29 ／ 0.74 |

- 読み上げ（JSUT）は代替の方が良いが、**会話（JVNV）の読点が 0.53 → 0.30〜0.36 と大きく下がる**。本ライブラリの主な用途は会話・会議なので不可。
- 合成会話を増やすほど会話の読点が下がった（B）。LLM の会話文は読点の打ち方が人の打つ雑談と違う。
- BiGRU（`punct_ja_gru.bin`）は学習し直していない。対数線形で差がこれだけ大きいので、同じテキストで学習しても埋まらないと判断した。

### 3.2 正文化（C++ エンジン、補正なし、`scripts/eval_engine_correction.py`）

CER は句読点を除いた値（正文化後）。JVNV 150 発話、ReazonSpeech 100 発話。ランカーは今のもの（CC BY-SA）のまま。

| 設定 | JVNV | ReazonSpeech | 今との差（良く ／ 悪く、発話数） |
|---|---|---|---|
| **今（CC BY-SA の n-gram ＋ かな慣用表）** | 6.45% | 18.17% | — |
| 代替 n-gram ＋ 代替慣用表（会話すべてから） | 6.32% | 18.12% | JVNV 5 ／ 2、Reazon 5 ／ 4 |
| 代替 n-gram ＋ 代替慣用表（ロールプレイのみ、かなを多めに残す） | 6.36% | 18.03% | JVNV 5 ／ 3、Reazon 3 ／ 2 |
| 代替 n-gram ＋ 代替慣用表（ロールプレイ ＋ 会議録） | 6.74% | 17.89% | JVNV 4 ／ 11、Reazon 4 ／ 4 |
| 代替 n-gram ＋ 代替慣用表 ＋ ランカーなし | 6.36% | 18.31% | — |
| 参考: 正文化なし | 12.41% | 18.17% | — |

- CER の差は ±0.3 ポイント以内で、変わる発話は 1 割未満。数字では互角に見える。
- **変換を 1 件ずつ見ると、意味を壊す変換が出た**（今の設定では出ていない）。
  - 「契約しよう → 契約使用」、「こんにちは → 今日は」
- 漢字に寄った変換も増えた: ぬくもり → 温もり、だるく → 怠く、かわいい → 可愛い、なんとか → 何とか、このあと → この後。
- 原因はかな慣用表にある。代わりのテキスト（LLM の文、会議録の速記）は、人が打つ雑談より漢字で書く。そのため、会話でかなで書く語が
  表に入らない（例: 「可愛い」3,341 回に対し「かわいい」1,138 回、「何とか」1,737 回に対し「なんとか」265 回）。
  `build_seibunka_keep.py --ratio`（かながこの比率以上なら残す）で緩めても、ほとんど戻らなかった。
- 今のランカー（CC BY-SA）を外すと ReazonSpeech で悪化した（18.12% → 18.31%）。ランカーも代わりが要る。

## 4. 再現

```bash
# 学習テキスト（.cache/permissive_src に 4 つの元ファイルを置く。ファイル名は scripts/build_permissive_corpus.py の FILES）
python scripts/build_permissive_corpus.py --src .cache/permissive_src --out .cache/permissive
# 句読点
build/punct_loglinear_tool train .cache/permissive/punct_data/train_join.tsv <out>.bin 3 10 18
python scripts/eval_punct_conv.py tune <out>.bin
# 正文化
python scripts/train_char_ngram.py --out ng3.npz --bin <ngram>.bin --order 3 --min-count 30 --min-count2 3 t=.cache/permissive/lm_text.txt
python scripts/build_seibunka_keep.py --text .cache/permissive/dialog_text.txt --out <keep>.tsv   # --ratio 0.25 で多めに残す
python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 \
  --options "correction_suggest=0;seibunka_lm=<ngram>.bin;seibunka_keep=<keep>.tsv"
```

## 5. CC BY-SA を避けたいときの選び方

| 方法 | 句読点 | 正文化 | 必要な作業 |
|---|---|---|---|
| 今のまま（推奨） | 最良 | 最良 | NOTICE を同梱する（`licenses/punct_ja_conv.NOTICE.txt`、`seibunka_ngram.NOTICE.txt`）。ファイルを改変して配るときは CC BY-SA 4.0 で配る |
| CC0 だけ | `punct_ja_cv.tsv`、`punct_nn_model=`（会話の読点 0.53 → 0.29） | `seibunka=0`（JVNV CER 6.45% → 12.41%） | 設定だけ |
| 自分で作る（§4） | 会話の読点 0.53 → 0.30〜0.36 | CER は互角、意味を壊す変換あり | 学習と閾値の調整。正文化はかな慣用表を人手で補うのが要る |

伸ばすとしたら、会話のかな表記と読点の打ち方を持つ、継承条件のない人の書いた雑談テキストが要る。
今回探した範囲（Hugging Face）では見つからなかった。
