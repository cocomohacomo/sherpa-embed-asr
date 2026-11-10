# LFM に代わる超小型の正文化モデル（2026-11-10）

## 結論

> 2026-11-10 追記: 候補ランキング用の小型 BiGRU（0.9 MB）を n-gram に混ぜる形を既定にした。
> JVNV 9.88% → 9.78%、変換の正解表記は 28 → 30 件、正しくない変換は 4 件のまま。詳細は [SEIBUNKA_RANKER.md](SEIBUNKA_RANKER.md)。

- 正文化の採点を、LFM2.5-230M（192 MB、llama.cpp が必要）から、**文字 3-gram（3.6 MB）と 3 つの安全規則**に置き換えた。既定で有効。
- 製品と同じ C++ エンジンで比べた（補正なし、§6）:

  | 採点 | JVNV CER | ReazonSpeech CER | 自動変換の正解率 | CPU（RTF） | エンジン全体のメモリ |
  |---|---|---|---|---|---|
  | 正文化前（確定） | 13.23% | 13.21% | — | — | 433 MB |
  | LFM2.5-230M（従来） | **9.11%** | 13.59% | 88%（49/56） | 0.17 | 804 MB |
  | **文字 3-gram ＋ 安全規則** | 9.88% | **13.40%** | **88%（28/32）** | ほぼ 0 | **435 MB** |

  - 自動変換の正解率: 変換後の表記が正解の文に使われている割合。
- **変換の正しさは LFM と同じで、数は少ない**。変換が少ない分、JVNV の CER の改善は LFM の 8 割にとどまる（−4.1 → −3.4 ポイント）。ReazonSpeech では LFM より良い。
- 正文化に llama.cpp が要らなくなった。llama.cpp の無いビルドでも、かな漢字表（`models/seibunka/kana_kanji.tsv`）があれば動く。
- LFM は、任意の文脈補正（`correction_suggest=1`）で使う。`seibunka_lm=` と空にすると、正文化も従来どおり LFM で採点する（変換を増やしたいとき）。
- 文字 n-gram だけでは、「しろよ → 白よ」「やりがい → やり外」「くせに → 曲に」のように**意味を壊す変換**が出た。CER では LFM と互角に見えたので、変換ごとの正しさも数えて見つけた。3 つの安全規則で防いだ（§3）。

## 1. なぜ小さなモデルで足りるか

正文化（[SEIBUNKA.md](SEIBUNKA.md) §6）でモデルが答える問いは、1 か所ずつの比較だけである。

- 「こんな **ざんしん** なアイデア」と「こんな **斬新** なアイデア」のどちらが自然か。
- 候補は Mozc 辞書の同じ読みの表記に限られ、比べる範囲は変更箇所の前後数文字。
- 文脈の一貫性（直前の文で使った表記にそろえる）は、モデルではなく窓の規則が担っている。

このため、前後数文字だけを見る文字 n-gram で十分か調べた。

## 2. 候補と結果（Python の評価、`scripts/eval_seibunka_tiny.py`）

JVNV 150 発話と ReazonSpeech 100 発話を、それぞれ 1 セッションとして順に処理した。入力はエンジンの確定。
窓は直前 3 文、余裕は 1.0 nat。値は CER（句読点を除く）。

| 採点 | サイズ | JVNV | ReazonSpeech | 備考 |
|---|---|---|---|---|
| 入力（正文化なし） | — | 13.10% | 12.98% | |
| フィラー除去だけ | — | 10.99% | 13.03% | |
| 辞書だけ（最も一般的な表記に常に変換） | — | 11.09% | 16.23% | 変換しすぎる |
| LFM2.5-230M（参考: Python 試作、表なし） | 192 MB | 8.58% | 13.69% | |
| 文字 6-gram（表なし） | 約 116 MB | 9.73% | 14.16% | 漢字に寄りすぎる（下記） |
| 文字 6-gram ＋ かな慣用表 | 約 116 MB | 8.98% | 13.69% | |
| 文字 4-gram（3 回以上） | 36 MB | 9.09% | 13.78% | |
| 文字 4-gram（30 回以上） | 7.5 MB | 9.29% | 13.87% | |
| 文字 3-gram（5 回以上） | 11 MB | 8.75% | 14.02% | |
| 文字 3-gram（30 回以上） | 5.8 MB | 9.09% | 13.64% | |
| **文字 3-gram（30 回以上、2-gram は 3 回以上）** | **3.6 MB** | **9.15%** | **13.50%** | 採用 |

- n-gram は、表がある行はすべて表を使った値。§3 の安全規則（語境界・1 文字漢字の余裕）を入れる前の値で、CER は良く見えても意味を壊す変換を含む。
- 採用した 3.6 MB の 3-gram に安全規則を入れると、この評価で JVNV 9.50%／ReazonSpeech 13.40%（自動変換 36 件中、正解表記 28 件）。
- **漢字に寄りすぎる問題**: 学習テキストの大半が Wikipedia のため、表が無いと次のように変換した。
  - ただ → 唯、すごい → 凄い、ください → 下さい、もらえ → 貰え、あなた → 貴方、こんにちは → 今日は、どうして → 動して
  - これらは会話ではかなで書く語である。
- **かな慣用表**（`scripts/build_seibunka_keep.py`）: 会話コーパス（RealPersonaChat ＋ JMultiWOZ、70 万文）で、読み（かな）の出現数が漢字表記の出現数以上なら、その組は変換しない。
  - かなの出現数は部分文字列で数えるので多めに出る。その分、かなを残す側に倒れる。
  - 1 万 4 千組。挨拶（こんにちは・ありがとう など）は固定の除外語にも入れた。
- 残る誤りの例: スプーンにうつった顔が **面白く** て（正解はかな）。表記方針の差で、意味は変わらない。

## 3. 安全規則（n-gram で採点するときだけ）

文字 3-gram は前後 2 文字しか見ない。そのため、語の途中を同じ読みの漢字にすると、局所的には自然な並びになることがある。

| 規則 | 防ぐ誤り | 内容 |
|---|---|---|
| かな慣用表 | ただ → 唯、ください → 下さい、すごい → 凄い | 会話で、かな書きの方が多い（読み, 表記）の組は変えない（§2） |
| 語境界 | やりがい → やり外、しゃしん → しゃ心、とびはね → とび羽 | 辞書の一般的な語（3 文字以上）が、変換する範囲の始まりか終わりをまたぐなら変えない。同じ位置から始まる長い語があれば、その先頭部分だけを変えない（つきあう → 月あう） |
| 1 文字漢字の余裕 | しろよ → 白よ、くせに → 曲に、うえ → 上 | 漢字 1 文字の表記（2 文字以内）は、尤度の上がり幅 5 nat 以上を要求する（通常は 1 nat） |

- 感動詞「うん」「おのれ」と挨拶（こんにちは・ありがとう など）は、固定の除外語に加えた（LFM でも同じ）。
- 3 つの規則は LFM で採点するときには使わない（LFM は文脈で区別でき、規則を入れると正しい変換も減った: JVNV 9.11% → 9.50%）。
- 残る「正解と違う」変換は、表記方針の差（噂・拗らせ）と、ASR が誤った語を正しく漢字にしたもの（けんか → げんか → 原価）。

## 4. モデル（`scripts/train_char_ngram.py`）

- 文字 3-gram、補間 Kneser-Ney。
- 学習テキスト（`scripts/build_seibunka_lm_text.py`、5,300 万文字、CC BY-SA 4.0）:
  - 日本語 Wikipedia の 1 シャード（4,000 万文字）
  - RealPersonaChat ＋ JMultiWOZ（1,100 万文字）
  - 評価用の文は除いた。
- 30 回未満の 3-gram と 3 回未満の 2-gram を捨てた。
- 形式 `SBNGRAM1`:
  - n-gram と履歴の 64 ビットハッシュの上位 32 ビットを、並べて二分探索する。
  - 回数は 16 ビット対数量子化（刻み 0.03%）。
- C++ は `src/ngram_scorer.cpp`（`TextScorer` を実装。LFM と差し替え可能）。
  - Python 参照との差は 1e-4 nat 未満（`test_punct_nn_seibunka_tiny`）。
- 速度: 1 確定あたり 1 ms 未満（C++）。LFM は 1 確定あたり CPU で約 0.5 秒だった（SEIBUNKA.md §6、RTF 0.17）。

## 5. 設定

| 設定 | 既定 | 内容 |
|---|---|---|
| `seibunka_lm`（JSON `seibunka.lm`） | `configs/seibunka_ngram.bin` | 正文化の採点モデル。空にすると LFM（`correction_model`、llama.cpp が必要） |
| `seibunka_keep`（`seibunka.keep`） | `configs/seibunka_keep.tsv` | 変換しない（読み, 表記）の組。空で無効 |
| 統計 `seibunka_scorer` | — | `"ngram+ranker"` / `"ngram"` / `"lfm"`（stats JSON、ベンチの表示） |
| `seibunka_ranker` / `seibunka_ranker_weight` / `seibunka_single_margin` | [SEIBUNKA_RANKER.md](SEIBUNKA_RANKER.md) | |

- 文脈補正（`correction_suggest=1`）を有効にした場合も、正文化は n-gram で動く。LFM は補正だけに使う。
- llama.cpp や LFM が無いときに補正を頼むと、`correction_unavailable` の警告が出る。正文化はそのまま動く。

## 6. エンジンでの値（C++、確定ごと、`scripts/eval_engine_correction.py --options "correction_suggest=0"`）

結論の表の値。発話ごとに独立したストリームで処理し、正文（`ASR_EVENT_NORMALIZED`）の CER を求めた。

- n-gram の自動変換の例（JVNV）: ざんしん → 斬新、ひびい → 響い、しっけ → 湿気、いっしょ → 一緒。
- 同じ条件で LFM に語境界の規則を入れると JVNV 9.50%／ReazonSpeech 13.59%。さらにかな慣用表も入れると 9.61%／13.40%（CPU は RTF 0.17 → 0.02）。
  どちらも LFM 単独（9.11%／13.59%）より JVNV が悪いので、LFM には規則を使わない。

## 7. 配布への影響

| | 従来（LFM） | 今回（n-gram） |
|---|---|---|
| 正文化に必要なファイル | LFM 192 MB ＋ かな漢字表 10.5 MB ＋ llama.cpp | n-gram 3.6 MB ＋ かな慣用表 0.3 MB ＋ かな漢字表 10.5 MB |
| 正文化の CPU（RTF、1 スレッド、最低優先度） | 0.17 | ほぼ 0 |
| エンジン全体のメモリ（RSS、話者分離なし、実測） | 804 MB | **435 MB**（正文化なし 433 MB） |
| LFM のライセンス条件（商用利用） | 正文化にもかかる | 文脈補正を使うときだけ |

- `configs/` のファイルは CC BY-SA 4.0（`benchmark/licenses/seibunka_ngram.NOTICE.txt`）。
- 配布スクリプトは、かな漢字表を常に集めて同梱する。LFM は llama.cpp を指定したときだけ同梱する。

## 再現

```bash
python scripts/build_seibunka_lm_text.py --out .cache/seibunka/lm_text.txt --wiki-chars 40000000
python scripts/train_char_ngram.py --out .cache/seibunka/ng3.npz --bin configs/seibunka_ngram.bin \
  --order 3 --min-count 30 --min-count2 3 t=.cache/seibunka/lm_text.txt
python scripts/build_seibunka_keep.py --out configs/seibunka_keep.tsv
python scripts/eval_seibunka_tiny.py --scorers ngram:configs/seibunka_ngram.bin --keep configs/seibunka_keep.tsv \
  --word-bounds --single-margin 5
python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 --options "correction_suggest=0"
python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 --options "correction_suggest=0;seibunka_lm="
```
