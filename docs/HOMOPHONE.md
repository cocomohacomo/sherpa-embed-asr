# 同音異義語の選択と動的マスク推定（2026-11-13）

正文化（かな → 漢字）は前後数文字の文字 n-gram で表記を決めるので、同音異義語を取り違えることがある
（げんか: 原価 / 喧嘩、ようじ: 幼児 / 楊枝、うちわ: 内輪 / 団扇）。LLM を使わずにこれを補うため、
**迷う箇所を確定文の中で利用者に示し、選ばれた結果を証拠として会議全体を推定し直す**仕組みを入れた。

```
あおぐね、[内輪/うちわ/団扇/other]で。        ← 確定文に選択肢が付く
      ↓ 利用者が「団扇」を選ぶ（other は自由入力）
あおぐね、団扇で。                            ← その確定が変わる
      ↓ 保留中の全箇所をマスク推定し直す（選択が証拠になる）
祭りで団扇を配った。  団扇を持って踊る。      ← 基準を超えた箇所は尋ねずに確定
これは[内輪/うちわ/団扇/other]の話だ。        ← 文脈が証拠に反する箇所は尋ねる
```

## 1. 仕組み（`src/homophone.cpp`、`HomophoneSession`）

1. **判定箇所**: 正文化が「変換した」「勝者がはっきりせず見送った」「珍しい表記を好んだ」かなの区間（`SeibunkaChoice`）。
   候補は、その読みの辞書の表記すべて（かな書きが慣用で変換しない表記も含む）と、かなそのもの。
2. **同音異義だけを対象にする**: 漢字の表記が 2 つ以上ある箇所。「おいしく / 美味しく」のような 1 表記とかなの選択は表記の流儀なので尋ねない。
3. **マスク推定**: その区間を伏せ、各候補を入れた前後 8 文字の文を文字 n-gram で採点し、softmax で確率にする。
4. **保留**: 今の表記の確率が `homophone_confirm_prob`（0.99）未満なら保留にして利用者に示す。
5. **選択**: 利用者が候補（または別の文字列）を選ぶと、その確定文が変わり、「この会議でこの読みはこの表記」という証拠になる
   （選ぶたびに +3 nat、上限 9）。
6. **動的な再推定**: 保留中の全箇所を証拠つきで推定し直す。利用者が選んだことのある表記が `homophone_auto_prob`（0.9）以上なら
   尋ねずに確定する。確定で文脈が変わるので、変化がなくなるまで繰り返す。以後の確定文も同じ証拠から始まる。
   - 証拠は加点であって置き換えではない。同じ会議で「昨日」と「機能」の両方が出る場合（実データにあった）、文脈が強ければ自動では決めず尋ねる。
   - 選んだことのない表記へは自動では変えない。

処理はすべて文字 n-gram（3.6 MB）で、1 候補あたり約 20 文字の採点。デコードの経路には入らない。

## 2. 使い方

### エンジン（C ABI / C# / Python）

| | 内容 |
|---|---|
| `ASR_EVENT_NORMALIZED` の `correction_options` | `"choices":[{id, final, at, len, reading, current, options:[{text, p}]}]` が付く（`final` はそのイベントの `turn_index`、`at` / `len` は文字数）。ホストは `[a/b/other]` として表示する |
| `asr_engine_homophones_json(engine, out, len)` | 会議全体の保留中の選択肢 |
| `asr_engine_choose_homophone(engine, id, text)` | 利用者の選択。変わった確定文ごとに `ASR_EVENT_NORMALIZED` を出し直す（`text` = 新しい文、`raw_text` = 前の文、`"by":"user"｜"auto"`）。書き出しにも反映。戻り値は変わった確定の数 |

C#: `HomophonesJson()` / `ChooseHomophone(id, text)`。Python: `NativeStreamingAsr.homophones()` / `choose_homophone(id, text)`、
`"normalized"` イベントの `choices`。

### テキストコア単体（`asr_text_*`、Python `sherpa_embed_asr.textcore.TextCore`）

認識器なしで、正文化・マスク推定・選択だけを使える。評価スクリプトや、手元の文字起こしを直すホスト向け。

```python
from sherpa_embed_asr.textcore import TextCore
core = TextCore(root)
r = core.normalize("あおぐね、うちわで。")     # {"final", "text", "marked", "edits", "choices"}
print(r["marked"])                              # あおぐね、[内輪/うちわ/団扇/other]で。
for u in core.choose(r["choices"][0]["id"], "団扇"):
    print(u["by"], u["final"], u["text"])       # user … / auto …（再推定で決まった確定）
core.mask_probs("夫婦", ["原価", "喧嘩"], "して")  # [0.0002, 0.9998]
```

Python の参照実装（`seibunka.py`）の代わりに製品の C++ をそのまま呼ぶので、結果がエンジンと同じで速い:
JVNV 150 発話の正文化が 1 確定あたり **32.8 ms → 0.20 ms**（同じ構成: n-gram、ランカーなし。約 170 倍）。既定（ランカーあり）は 2.4 ms。
保留の再推定は、本文か証拠が変わった箇所だけを計算し直す（結果は同じ）。1 確定あたりの時間は会議の長さに比例して伸びない
（合成データ・1 確定に保留 2 箇所・1,500 確定で 54 ms → 0.04 ms）。

## 3. 評価（`scripts/eval_homophone_choices.py`、正解を知っている利用者の模擬）

| データ | 質問 / 1000 字 | 質問数（うち利用者が変えた数） | CER 正文化のみ → 選択後 |
|---|---|---|---|
| JVNV 150 発話 | 0.63 | 3（2） | 8.50% → 8.43% |
| ReazonSpeech 100 発話 | 1.69 | 4（3） | 15.37% → 14.99% |
| JVNV 会議 16 本を 1 つの会議として（495 確定） | 0.78 | 7（3） | — |
| ReazonSpeech 10 セッション（513 確定） | 1.00 | 9（4） | — |

- 質問は 1000 字に 1 回前後で、約半分が実際の修正になった（幼児 → ようじ（楊枝）、内輪 → うちわ（団扇）、真 → まこと（人名）、扱っ → 厚かっ、投槍 → 投げやり）。
- 同音異義の箇所（漢字表記 2 つ以上、発話単位の 2 セット）は 14 件で、うち今の表記が正解と違うものが 8 件。質問になったのは 7 件で、誤り 5 件を含む。
  残りの誤り 3 件は n-gram が 0.99 以上で確信していて質問にならなかった（今朝 → けさ・中身 → なかみ は正解がかな書きの流儀の差、移っ → 映っ は取り違え）。
- このデータでは**自動確定は 0 件**だった。同じ同音異義語が 3 回以上出る会議が無いため（「投げやり」が 2 回: 1 回目の選択のあと 2 回目は確率 0.38 で、もう一度尋ねる）。
  動作は合成の例と単体テストで確かめた（冒頭の例: 2 回選ぶと 3 件を自動確定、「内輪の話」は尋ねる）。実際の会議での効果は未測定。

## 4. 設定

| 設定 | 既定 | 内容 |
|---|---|---|
| `homophone.choices` | true | 選択肢を出す（正文化が文字 n-gram で動いているとき）。false で従来どおり |
| `homophone.confirm_prob` | 0.99 | 今の表記の確率がこれ以上なら尋ねない |
| `homophone.auto_prob` | 0.9 | 利用者が選んだことのある表記がこれ以上なら尋ねずに確定 |
| `homophone.user_bonus` | 3.0 | 1 回の選択の重み（nat） |

利用者が何も選ばなければ、確定文は従来とまったく同じ（選択肢の情報が増えるだけ）。

## 5. 限界と次の手

- 文字 n-gram が強く確信して誤る箇所は尋ねない（スプーンにうつった顔 → 移った: 確率 1.00。正しくは映った）。
  基準を上げると質問が増える。音響の確信度（トークンの対数確率）を混ぜる案。
- 対象は正文化が触ったかなの区間だけ。認識器が最初から漢字で誤った同音異義語（敦賀 → 駿河）は対象外。
- 候補は辞書（Mozc 由来、読みごとに上位 4 表記）にある表記だけ。無いものは other で入力する。入力した表記も証拠になる。
- ベンチアプリの画面にはまだ出していない（イベントと API まで）。
- 証拠は会議の間だけ（`reset_diarization` / 新しい会議で消える）。利用者ごとに持ち越す案は未実装。

## 再現

```bash
python scripts/eval_engine_correction.py --corpus .cache/eval/jvnv --count 150 --options correction_suggest=0 \
    --out .cache/eval_gate/sb_new_jvnv.json
python scripts/eval_homophone_choices.py --rows .cache/eval_gate/sb_new_jvnv.json --show 10
python scripts/eval_punct_replay.py collect
python scripts/eval_homophone_choices.py --sessions .cache/eval_gate/punct_rows/jvnv.json --show 10
```

## 会議をまたぐ選択（`homophone_keep_evidence`、既定 ON）

利用者の選択（証拠）は、新しい会議（`reset_diarization`）でも残る。保留中の箇所と確定文は消える。
アプリを閉じても残すには、ホストが `asr_engine_homophone_evidence`（「読み\t表記\tnats」の行）を保存し、次のエンジンに `asr_engine_add_homophone_evidence` で渡す（Python: `homophone_evidence()` / `add_homophone_evidence()`、C#: `HomophoneEvidence()` / `AddHomophoneEvidence()`）。
読み込んだ証拠も 1 表記あたり `max_bonus`（9 nats）が上限。選択が無ければ動作は変わらない（ゲートの数値は同じ）。
