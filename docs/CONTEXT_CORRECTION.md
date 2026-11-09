# 文脈補正の方式検討 — 非自己回帰（NAR）訂正とリアルタイムホットワード

[PHASE25_CORRECTION_FEEDBACK_PLAN.md](PHASE25_CORRECTION_FEEDBACK_PLAN.md) と [ASR_PATH_PLAN.md](ASR_PATH_PLAN.md) §4 の補足。
統計的アプローチ（トークン対数確率 × 辞書距離）に加えて、NAR 型の訂正モデル（FastCorrect / UCorrect / Mask-Predict、
線形アテンション）を検討した。結論を先に書く。

## 結論

1. **採るのは UCorrect 型の「検出 → 候補生成 → 選択」**。候補生成は小型の文字単位マスク言語モデル（MLM）、
   選択は「読みの近さ × 辞書 × ユーザ確定」。ユーザが確定した語はホットワードとして次の発話から効く（§4 の設計どおり）。
2. **FastCorrect は後回し**。日本語の学習済みモデルが無く、ASR の誤り文と正解文の対（ペアデータ）での学習が要る。
3. **線形アテンションは不要**。1 回の final は 64 文字程度で、計算は FFN と語彙への射影が支配的。O(N²) は効いていない。
4. **検出器はトークン対数確率だけでは足りない**（下の実測）。MLM の驚き度（surprisal）・辞書距離との組み合わせが必要。
5. **ホットパスに入れない**。確定ワーカーで final を出した後に走らせ、補正候補は別イベントで出す。

## 提示された各方式の確認

| 方式 | 確認できた事実 | このプロジェクトでの評価 |
|---|---|---|
| FastCorrect（Microsoft, NeurIPS 2021） | 編集アラインメントで長さを予測する NAR 訂正。AR 訂正比 6〜9 倍速、WER は AR 訂正比 8〜14% 改善（AISHELL-1 と社内データ）[1] | ペアデータでの学習が前提。日本語モデル無し。ReazonSpeech を自分の ASR に通して疑似ペアを作れば学習自体は可能だが、GPU と学習パイプラインが要る |
| UCorrect（ICASSP 2023） | BERT ベースの Detector → Generator → Selector。**教師なし**（ペアデータ不要）。微調整なしで WER −6.83%、微調整後 −14.29%（AISHELL-1、WenetSpeech）[2] | **最有力**。学習済み MLM だけで始められる。ただし提示文の「不確実性駆動」は誤りで、検出は BERT 側。本プロジェクトでは ASR の対数確率を検出の特徴に足せる |
| Mask-Predict（CMLM） | 条件付き MLM で、確信度の低いトークンをマスクして反復で埋める（機械翻訳の手法） | 発想は同じ（低確信度をマスクして周辺文脈から予測）。訂正用には学習済み MLM の穴埋めで代用できる。反復は 1〜2 回で十分 |
| 線形アテンション、「OpenESM」 | 線形アテンションは一般的な技術。「OpenESM」は検索で見つからず確認できない [3] | 系列が短いので効果なし。OpenESM は根拠不明のため検討から外す |
| RTF < 0.01 の数字 | 論文の数字は GPU での相対速度。CPU の RTF は書かれていない | 下で CPU 実測した |

## 実測 1: NAR 訂正器の CPU コスト（`scripts/eval_nar_correction_cost.py`）

重みを乱数にした同じ形のエンコーダを ONNX で組み、onnxruntime 1 スレッドで計測した（計算量は重みに依存しない）。
1 回の final = 3.75 秒（JVNV 会議の平均）× 7 文字/秒 + 直前 32 文字 → 系列長 64、2 回反復。

| 形 | 1 回 | RTF（この機械） | 目標機の目安（×4.3） |
|---|---|---|---|
| ku-nlp/deberta-v2-tiny-japanese-char-wwm の形（3 層 / 192） | 6.1 ms | **0.0033** | 0.014 |
| 3 層 / 320 | 10.7 ms | 0.0057 | 0.025 |
| 6 層 / 512 | 39.8 ms | 0.021 | 0.091 |
| BERT-base 文字単位（12 層 / 768） | 118 ms | 0.063 | 0.27 |

- 目標機（i5-10310U）の倍率は、同じ会議の e2e RTF（この機械 0.0375、目標機 0.163）から取った。
- DeBERTa の相対位置アテンションで 1.3〜1.5 倍になる見込み。一方、実際の穴埋めはマスク位置だけを語彙に射影するので表より軽い。
- **全 final に掛けても tiny で目標機 0.02 前後**。検出で絞れば（下）平均はさらに下がる。base 以上は不可。

## 実測 2: トークン対数確率は誤りをどれだけ当てるか（JVNV 150 発話、5037 文字、誤り率 9.0%）

文字ごとに「その文字を含むトークンの対数確率」を取り、正解文との編集アラインメントで誤り文字と照合した。

| 閾値 | 印を付けた文字 | 適合率 | 再現率 |
|---|---|---|---|
| −0.1 | 39.6% | 0.15 | 0.66 |
| −0.3 | 21.2% | 0.18 | 0.41 |
| −0.5 | 10.2% | 0.23 | 0.27 |
| **−1.0（現在の既定）** | 0.1% | 0.67 | **0.01** |

AUROC 0.70。**現在の既定 −1.0 はほぼ何も拾わない**（会議 3 本でも、低確信度の範囲を含む final は 1%）。
対数確率だけでは弱いので、検出器は「対数確率 + MLM の驚き度 + 辞書・ホットワードとの読み距離」の組み合わせにする。
既定の閾値は −0.5 前後へ見直す候補（UI に出す下線の量と相談）。

## 推奨アーキテクチャ

```
final（確定ワーカー）──► 出力（今のまま、ホットパス RTF に影響なし）
        │
        └─► 補正段（同じワーカーの後段、または別スレッド）
             1. 検出: 対数確率 < θ ∪ MLM 驚き度 > φ ∪ 辞書の読み距離 ≤ d
             2. 生成: 範囲をマスクして tiny MLM で top-k（1〜2 回）＋ 辞書の候補
             3. 選択: 読みの近さ（かな編集距離）で並べ替え → CORRECTION イベント（top-k）
        ユーザが確定 ──► asr_engine_add_hotword → 次の発話から効く（ASR_PATH_PLAN §4）
```

- MLM は onnxruntime（既に同梱の ORT）で動かす。追加の実行環境は不要。モデルは ONNX にして INT8 量子化を試す。
- 自動置換はしない（候補提示とユーザ確定のみ）。誤置換のリスクを持ち込まない。

## 次の作業とゲート

| 手順 | 内容 | ゲート |
|---|---|---|
| 1 | ku-nlp/deberta-v2-tiny-japanese-char-wwm を ONNX に変換（この環境は HF の CDN が遮断されていて重みを取得できない。取得できる環境で実施） | 変換前後で同じ穴埋め結果 |
| 2 | 検出器: 対数確率・驚き度・辞書距離の組み合わせを JVNV / ReazonSpeech で評価 | AUROC > 0.80、印 ≤ 15% で再現率 ≥ 0.4 |
| 3 | 候補: top-1 / top-3 に正解が入る割合 | top-3 ≥ 50%（誤り文字に対して） |
| 4 | 実装（補正段 + CORRECTION イベント + add_hotword） | 目標機で補正段の平均 RTF ≤ 0.01、e2e < 0.2 |

## 出典

1. [FastCorrect: Fast Error Correction with Edit Alignment for Automatic Speech Recognition (arXiv 2105.03842)](https://arxiv.org/abs/2105.03842)、[Microsoft Research](https://www.microsoft.com/en-us/research/publication/fastcorrect-fast-error-correction-with-edit-alignment-for-automatic-speech-recognition/)
2. [UCorrect: An Unsupervised Framework for Automatic Speech Recognition Error Correction (arXiv 2401.05689, ICASSP 2023)](https://arxiv.org/abs/2401.05689v1)
3. 「OpenESM」は検索で該当なし（線形アテンション一般の資料のみ）: [Transformers as Intrinsic Optimizers (arXiv 2511.00907)](https://arxiv.org/abs/2511.00907?context=cs)
4. モデル: [ku-nlp/deberta-v2-tiny-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-tiny-japanese-char-wwm)（3 層、隠れ 192、語彙 22012、`config.json` で確認）

---

## 追記: LFM2.5 による後追い補正の実測（2026-11-09）

ASR（Zipformer）は今まで通りに確定を出し、**別パイプライン**で後から小型 LLM（LiquidAI LFM2.5、llama.cpp）を走らせて
「怪しい区間の推定」と「書き換え」を試した。`scripts/eval_context_correction.py`。ASR の RTF は変わらない（後段は別スレッド）。

モデル: LFM2.5-230M（Q8_0 GGUF、247 MB、日本語対応）を主に、比較で LFM2.5-350M（Q4_K_M、229 MB）。
1.2B は計算時間が長く途中で打ち切った（230M / 350M の傾向から結論は変わらない見込み）。

### 怪しい区間の推定（文字単位、誤り文字に対する AUROC）

| 信号 | JVNV 150 | ReazonSpeech 100 |
|---|---|---|
| ASR のトークン対数確率 | 0.688 | 0.576 |
| LFM2.5-230M の驚き度（認識文を 1 回順伝播） | 0.700 | 0.614 |
| **両方の組み合わせ（順位の和）** | **0.759** | **0.620** |

- LM の驚き度は ASR 確信度と同程度の情報を持ち、**組み合わせると検出が良くなる**（JVNV 0.69 → 0.76）。
- コストは RTF 0.0045（230M、1 スレッド、この機械）。目標機でも約 0.02。350M は 0.0066。

### 書き換えによる最終 CER（自動適用した場合）

| モデル | コーパス | なし | 文全体を書き換え | 怪しい区間だけ書き換え |
|---|---|---|---|---|
| 230M | JVNV | 10.82% | 11.20%（直った 3 / 壊れた 11） | 11.60%（6 / 20） |
| 230M | ReazonSpeech | 5.33% | 6.56%（0 / 10） | 6.80%（2 / 13） |
| 350M | JVNV | 10.82% | 11.81%（3 / 17） | 12.33%（2 / 19） |
| 350M | ReazonSpeech | 5.33% | 8.49%（1 / 18） | 7.03%（1 / 13） |

**どの組み合わせでも CER は悪化**した（かな読みの近さで書き換えを制限しても）。音声を聞けない LLM は、
感嘆詞・言い淀み・固有名詞を「直して」しまう。実例では、書き換えの代わりに文の説明を返すこともあった。
書き換えの所要時間は 230M で 1 回 0.63 秒（RTF 0.067）、350M で 1.3 秒（RTF 0.14）。

### 製品に入れた形（REFACTOR C1 / C2）

- **自動では書き換えない。** オプション `correction_suggest=1` で、確信度の低い文字（`llm_low_logprob`、既定を −1.0 → −0.5 に変更）を
  含む確定だけを、共有の LLM ワーカー（`LlmWorker`、llama-server）で書き換え案にし、`ASR_EVENT_CORRECTION`（11）で出す。
  確定そのものは変えない。ユーザが受け入れた語はホットワードへ（ASR_PATH_PLAN §4）。
- 書き換え案は、文字の 30% を超えて変えるもの（説明文など）を捨てる。
- モデルは `correction_model`（既定 `models/correction/correction.gguf`）か `$ASR_CORRECTION_GGUF`。
- 整形（polish）も同じワーカーに載せ替え、Linux でも動くようにした。

### 次の候補

1. 検出に LM の驚き度を足す（AUROC 0.69 → 0.76）。C++ から驚き度を取るには llama.cpp のライブラリ組み込みか
   llama-server のプロンプト確率出力が必要（今の llama-server API は生成トークンの確率だけ）。
2. 書き換えではなく「辞書・ホットワード候補の並べ替え」に LLM を使う（候補は音から来るので読みが外れない）。
