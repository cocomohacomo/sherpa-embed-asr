# Phase 25 プラン — 文脈補正とリアルタイムユーザフィードバック

検討メモの確定版。実装は本ドキュメントの段階ゲートを満たしてから進める。
前提: Phase 24 で e2e RTF_w ≈ 0.16（目標機）。追加段の予算は **ホットパス RTF ≤ 0.01**。

関連: [LLM_INTERFACE.md](LLM_INTERFACE.md)、[DICTIONARY.md](DICTIONARY.md)、
[PHASE4_LLM_POLISH.md](PHASE4_LLM_POLISH.md)、[PHASE18_CONVERSATIONAL_PUNCT_BENCH_DICT.md](PHASE18_CONVERSATIONAL_PUNCT_BENCH_DICT.md)。

---

## 1. 目的

| テーマ | 目的 |
|---|---|
| A. 文脈付き分かち書き／境界補正 | ASR 後の語境界・表記を軽量モデル＋辞書で直す（RTF ≤ 0.01） |
| B. リアルタイム補正フィードバック | 低確信度スパン × ホットワード／辞書近似距離で、ユーザに候補を出す |

真の音素 ASR は導入しない。Zipformer の **トークン logprob** と辞書の **読み／あいまい距離** で近似する。

---

## 2. 現状（使える／使えない）

| 信号 | 状態 | 備考 |
|---|---|---|
| 音素確信度 | **無し** | cjkchar デコーダ。phoneme 層なし |
| トークン logprob | **有り** | `ys_log_probs` → `AsrToken.logprob` |
| 低信頼スパン | **有り** | `llm_context.confidence.low`（`llm.low_logprob`、既定 −1.0） |
| トークン時刻 | **有り（final）** | `tokens[].t` / `char_times`。partial には未露出 |
| ホットワード | **有り** | 辞書 → `modified_beam_search`。距離は非公開 |
| あいまい置換 | **有り（内部）** | カタカナ edit distance（≥4 字、1〜2 編集）。一意時のみ自動適用 |
| `dictionary_edits` | **有り** | alias / reading / fuzzy の適用結果のみ |
| n-best | **無し** | `max_active_paths` はビーム幅のみ |
| 分かち書き段 | **無し** | MeCab/Sudachi/Vaporetto 未使用 |
| 句読点ログ線形 | **有り** | C++ ≈ 0.07 ms/発話 |
| polish LLM | **任意・非同期** | ホットパス外（RTF 対象外） |

ホストは LLM／UI の修正をエンジンに返さない（`llm_context` は出力専用）。採用語は辞書更新で次回以降に効かせる。

---

## 3. 信号の定義（実装契約）

### 3.1 スパン不確かさ（「音素確信度」の代替）

\[
u(S) = -\operatorname{agg}_{i \in S}(\mathrm{logprob}_i)
\]

`agg` は当面 `min`（厳しめ）または `mean`。閾値は `llm.low_logprob` と共用／別ノブ可。

### 3.2 ホットワード近似距離

スパン \(S\) のかな／カタカナ（`reading` 部分またはホスト G2P）と、辞書の
`term` / `reading` / `aliases` との編集距離 \(d\)。

候補スコア（案）:

\[
\mathrm{suggest}(c \mid S) = w_u\, u(S) + w_d\, e^{-d/\tau} + w_b\,\mathrm{boost}(c)
\]

- 現行 fuzzy: 最良が **一意** のときだけ自動置換。  
- UI: **top-k**（距離・スコア付き）を必ず返す。同距離は並べてユーザ選択。

### 3.3 イベント案（新規または `llm_context` 拡張）

```json
{
  "type": "correction_suggest",
  "id": 2,
  "schema": "sherpa-embed-asr.correction-suggest/1",
  "spans": [
    {
      "start": 12,
      "end": 14,
      "raw": "くばね",
      "mean_logprob": -1.4,
      "min_logprob": -2.1,
      "candidates": [
        {"term": "Kubernetes", "reading": "くばねてぃす", "distance": 1, "score": 0.82, "kind": "fuzzy"}
      ]
    }
  ]
}
```

`start`/`end` は `raw_text` のコードポイント範囲（`confidence.low` と同規約）。

---

## 4. アーキテクチャ

```
Decode (ys_log_probs + hotwords beam)
  → Post (punct + dictionary Apply)
  → final
  → llm_context（既存）
  → [A] 同期・RTF≤0.01: 境界ログ線形 / 辞書 / 任意 Vaporetto
  → [B] correction_suggest（low × dict distance → top-k）
  → UI: 下線 + チップ + accept/reject
  → 採用語 → terms 追記 / boost（次回 Init または動的再構築は別調査）
  → [C] polish LLM 非同期（深い言い回し補正、RTF 外）
```

---

## 5. 段階計画

### Phase 25α — 候補露出（必須・小）

| 項目 | 内容 |
|---|---|
| 内容 | fuzzy／読み照合の **距離と top-k** を `llm_context` または `correction_suggest` で公開 |
| 自動置換 | 現行どおり一意時のみ（挙動互換） |
| UI | final 直後の下線＋候補チップ（ベンチ or ホスト） |
| ゲート | 追加 RTF ≤ 0.01（p95）、CER 悪化 ≤ +0.002、候補 top-1/3 ヒット率を記録 |

### Phase 25β — 境界ログ線形＋直前文脈（中）

| 項目 | 内容 |
|---|---|
| 内容 | 句読点と同型の境界モデル（なし／語境界／、／。／？）＋直前 final 末尾 N 字 |
| 任意 | Vaporetto 等で表示用 wakati フィールド（文字は書き換えない） |
| ゲート | 同上 + 境界 F1 改善（ドメインセット） |

### Phase 25γ — partial ライブ確信度（中）

| 項目 | 内容 |
|---|---|
| 内容 | partial に `{text, tokens[{text,t,logprob}]}`（または低信頼時のみ） |
| UI | 発話中の仮下線。final で確定 |
| ゲート | partial 経路の追加 RTF ≤ 0.01、イベントサイズ上限 |

### Phase 25δ — 選択的小型 ONNX（任意・大）

| 項目 | 内容 |
|---|---|
| 内容 | 低信頼スパンだけ文字レベル修正 ONNX |
| 条件 | α/β で不足なときのみ。全文 BERT／同期 LLM は禁止 |

### やらないこと

- ホットパスでの 1–3B polish 同期実行  
- 音素アライナ／第二 ASR の製品既定化  
- n-best 全文の常時露出（必要なら別プラン）  
- CAM++ INT8 埋め込みの再燃（Phase 21 どおり製品外）

---

## 6. 計測・ゲート

| 指標 | 条件 |
|---|---|
| `correction_wall_sec` / `wakati_wall_sec`（新設） | 音声長比 **RTF ≤ 0.01**（平均・p95） |
| 文字 CER（Reazon ゲート） | 悪化 ≤ +0.002 |
| e2e RTF（JVNV） | Phase 24 の &lt; 0.2 を維持 |
| 候補品質 | top-1 / top-3 ヒット、誤提示率、自動 fuzzy 誤爆 |
| 低信頼スパン | 適合率・再現率（人手 or 辞書オラクル） |

既存統計 `punctuation_wall_sec` とは分離して計上する。

---

## 7. 設定ノブ（予定）

| キー | 既定案 | 意味 |
|---|---|---|
| `llm.context` | 利用側 ON | 確信度証拠の前提 |
| `llm.low_logprob` | `-1.0` | 低信頼閾値 |
| `correction.suggest` | `false` → α 後 `true` 可 | 候補イベント |
| `correction.top_k` | `3` | 候補数 |
| `correction.max_distance` | fuzzy と同型 | 提示する最大編集距離 |
| `correction.auto_apply` | `true`（現行互換） | 一意 fuzzy の自動適用 |
| `wakati` / `turn_commit_interval_sec` 等 | β で追加 | 表示用・境界モデル |

---

## 8. リスク

| リスク | 緩和 |
|---|---|
| logprob 未校正 | ドメインで閾値スイープ。`confidence.low` 空なら UI 抑制 |
| ホットワード過強 | `boost` 抑制、短い語は距離ゲート厳格化（DICTIONARY の教訓） |
| 同距離複数候補 | 自動適用せず top-k 提示 |
| partial 帯域 | 低信頼時のみトークン列を載せる |
| 閉ループ無し | 採用はホスト辞書更新。動的 hotwords 再注入は sherpa API 調査後 |

---

## 9. 成果物（実装時）

- 本プランに沿ったイベント／スキーマ／C++・Python 同型  
- `docs/CONFIG.md`・`LLM_INTERFACE.md` 更新  
- ベンチ UI の下線＋チップ（任意）  
- `.cache/eval_gate/phase25_*.json` 計測ログ  

---

## 10. 推奨着手順

1. **25α**（候補距離の公開）— 依存が既存 fuzzy のみで最短  
2. ベンチで UI 試作し、誤提示率を見る  
3. 不足なら **25β**（境界モデル）  
4. ライブ体験が要るなら **25γ**  
5. なお不足なら **25δ** または非同期 polish 強化  

**判定**: 音素そのものは無いが、**token-logprob × 辞書編集距離** なら Phase 25α から製品フィードバックに足る。同期 LLM は使わず、深い文脈は polish 非同期に残す。
