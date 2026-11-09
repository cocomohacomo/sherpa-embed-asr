# Phase 23 — 残課題解消とパラメータ最適化

Phase 22 でキャッシュヒットは出たが RTF は僅かに悪化し、FindTurnCut の
ポーズ中心窓と Plan の hop 格子がまだ食い違っていた。本段はその整合と、
JVNV ゲート上の閾値スイープで fair DER / RTF を改善する。

## 施策

1. **FindTurnCut → Plan hop 格子**（ネイティブ＋Python 同型）  
   ターン確定の類似度を `c±win` ではなく、`change_window_sec` /
   `change_hop_sec` の ContextWindows（左右各最大 2）の平均コサインで判定。
   埋め込みキーが LabelSegment/Plan と一致し、キャッシュが効く。
2. **段階スイープ**（`scripts/phase23_param_sweep.py`）  
   A cache → B `change_threshold` → C `relabel_absorb_share` → D trunk。  
   ゲート: fair DER 悪化 ≤ +0.005、CER 悪化 ≤ +0.002（認識単位は不変）。
3. **trunk ORT API**  
   `GetApi(24)` を先に試し、ヘッダの API 28 要求によるログを抑止。

## 目標機実測（2026-11-09 JST、i5-10310U）

JVNV 会議 6 本・CPU・`parallel_workers=1`。

### Stage A — キャッシュ（host, change=0.40, absorb=0.08）

| 条件 | e2e RTF（時間加重） | fair DER（時間加重） | hits |
|---|---|---|---|
| cache ON | **0.3209** | 0.0938 | **84** |
| cache OFF | 0.3273 | 0.0938 | 0 |

→ ヒット 84、ON の方が速い。**cache 既定 ON を維持**（Phase 22 の RTF 逆転を解消）。

### Stage B/C — 閾値

| ラベル | change | absorb | fair DER_w | RTF_w |
|---|---|---|---|---|
| A 基準 | 0.40 | 0.08 | 0.0938 | 0.3209 |
| B_chg_0.38 | 0.38 | 0.08 | 0.0903 | 0.3133 |
| **B_chg_0.45** | **0.45** | 0.08 | **0.0691** | 0.3257 |
| **C_abs_0.12** | **0.45** | **0.12** | **0.0678** | 0.3257 |

meet00 の fair DER が 0.212 → 0.046 など、高い閾値で過分割が減った。

### Stage D — trunk

RTF_w **0.2915** だが fair DER_w **0.0891**（ホスト最良より悪化）。  
既定は **host** のまま。

### 採用設定（`configs/asr_diarization_der.json`）

```json
"change_threshold": 0.45,
"relabel_absorb_share": 0.12,
"embed_cache": true
```

| 指標 | Phase 22 付近 | Phase 23 採用 |
|---|---|---|
| fair DER_w | ≈0.0915–0.0938 | **0.0678** |
| e2e RTF_w | ≈0.320 | 0.326 |
| embed hits | 11 | **84** |

## ReazonSpeech CER（2026-11-09 JST）

Phase 21 と同じ 400 発話（`.cache/reazon_test`、雑音なし、話者分離 ON、
`parallel_workers=1` / `num_threads_asr=2`）。

| 条件 | 文字 CER | RTF |
|---|---|---|
| Phase 21 既定 | 12.65% | 0.331 |
| **Phase 23**（change=0.45, absorb=0.12, hop FindTurnCut） | **12.77%** | **0.322** |

CER 差（23 − 21）は **+0.0012**。ゲート（悪化 ≤ +0.002）を通過。

## 成果物

- `src/diarization.cpp` / `include/.../diarization.hpp` — FindTurnCut hop 格子
- `python/.../diarization/change.py` — 同型
- `src/campplus_trunk.cpp` — ORT API 24 優先
- `scripts/phase23_param_sweep.py`
- `.cache/eval_gate/phase23_sweep.json` / `phase23_best.json`

## 残課題

- trunk 既定化 / RTF&lt;0.2 → [PHASE24_RTF_UNDER_02.md](PHASE24_RTF_UNDER_02.md)
- flush 時 ERes2NetV2（履歴に PCM が無く埋め込み再計算が必要。大きい変更）
- INT8 埋め込みは Phase 21 どおり製品外
