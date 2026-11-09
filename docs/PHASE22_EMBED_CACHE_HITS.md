# Phase 22 — 埋め込みキャッシュを実際に当てる

Phase 21 P0/P1 のセッション埋め込みキャッシュは、目標機で **ヒット 0** のままだった
（`docs/PHASE21_RTF_EMBED_CACHE.md`）。本段はその原因を直し、FindTurnCut → Plan の
再利用で埋め込み回数を減らす。

## 原因

| 経路 | 窓のキー |
|---|---|
| `FindTurnCut` | ポーズ中心 `c` の前後 1.5 s（20 ms フレーム格子） |
| `Plan`（`change_cut=pause_only`） | `change_hop_sec`（既定 0.75 s）格子の開始位置 |

キーが一致しない。加えて `after` が同じポーズの再走査を止めるので、
0.25 s ごとの「同じポーズの再埋め込み」もそもそも起きない。

## 施策

`FindTurnCut` がポーズを見たとき、`SeedPlanWindows` でその付近の
**hop 格子窓**をキャッシュへ入れる（`change_window_sec` / `change_hop_sec`）。
確定後の `LabelSegment` / `Plan` が同じ絶対サンプルキーでヒットする。

- 設定変更なし（`embed_cache` 既定 ON）
- 認識・閾値は触らない。CER 不変、fair DER 悪化 ≤ +0.005

## ゲート（目標機）

| 項目 | 条件 |
|---|---|
| 正しさ | `embed_cache_smoke` の Seed 二回目で hits 増加 |
| 計測 | JVNV 会議 6 本で `embed_cache_hits` > 0、e2e RTF ≤ Phase 21 既定 |
| DER | 時間加重 fair DER 悪化 ≤ +0.005 |
| CER | Reazon は変更なし前提（認識単位を触らない） |

## 確認

```bash
cmake --build build -j
./build/embed_cache_smoke
# → … seed_calls=… seed_hits=…
```

## 目標機実測（2026-11-09 JST、i5-10310U）

同じ JVNV 会議 6 本・`asr_diarization_der.json`・CPU。カット時だけ
`ContextWindows` 相当（左右各最大 2）をシード。

| 条件 | e2e RTF（時間加重 / 最大） | fair DER（時間加重） | embed calls / hits |
|---|---|---|---|
| Phase 22（cache ON） | 0.320 / 0.351 | **0.0915** | 826 / **11** |
| `embed_cache=false` | **0.312 / 0.344** | **0.0915** | 763 / 0 |

- ヒットは出た（6 本中 5 本。meet02 のみ 0）。DER・文字は ON/OFF 一致。
- 時間加重 RTF は ON の方が約 **+0.008**。シード分の呼び出し増が、Plan での再利用を上回る。
  ターン確定が少ない会議では得が小さい。
- Phase 21 既定（ヒット 0・RTF≈0.35）よりは速い。`embed_cache` 既定は ON のまま
  （正しさ優先。RTF を優先するなら `false`）。

## 残課題

- FindTurnCut を Plan hop 格子に揃える → [PHASE23_SPEC_OPTIMIZE.md](PHASE23_SPEC_OPTIMIZE.md) で対応
- trunk 既定化 / flush 時 ERes2NetV2（続きは Phase 23 残課題）
