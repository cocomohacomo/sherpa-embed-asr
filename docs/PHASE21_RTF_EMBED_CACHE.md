# Phase 21 — RTF: セッション埋め込みキャッシュ（P0 / P1）

RTF / CER 改善リファクタの第 1 段。DER は変えない前提で、話者分離の
**窓埋め込みの再計算**を減らす。

## ゲート（この段）

| 項目 | 条件 |
|---|---|
| 正しさ | `embed_cache_smoke` 成功。キャッシュ ON/OFF で埋め込みベクトル一致 |
| 回帰 | 既存 `python/tests/test_diarization_*.py`・native ABI 系が通る |
| 計測 | `asr_engine_stats_json` に `embed_calls` / `embed_cache_hits` |
| CER | 変更なし（認識単位・閾値は触らない） |

## 実装

| 項目 | 内容 |
|---|---|
| キー | 絶対サンプル開始位置 `abs_start` + 窓長 `n` |
| 共有 | `FindTurnCut`（`stream_origin` = リング位置）と `Plan` / `LabelSegment` / 一部 `ApplySegmentation` |
| 無効化 | `diarization.embed_cache=false`、または `Reset` / 古い絶対位置の prune |
| 上限 | `diarization.embed_cache_max`（既定 512）。超過時は最古のキーから削除 |

## 期待効果

- ライブ: `MaybeTurnCommit` が 0.25 s ごとに同じポーズ近傍を再埋め込みしていた分を削減
- 確定後: 同じ 1.5 s 窓が `LabelSegment` の変化点検出で再利用される（`turn_commit_window_sec` と `change_window_sec` はどちらも既定 1.5）
- 目標機の合算 RTF を大きく動かす本体は次段（共有トランク / diar∥ASR）。本段は安全な土台

## 確認

```bash
cmake --build build -j
./build/embed_cache_smoke
# → ok calls=… hits=… size=… pieces=…
```

`asr_engine_stats_json` 例:

```json
{"audio_sec":...,"asr_wall_sec":...,"diarization_wall_sec":...,
 "punctuation_wall_sec":...,"segments":...,"embed_calls":...,"embed_cache_hits":...}
```

## P3（実装済み）: diar ∥ ASR 並行化

`asr_unit=segment` のとき、C++ `FinalizeAudio` が **LabelSegment と全区間 ASR を別スレッドで重ねる**
（Python `_ParallelFinalizer.segment_future` と同じ）。ピースが 1 つでもその ASR 結果を再利用する。

- 設定: `diarization.asr_parallel` / native `diar_asr_parallel`（既定 `true`）
- 認識器と埋め込み抽出器は別 ORT セッション。結果は直列時と同一であるべき（イベント一致テストで確認）

## P2（準備のみ・製品未結線）: CAM++ 共有トランク

フル結線には学習時 fbank＋ORT 二重経路が要る（OED 計画 B/E1）。Phase 20 で `embedder=ort` は
製品ホストでは無視と決めたため、本段では **分割スクリプトだけ**置く。

```bash
python scripts/split_campplus_trunk.py \
  --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --out-dir models/campplus_split --check
```

`campplus_trunk.onnx`（〜stats 直前）と `campplus_head.onnx`（stats+dense）を出す。エンジンへの結線は次段以降。

## E4 微修正

`seg_overlap` と `seg_aizuchi` が両方オフのとき segmentation-3.0 を呼ばない。

## 次段

- P2 結線（fbank フロント＋トランク共有、opt-in ゲート後）
- P4: 変化点なし区間の segmentation 間引き（DER ゲート付き）/ CAM++ INT8
