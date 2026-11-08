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
 "punctuation_wall_sec":...,"segments":...,"embed_calls":...,"embed_cache_hits":...,
 "seg_calls":...,"seg_skips":...}
```

## P3（実装済み）: diar ∥ ASR 並行化

`asr_unit=segment` のとき、C++ `FinalizeAudio` が **LabelSegment と全区間 ASR を別スレッドで重ねる**
（Python `_ParallelFinalizer.segment_future` と同じ）。ピースが 1 つでもその ASR 結果を再利用する。

- 設定: `diarization.asr_parallel` / native `diar_asr_parallel`（既定 `true`）
- 認識器と埋め込み抽出器は別 ORT セッション。結果は直列時と同一であるべき（イベント一致テストで確認）

## P2（opt-in）: CAM++ 共有トランク

Phase 20 の `embedder=ort`（pip ORT・別 fbank）とは別物。製品ホストは **sherpa 同梱の
`libonnxruntime.so`（1.28.x）** と vendored C API ヘッダ、`kaldi-native-fbank`
（`snip_edges=false`, `high_freq=-400`, 大域平均）で trunk/head を動かす。

```bash
python scripts/split_campplus_trunk.py \
  --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --out-dir models/campplus_split --check

# ビルド後
./build/campplus_trunk_smoke
```

| 設定 | 既定 | 意味 |
|---|---|---|
| `diarization.embed_backend` | `host` | `trunk` で共有トランク経路 |
| `diarization.trunk_model` | `models/campplus_split/campplus_trunk.onnx` | fbank → (1,512,T/2) |
| `diarization.head_model` | `models/campplus_split/campplus_head.onnx` | stats+dense → 192-d |
| `diarization.embed_trunk_share` | `true` | Plan で発話全体 1 回 trunk＋窓 crop |

- `Embed()` / 可変長ピース: 窓ごとに trunk+head（同一 fbank 上ではフル CAM++ と一致）
- Plan の固定窓: `embed_trunk_share=true` なら 1 trunk + crop（per-window との cos ≈ 0.97）
- 既定は `host` のまま。DER/閾値の再キャリブ後にのみ既定化を検討

ビルド: `SHERPA_EMBED_ASR_WITH_TRUNK=ON`（既定）かつ sherpa 横の `libonnxruntime` が必要。

## E4 微修正

`seg_overlap` と `seg_aizuchi` が両方オフのとき segmentation-3.0 を呼ばない。

## P4: segmentation 間引き + CAM++ INT8（opt-in 準備）

### R4 — 変化点なし区間の間引き

Plan が話者変化カットを出さず **span が 1 本**のとき、segmentation-3.0 を飛ばす。

| 設定 | 既定 | 意味 |
|---|---|---|
| `diarization.seg_skip_no_change` | `true` | 無変化なら seg スキップ。`false` で常時実行 |

計測: `asr_engine_stats_json` の `seg_calls` / `seg_skips`。

```bash
./build/seg_skip_smoke
# → ok skips=… calls_off=…
```

**ゲート（目標機）**: fair DER 悪化 ≤ +0.005、Reazon CER +0.002 以内。悪化したら `seg_skip_no_change=false`。

### R5 — CAM++ INT8（準備）

動的量子化スクリプトのみ（QInt8、~28 MB → ~8.6 MB）。fp32 との cos ≈ 0.89
のため **opt-in**。製品既定の埋め込みは fp32 のまま。DER / 閾値の再キャリブ必須。

```bash
python scripts/quantize_campplus_int8.py \
  --model models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx \
  --out models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.int8.onnx \
  --check
# 利用時: diarization.embedding_model=...int8.onnx
```

## 目標機実測（2026-11-09 JST）

この PC（Intel Core i5-10310U、4 コア / 8 スレッド、メモリ 7.8 GiB）で
`ec00fb3` の Release DLL を `provider=cpu` で測った。
設定は `configs/asr_diarization_der.json`、`parallel_workers=1`、
`num_threads_asr=2`。会議の話者数は RTTM のラベル数。
fair DER は `score_fair_final`（発話詰め参照 + collar 0.25 + flush の振り直し）。

Windows ビルドは `embed_cache_smoke` / `seg_skip_smoke` を作らない
（C++ シンボルを DLL から出していない）。カウンタは `asr_engine_stats_json`。
共有トランクは sherpa の `onnxruntime.lib` が `bin/` にあり、CMake が
`lib/` だけを見るため、このビルドでは未リンク（`embed_backend` は `host`）。
INT8 は既定外のため未計測。

### JVNV 会議 6 本（seed=42、合計 699.4 秒）

| 条件 | e2e RTF（時間加重 / 最大） | fair DER（時間加重 / 最大） | embed calls / hits | seg calls / skips |
|---|---|---|---|---|
| Phase 21 既定（cache ON、seg_skip ON） | **0.352 / 0.386** | **0.0915 / 0.197** | 763 / **0** | 12 / 158 |
| `embed_cache=false` | 0.326 / 0.360 | **0.0915 / 0.197** | 763 / 0 | 12 / 158 |
| `seg_skip_no_change=false` | 0.486 / 0.505 | 0.0915 / 0.197 | 778 / 0 | 170 / 0 |

- cache ON/OFF で fair DER と確定文字数は 6 本とも一致。ヒットは 0 のまま。
  窓の再利用は起きておらず、RTF は ON の方が約 +0.026（探索の分）。
- seg_skip ON で e2e RTF は 0.486 → 0.352。
- fair DER の時間加重差（ON − OFF）は **+0.00001**。ファイル差は
  meet03 **+0.011**、meet02 **+0.006**、meet05 **−0.019**、ほかは ±0.0002 以内。
  セットの時間加重はゲート（悪化 ≤ +0.005）の内側。最悪ファイルは外れる。

### ReazonSpeech test（400 発話、38.4 分、雑音なし、話者分離 ON）

datasets-server の rows API は 502 だった。Hub の parquet（5,263 行）から
`fetch` と同じ offset/block（20 発話 × 20 か所）で切り、合計 38.4 分は
従来の公式セットと一致する。採点は `python -m sherpa_embed_asr.eval corpus run`
（Python。seg_skip の既定は DLL と同じ）。

| 条件 | 文字 CER | RTF |
|---|---|---|
| Phase 21 既定 | **12.65%** | **0.331** |
| `seg_skip_no_change=false` | 13.62% | 0.458 |

CER 差（ON − OFF）は **−0.0097**。ゲート（悪化 +0.002 以内）は通過し、
悪化ではなく改善。既定 `seg_skip_no_change=true` は維持する。

### P2 trunk と CAM++ INT8（同じ 6 本、2026-11-09 JST）

trunk を測るため、Windows では `bin/onnxruntime.lib` をリンクし、
`CreateSession` のワイドパスと ORT API 24（この PC の DLL は 1.24.1。
ヘッダは 28 を要求し、無いので 24 に戻す）でビルドした。
分割モデルのランダムフレーム一致は max 誤差 0。
INT8 は QInt8 で 8.6 MB、ランダム fbank の cos(fp32, int8)=0.893。
比較の host は同じ DLL の `embed_backend=host`。

| 条件 | e2e RTF（時間加重 / 最大） | fair DER（時間加重 / 最大） | 対 host の DER 差 |
|---|---|---|---|
| host（同じ DLL） | 0.314 / 0.352 | **0.0915 / 0.197** | — |
| `embed_backend=trunk` | **0.273 / 0.281** | **0.0886 / 0.197** | **−0.0029** |
| `embedding_model=*.int8.onnx` | 1.822 / 1.975 | 0.1286 / 0.315 | +0.037 |

- trunk は 6 本とも host より速い。時間加重 fair DER は改善。
  ファイル差の悪化最大は meet02 **+0.013**（meet05 は −0.028）。
  既定は host のまま。閾値を触らずに既定化しない。
- INT8 は RTF が約 6 倍になり、meet05 の fair DER が 0.104 → **0.315**。
  ゲート（DER 悪化 ≤ +0.005）は不通過。製品の埋め込みは fp32 のまま。
- どちらも embed cache のヒットは 0。Reazon CER は未計測
  （corpus は Python で trunk を通らない。INT8 は 38 分の音声で RTF 1.8）。

## 次段

- 埋め込みキャッシュのヒット修正 → [PHASE22_EMBED_CACHE_HITS.md](PHASE22_EMBED_CACHE_HITS.md)
- trunk を既定にするなら、meet02 の +0.013 を見て閾値を再キャリブし、ネイティブ経路で Reazon CER を取る
- INT8 は速度も DER も不通過。量子化方式を変えない限り製品にしない
- P5: 識別層（C3–C5）/ P6: flush 時のみ ERes2NetV2
