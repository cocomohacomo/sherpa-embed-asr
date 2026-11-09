# Phase 24 — e2e RTF &lt; 0.2

目標機（i5-10310U）のネイティブ経路で **時間加重 e2e RTF &lt; 0.2**、
できれば **全ファイル &lt; 0.2**。DER は Phase 23 ホスト最良を優先しつつ、
RTF を優先する場合は trunk share を採る。

## ボトルネック（Phase 23 計測の再解釈）

`parallel_workers=1` + `asr_unit=piece` だと e2e ≈ 0.32。内訳は概ね
ASR ≈ 0.12–0.13、LabelSegment ≈ 0.07–0.11、残り（FindTurnCut / VAD 等）≈ 0.08。
trunk 単体では ≈ 0.27 までしか下がらず、**0.2 には足りない**。

## 施策

| 施策 | 効果 |
|---|---|
| `asr_unit=segment` + `diarization.asr_parallel` | LabelSegment と発話全体 ASR を重ねる（P3） |
| `parallel_workers=3` | 確定ワーカー 1 本で次発話の push とオーバーラップ |
| `embed_backend=trunk` + `embed_trunk_share=true` | Plan 窓を 1 trunk + crop |
| `turn_commit_interval_sec=0.5` | FindTurnCut ポーリング半減（旧 0.25 固定） |
| EmbedWindows 空クロップ → per-window `Embed` フォールバック | share 品質の穴埋め |

既定（`config_schema.json` / `asr_diarization.json`）を上記に更新。
trunk ONNX が無いときは従来どおり host CAM++ にフォールバック。

## 目標機実測（2026-11-09 JST）

JVNV 会議 6 本・CPU・`emit_partials=false`。

| 条件 | fair DER_w | RTF_w | RTF_max |
|---|---|---|---|
| Phase 23（pw=1, piece, host） | 0.068 | 0.326 | 0.36 |
| pw=3, segment, host, interval=0.5 | **0.066** | **0.185** | 0.202 |
| **pw=3, segment, trunk+share**（採用） | 0.086 | **0.163** | **0.177** |
| trunk share なし | 0.066 | 0.186 | 0.207 |

- **採用**: trunk+share。全ファイル RTF &lt; 0.2。
- meet00 の fair DER は host 0.05 台 → trunk share で ≈0.22。時間加重は
  0.066 → 0.086（Phase 20 の DER&lt;0.2 ゲート内。Phase 23 比は +0.020）。
- DER 最優先なら `embed_backend=host`（RTF_w はなお &lt; 0.2、max は ≈0.20）。

## 成果物

- 既定: `asr_unit=segment`, `parallel_workers=3`, `embed_backend=trunk`,
  `turn_commit_interval_sec=0.5`
- `scripts/phase24_*.py`, `.cache/eval_gate/phase24_*.json`
- `pack_distro.ps1` が `models/campplus_split/{trunk,head}.onnx` を同梱

## ReazonSpeech CER（2026-11-09 JST）

Phase 21 と同じ 400 発話（雑音なし、`asr_diarization_der.json`）。

| 条件 | 文字 CER | RTF |
|---|---|---|
| Phase 21 | 12.65% | 0.331 |
| Phase 23 | 12.77% | 0.322 |
| **Phase 24** | **12.28%** | **0.130** |

CER は悪化ではなく改善（ゲート +0.002 以内は余裕で通過）。

## 残課題

- trunk share の meet00 DER（crop≈0.97 cos の境界効果）を host 並みに戻す
- C++ の発話プール（Python `parallel_workers`&gt;1 相当）でさらなる RTF
- flush 時 ERes2NetV2 / INT8 埋め込みは引き続き見送り
