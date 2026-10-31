# Phase 8 — DER 品質（過分割抑制）

## 選定理由

Phase 7 で合算 RTF&lt;1 は達成済み。製品ギャップ最大は **dialogue01 の過分割**
（ref 2 話者 / hyp 17・DER≈0.59）。Phase5 硬化・配布締めより DER を先に直す。

ASR provider 既定は引き続き **CPU**。OpenVINO 本番化は Phase 6 打ち切りのまま。

## ゴール

オンライン話者クラスタの過分割を抑え、suite `dialogue01_180s` の DER を
改善しつつ **合算 RTF&lt;1** を維持する。

## 成功条件（数値）

| # | 条件 | ゲート |
|---|------|--------|
| 1 | dialogue01 DER (all) | **&lt; 0.50**（Phase7 基準 ≈0.593） |
| 2 | dialogue01 hyp speakers | **≤ 6**（基準 17・ref=2） |
| 3 | 合算 RTF (`rtf_combined`) | **&lt; 1.0**（speech ベース） |
| 4 | 合成 fixture | 配線維持・hyp speakers ≈2・合算 RTF&lt;1 |
| 5 | ASR default | `provider=cpu` のまま / diarization 既定 OFF |
| 6 | 回帰 | `python -m unittest`（der / cer soft-cap）が通る |

## 実装方針

1. **gap-fill バグ修正** — `best_i < 0` 条件で sticky がほぼ死んでいた
2. **sticky 類似度** — 短ギャップ内は低いバーで直前話者を継続
3. **既定閾値の緩和** — `similarity_threshold` を下げ、作成を抑制
4. **soft_cap** — 弱プロトタイプの近傍マージを早めに発火（任意チューニング）

## スコープ外

- suite community-1 / pyannote 完全互換
- CC BY-NC suite WAV の git 同梱
- OpenVINO default-on
- Phase5 配布締め（次候補）

## 計測

```powershell
cd D:\DX\asr-sherpa-lfm
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'

C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --provider cpu --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_suite_dialogue01_phase8.json

C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav testdata\fixtures\multi_spk_synth_16k.wav `
  --rttm testdata\fixtures\multi_spk_synth_16k.rttm `
  --root . --provider cpu --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_multi_spk_synth_phase8.json
```

スイープ: `scripts/phase8_der_sweep.py`（ローカル suite 参照・結果は `benchmark_out/`）。

## Phase7 基準（CPU・2026-10-31）

| 対象 | DER | hyp speakers | rtf_combined |
|------|-----|--------------|--------------|
| dialogue01_180s | 0.593 | 17 | 0.303 |
| multi_spk_synth | 0.883 | 2 | 0.447 |

## 結果（Phase8・CPU・2026-10-31 laptop）

既定: `similarity=0.35` / `sticky=0.20` / `gap=2.5s` / `soft_cap=12` + sticky バグ修正。

| 対象 | DER | hyp speakers | rtf_combined | ゲート |
|------|-----|--------------|--------------|--------|
| dialogue01_180s | **0.351**（基準 0.593） | **2**（基準 17） | **0.368** | DER / speakers / RTF **pass** |
| multi_spk_synth | 0.883 | 2 | 0.404 | 配線維持・RTF **pass** |

JSON: `benchmark_out/der_suite_dialogue01_phase8.json` /
`benchmark_out/der_multi_spk_synth_phase8.json`（gitignore）。

## suite vs embedding（dialogue01_180s・CPU・2026-10-31）

同一音声・同一 suite フレーム DER。WAV はローカル CC BY-NC（同梱しない）。

| 経路 | DER | hyp spk | diar wall | RTF（寄与） | 合算 RTF&lt;1 |
|------|-----|---------|-----------|-------------|--------------|
| suite diar-only（全長 1 回） | **0.120** | 2 | **13.4 s** | **0.074** | pass |
| suite diar-only（30 s 切片） | **0.120** | 2 | **9.9 s** | **0.055** | pass |
| 本リポ embedding Phase8 E2E | 0.351 | 2 | 39.3 s（寄与） | 合算 **0.378** | pass |
| suite official pyannote（参照） | 0.107 | 2 | 355 s | 1.97 | **fail** |

計測 JSON: `benchmark_out/compare_suite_vs_embedding_diar.json` /
`cmp_suite_diar_*.json` / `der_suite_dialogue01_phase8_rerun.json`。

### 採用結論

| 案 | 判定 | 根拠 |
|----|------|------|
| **呼び出し統合**（バッチ／ファイル） | **採用（opt-in）** | suite が diar 単独で速い・DER 良。`der_eval --backend suite` + `suite_batch_diarizer`。`WHISPER_DIARIZATION_SUITE_ROOT` 必須。製品既定は embedding のまま |
| アルゴリズム移植（community-1 ONNX） | **見送り** | モデル配布・依存が重い。distro に community-1 を載せない方針と衝突 |
| 設定寄せのみ | **不十分** | アーキが違う（segmentation 窓 vs ASR 区間 embedding）。Phase8 閾値では DER 0.35 止まり |

製品方針: **ライブ／既定 = embedding**（合算 RTF&lt;1 維持・suite 非依存）。**バッチ品質が要るときだけ suite 呼び出し**。

確認:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'
C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --backend suite --regions `
  --json-out benchmark_out\cmp_suite_diar_full.json
C:\py311\python.exe scripts\compare_suite_vs_embedding_diar.py
```

## 残課題

- ~~実会議 JA 多話者での再チューニング~~ → **Phase 9**
  （[PHASE9_JA_MEETING_DER.md](PHASE9_JA_MEETING_DER.md); 閾値変更なしで dialogue01 再確認）
- suite バッチ呼び出しの製品フラグ／UI 配線（現状は `der_eval --backend suite` スパイク）
- Phase5 硬化 / 配布締め
- ユーザー実会議 WAV+RTTM 到着後の本番 DER 再記録
