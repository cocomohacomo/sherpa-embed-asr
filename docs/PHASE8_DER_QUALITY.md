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

## 残課題

- 実会議 JA 多話者での再チューニング（合成 DER は配線確認用のまま高い）
- バッチ後段 diarization（RTF 逼迫時の別案）
- Phase5 硬化 / 配布締め
