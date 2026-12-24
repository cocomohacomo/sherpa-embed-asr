# Phase 9 — 実会議 JA DER

## 選定理由

Phase 7–8 で suite 同式 DER・過分割抑制・合算 RTF&lt;1・バッチ suite opt-in は揃った。
残る製品ギャップは **実会議に近い JA 多話者**でのライブ embedding 妥当性の文書化。
実会議 WAV が手元に無い場合は、再配布可能な合成ミーティング + ローカル suite
（CC BY-NC・同梱しない）で同式計測し、実会議はユーザー提供手順で閉じる。

ASR provider 既定は引き続き **CPU**。OpenVINO は default-on にしない。
製品 diarization 既定は **embedding**。suite はバッチ opt-in のまま。

## ゴール

1. suite 同式 DER で JA 多話者（合成ミーティング + 可能な限り実会議／suite 対話）を測る
2. ライブ embedding の妥当性（話者数・DER・合算 RTF）を ADR に残す
3. 合算 RTF&lt;1 を維持し、必要なら閾値の**軽微**再調整のみ

## 成功条件（数値・成果物）

| # | 条件 | ゲート |
|---|------|--------|
| 1 | `docs/PHASE9_JA_MEETING_DER.md` | 本 ADR |
| 2 | 再配布可能な JA 多話者 fixture | `testdata/fixtures/ja_meeting_synth_16k.{wav,rttm,reference.json}` |
| 3 | 合成ミーティング embedding | 合算 RTF&lt;1・embedding 読込・hyp speakers が妥当（2–6 付近） |
| 4 | ローカル suite `dialogue01_180s` embedding | Phase8 継続: DER&lt;0.50・hyp≤6・合算 RTF&lt;1 |
| 5 | 同音声 suite バッチ | DER 良好・合算/diar RTF&lt;1（opt-in 確認） |
| 6 | ASR / 製品 default | `provider=cpu`・diar 既定 embedding・suite は opt-in |
| 7 | 実会議手順 | ユーザー WAV+RTTM（または turns JSON）手順を明記 |
| 8 | README Known gaps | Phase 9 反映 |

合成 fixture の絶対 DER は**品質ゲートではない**（配線・RTF・話者数の妥当性）。
製品品質の参照はローカル suite dialogue01 と、ユーザー実会議。

## 打ち切り条件

| 条件 | 対応 |
|------|------|
| 実会議 JA WAV が無い | 合成 + suite ローカル比較で完了扱い。実会議はユーザー提供 |
| 合算 RTF≥1 が閾値微調整でも解消しない | OV default-on にせず、Phase7 の RTF≥1 別案を残課題に |
| suite が未 checkout | `--skip-suite` で合成のみ。ADR にスキップを記録 |
| 合成 DER が高止まり | 許容（配線確認）。再チューニングは実会議到着後 |

## 資産方針

| 資産 | 方針 |
|------|------|
| `ja_meeting_synth_16k.*` | **同梱可**（自前合成） |
| suite `samples/multispk/` | **同梱しない**（IngCrowd・CC BY-NC）。`WHISPER_DIARIZATION_SUITE_ROOT` で参照 |
| ユーザー実会議 WAV/RTTM | repo 外。`benchmark_out/` に JSON のみ残す想定 |
| 巨大 ONNX / モデル | gitignore のままコミットしない |

## Fixture 生成

```powershell
cd D:\DX\sherpa-embed-asr
C:\py311\python.exe scripts\make_synth_fixtures.py --voices <声モデルのフォルダ>
# 任意: --repeats 2 --gap-sec 0.7
```

3 話者（A/B/C）・6 ターン・無音ギャップ。ピッチ／ゲイン差のみ（本物の話者 ID ではない）。

## 実会議（ユーザー提供）手順

1. 16 kHz mono PCM WAV を用意（例: `D:\meetings\ja_team_2026.wav`）
2. 参照をどちらかで用意:
   - RTTM（`SPEAKER` 行）、または
   - suite 互換 `reference.json`（`turns[].start/end/speaker`）
3. turns JSON → RTTM が必要なら:

```powershell
C:\py311\python.exe scripts\suite_reference_to_rttm.py `
  --reference D:\meetings\ja_team_2026.reference.json `
  --out benchmark_out\ja_team_2026.rttm
```

4. embedding（製品経路）:

```powershell
C:\py311\python.exe -m sherpa_embed_asr.der_eval `
  --wav D:\meetings\ja_team_2026.wav `
  --rttm benchmark_out\ja_team_2026.rttm `
  --root . --provider cpu --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_ja_user_meeting_embedding.json
```

5. バッチ品質比較（suite checkout がある場合）:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'
C:\py311\python.exe -m sherpa_embed_asr.der_eval --backend suite `
  --wav D:\meetings\ja_team_2026.wav `
  --rttm benchmark_out\ja_team_2026.rttm `
  --root . --regions `
  --json-out benchmark_out\der_ja_user_meeting_suite.json
```

一括（合成 + ローカル dialogue01）:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'
C:\py311\python.exe scripts\phase9_ja_meeting_der.py --root .
# ユーザー実会議を足す場合:
#   --user-wav ... --user-rttm ...  または --user-reference-json ...
```

## 計測結果（CPU・2026-10-31 laptop）

JSON: `benchmark_out/phase9_ja_meeting_der_summary.json` ほか（gitignore）。
WAV の suite 側はローカル CC BY-NC（同梱しない）。

| 対象 | 経路 | DER | hyp / ref spk | rtf_combined | ゲート |
|------|------|-----|---------------|--------------|--------|
| ja_meeting_synth | embedding | 0.833 | 2 / 3 | **0.342** | RTF / speakers / emb **pass** |
| dialogue01_180s（ローカル CC BY-NC） | embedding | **0.351** | **2 / 2** | **0.311** | DER / spk / RTF **pass** |
| dialogue01_180s | suite batch | **0.120** | **2 / 2** | **0.054** | DER / RTF **pass**（opt-in） |

### 解釈（ライブ embedding の妥当性）

- **実対話に近い参照**は suite `dialogue01`（JA 多話者）。Phase8 閾値のまま
  DER≈0.35・話者数一致・合算 RTF≈0.31 でゲート通過。ライブ既定として十分文書化できた。
- **suite バッチ**は同音声で DER≈0.12・diar RTF≈0.05。品質が要るときだけ opt-in。
- **合成ミーティング**は配線用。高 DER の主因はピッチ合成に対する VAD 欠落
  （miss が大きい）。話者クラスタ自体は 2 クラスタを安定検出。絶対 DER ゲートにはしない。
- 閾値再調整は**不要**（製品既定を維持）。

閾値（製品既定・**変更なし**）:
`similarity=0.35` / `sticky=0.20` / `gap=2.5s` / `soft_cap=12`

## 採用方針（再確認）

| 項目 | 判定 |
|------|------|
| ライブ / 製品 default | **embedding** |
| バッチ高品質 | suite 呼び出し **opt-in**（`der_eval --backend suite`） |
| OV | opt-in のまま。Phase 9 では default-on しない |
| 合成 DER | 配線・妥当性。絶対値ゲートにしない |

## 残課題

- ユーザー実会議 WAV+RTTM 到着後の本番 DER 再記録／必要なら閾値再調整
- suite バッチの製品 UI フラグ配線
- Phase5 硬化 / 配布締め
