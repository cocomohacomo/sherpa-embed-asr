# Phase 7 — Diarization 製品化

## ゴール

ベンチ／主要パスで **話者ラベル**（`spk_N`）が出ること。多話者 fixture + DER を **CPU** で記録できること。製品 ASR の provider 既定は引き続き **CPU**（OpenVINO は opt-in のまま。Phase 6 を覆さない）。

**合算 RTF（ASR decode + diarization）が 1.0 未満か**を計測し、満たせない場合はチューニング押し切りではなく別案を検討する。

## 成功条件

| # | 条件 | 状態の見方 |
|---|------|------------|
| 1 | `configs/asr_diarization.json`（ベンチ UI 既定 ON。`ASR_ENABLE_DIARIZATION=1` / `--diarization`。OFF は `--no-diarization`）で Zipformer ベンチに配線 | file 経路の `TranscriptSegment.speaker` が非空 |
| 2 | UI が「話者なし」ではなく `spk_0` 等を表示 | `final` イベントに `speaker` / `spk_id` |
| 3 | 多話者 fixture + 参照 RTTM が repo にある | `testdata/fixtures/multi_spk_synth_16k.{wav,rttm,reference.json}` |
| 4 | `der_eval` を CPU で実行し `benchmark_out/` に JSON を残せる | `python -m asr_sherpa_lfm.der_eval …` |
| 5 | embedding ONNX は **opt-in**（未取得でも fingerprint で動く） | `ASR_FETCH_EMBEDDING=1` で fetch |
| 6 | 既定は diarization **OFF**（`asr_default.json`）— mic_clip / CER ゲートを壊さない | 回帰テスト |
| 7 | MVP 配布は ASR-only のまま動作 | embedding 未同梱でも bench 起動可 |
| 8 | 合算 RTF を計測し、`< 1.0` 可否を報告 | `timing.rtf_combined` / `rtf_e2e_file` |

## スコープ外

- OpenVINO を製品 default-on にすること（Phase 6 打ち切り方針を維持）
- pyannote / suite community-1 の完全互換 DER チューニング
- ライブ UI 専用の独立トグルウィジェット（起動フラグ / 環境変数で十分）
- CC BY-NC の suite `samples/` を配布物へ同梱すること
- 話者名の実名推定・登録話者マッチング

## Suite DER 定義（比較の正）

リポ: [cocomohacomo/whisper-diarization-suite](https://github.com/cocomohacomo/whisper-diarization-suite)（private; GitHub MCP / ローカル checkout で確認）

| 項目 | 内容 | 参照 |
|------|------|------|
| 採点 | フレーム DER・**collar なし**・**同時発話込み** | [`diarization/metrics.py`](https://github.com/cocomohacomo/whisper-diarization-suite/blob/main/src/whisper_diarization_suite/diarization/metrics.py) |
| ステップ | `_STEP = 0.01` 秒 | 同上 |
| 対応 | hyp→ref 1:1、重なり最大の総当たり | `_best_mapping` |
| 式 | `(missed + false_alarm + confusion) / reference_seconds` | `DiarizationScore.der` |
| 領域分割 | all / single / overlap + overlap detection P/R/F1 | `score_regions` |
| CLI | `scripts/eval_diarization.py`（分離のみ既定） | [eval_diarization.py](https://github.com/cocomohacomo/whisper-diarization-suite/blob/main/scripts/eval_diarization.py) |
| ベンチ | `scripts/compare_diarization.py`（対話 4 本合算・`rtf_max`） | [compare_diarization.py](https://github.com/cocomohacomo/whisper-diarization-suite/blob/main/scripts/compare_diarization.py) |
| meta.note | `DER は collar なし・同時発話込み（scoring: diarization.metrics.score_regions）` | compare 出力 JSON |

### Suite 側のしきい値・ゲート（設計参照）

- community-1: `similarity_threshold` 既定 **0.2**（小さいほどまとまる）
- sherpa 経路: `clustering_threshold` 既定 **0.5**（大きいほどまとまる）
- 本製品 online クラスタ: `similarity_threshold` 既定 **0.55**（`configs/asr_diarization.json`）
- Suite 窓: 15 s は合算 RTF≈1.09 で追いつかず、**30 s 既定（RTF≈0.78）**（suite README）
- 製品目標: **合算 RTF < 1.0**（ASR CPU 既定のまま）。満たせなければ別案（下記）

本リポの `python/asr_sherpa_lfm/der.py` は suite `metrics.py` をミラーしている。`der_eval` の `normalize: suite_frame_der` と `suite_scoring_note` で比較可能。

## 配線（製品パス）

```text
configs/asr_diarization.json   enable_diarization=true + embedding パス
        │
        ▼
SimulateStreamingAsr           OnlineSpeakerClusterer（Phase 3）
        │  final に speaker / spk_id を付与
        │  metrics: rtf (ASR) + rtf_combined (ASR+diar)
        ▼
benchmark/zipformer_pipeline   TranscriptSegment.speaker ← final
        │
        ▼
EngineHost / suite UI          「spk_N」（話者なし解消）
```

### 有効化方法（いずれか）

1. `ASR_CONFIG=configs/asr_diarization.json`
2. `ASR_ENABLE_DIARIZATION=1`（`asr_diarization.json` を優先ロード；ランチャ既定）
3. `python benchmark/asr_bench.py …`（Suite UI 既定 ON。OFF は `--no-diarization`）
4. harness / der_eval で `--config configs/asr_diarization.json`

ライブラリ計測用の `asr_default.json` / `asr_low_mem.json` は `enable_diarization=false` のまま。

### Embedding 取得（opt-in・確実化）

```powershell
cd D:\DX\asr-sherpa-lfm
$env:ASR_FETCH_EMBEDDING = '1'
# 任意: $env:ASR_EMB_URL = 'https://…/other.onnx'
.\scripts\windows\fetch_models.ps1
# 確認
Get-Item .\models\3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx
```

Bash: `ASR_FETCH_EMBEDDING=1 ./scripts/fetch_models.sh`

未取得時は band-energy fingerprint でラベルは付く（品質は落ちる）。巨大 ONNX は gitignore（コミットしない）。詳細は [models/README.md](../models/README.md)。

## 多話者 fixture

| ファイル | 内容 |
|----------|------|
| `testdata/fixtures/multi_spk_synth_16k.wav` | 2 話者合成（ピッチ差 + 無音ギャップ） |
| `testdata/fixtures/multi_spk_synth_16k.rttm` | 参照 SPEAKER 行 |
| `testdata/fixtures/multi_spk_synth_16k.reference.json` | suite 互換 `turns[]` |
| `scripts/make_multispeaker_fixture.py` | 再生成（`--repeats` / `--gap-sec`） |
| `scripts/suite_reference_to_rttm.py` | ローカル suite `reference.json` → RTTM |

公開 JA 対話が無い場合の **配線用合成**。本番 DER は:

1. 自前会議 WAV + RTTM、または
2. ローカル suite checkout の `samples/multispk/`（IngCrowd・**CC BY-NC・再配布禁止**）

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-suite'
C:\py311\python.exe scripts\suite_reference_to_rttm.py `
  --reference "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --out benchmark_out\suite_dialogue01.rttm --max-end 180
# WAV もローカル参照のみ（repo にコピーしない）
C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --rttm benchmark_out\suite_dialogue01.rttm `
  --root . --provider cpu --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_suite_dialogue01_cpu.json
```

## DER / 合算 RTF（CPU）

```powershell
cd D:\DX\asr-sherpa-lfm
$env:ASR_FETCH_EMBEDDING = '1'
.\scripts\windows\fetch_models.ps1

C:\py311\python.exe -m pip install -e .\python
C:\py311\python.exe scripts\make_multispeaker_fixture.py --root . --repeats 1

C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav testdata\fixtures\multi_spk_synth_16k.wav `
  --rttm testdata\fixtures\multi_spk_synth_16k.rttm `
  --root . --provider cpu `
  --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_multi_spk_synth_cpu.json `
  --hyp-rttm-out benchmark_out\hyp_multi_spk_synth_cpu.rttm
```

JSON の見方:

| フィールド | 意味 |
|------------|------|
| `score.der` | suite 同式フレーム DER |
| `timing.rtf` | ASR decode のみ（発話秒ベース） |
| `timing.rtf_combined` | ASR + diarization wall / 発話秒 |
| `timing.rtf_e2e_file` | pipeline wall / ファイル長（無音含む） |
| `timing.passes_combined_rtf_lt_1` | 合算（発話）が 1.0 未満か |
| `suite_refs` | GitHub 上の suite DER パス |

`benchmark_out/` は gitignore。要約は本 ADR を更新する。

### 参考計測（CPU・2026-10-31 laptop）

合成は配線確認用（品質ゲートではない）。suite `dialogue01_180s` はローカル
CC BY-NC 参照のみ（結果 JSON は `benchmark_out/`、WAV は同梱しない）。

**合成 `multi_spk_synth_16k`（`--repeats 2`）**

| 項目 | 値 |
|------|-----|
| embedding_loaded | true |
| n_ref_turns / n_hyp_turns | 3 / 3 |
| ref/hyp speakers | 2 / 2 |
| DER (all) | 0.883 |
| rtf / rtf_combined / rtf_e2e_file | 0.213 / **0.447** / 0.221 |
| 合算 RTF < 1.0 | **pass** |

**suite `dialogue01_180s` + `reference.json`（先頭 180 s・ローカル）**

| 項目 | 値 |
|------|-----|
| embedding_loaded | true |
| n_ref_turns / n_hyp_turns | 81 / 57 |
| ref/hyp speakers | 2 / 17（過分割・similarity 要調整） |
| DER (all) | 0.593 |
| rtf / rtf_combined / rtf_e2e_file | 0.129 / **0.303** / 0.469 |
| 合算 RTF < 1.0 | **pass**（発話・e2e とも） |

合算 RTF 目標は本ホストでは達成。DER 品質（特に過分割）は残課題。

## RTF ≥ 1.0 のときの別案（押し切り禁止）

計測で合算 RTF が 1.0 以上、またはライブで追いつかない場合は、類似度チューニングだけに頼らず次を検討する（docs 提案・未実装でも可）:

1. **後段バッチ diarization** — ライブは ASR のみ、確定後にファイル全体を分離して話者を付け直す
2. **ライブは fingerprint のみ** — embedding ONNX をオフ（軽量）。品質は DER で別途バッチ評価
3. **間引き** — 短すぎる final / 連続同一話者は embedding をスキップし、gap 再利用
4. **窓の拡大** — suite と同様、15 s ではなく 25–30 s 目標で切る（遅延と RTF のトレードオフ）
5. **オフロード** — diarization スレッドを ASR と分離し、UI の RTF 判定は ASR-only を正とする

判断材料は常に `der_eval` JSON（`timing` + `score`）を残す。

## 配布・ライセンス

| 資産 | 方針 |
|------|------|
| Zipformer + Silero | MVP 必須（既存 fetch） |
| `3dspeaker_*.onnx` | **opt-in**（`ASR_FETCH_EMBEDDING=1`）。未取得時は fingerprint |
| 3D-Speaker embedding | Apache-2.0 系（`benchmark/licenses/3dspeaker.NOTICE.txt`） |
| suite samples/ | **同梱しない**（CC BY-NC） |

## 回帰

- diarization OFF 既定のまま `mic_clip_5s` / CER ゲートが通ること
- `benchmark/tests/test_zipformer_live_after_file.py` 等の既存ライブ回帰を壊さないこと
- `python/tests/test_der.py` が suite ミラー採点を守ること

## suite vs 自前（laptop 実測・dialogue01_180s）

詳細表は [PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md)。要約:

| 系 | DER | diar 寄与時間 | 備考 |
|----|-----|---------------|------|
| suite `ours`（community-1 ONNX・分離のみ） | **0.120** | **~13 s**（RTF≈0.07） | 製品窓 30 s 切片でも同程度 |
| suite `official` pyannote | 0.107 | ~355 s（RTF≈1.97） | 上限参照・製品外 |
| 本リポ Phase8 embedding E2E | 0.351 | 寄与 ~39 s / 合算 RTF≈0.38 | 合算 RTF&lt;1 は達成 |

**採用**: バッチは suite 呼び出し opt-in（`der_eval --backend suite`）。
ライブ既定は embedding。アルゴリズム移植・公式 pyannote 同梱は見送り。

## 残課題（意図的）

- ~~実会議 JA 多話者での DER チューニング（similarity / gap）~~ → **Phase 8**
  （[PHASE8_DER_QUALITY.md](PHASE8_DER_QUALITY.md)）
- ~~suite community-1 / official 行との laptop 実測更新~~ → Phase8 比較表に記録済み
- C# / native ABI 経路の話者イベント UI 磨き
- RTF≥1 別案の製品フラグ実装（suite バッチは `der_eval --backend suite` スパイク済み）
