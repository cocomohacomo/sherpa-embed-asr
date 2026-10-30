# Phase 7 — Diarization 製品化

## ゴール

ベンチ／主要パスで **話者ラベル**（`spk_N`）が出ること。多話者 fixture + DER を **CPU** で記録できること。製品 ASR の provider 既定は引き続き **CPU**（OpenVINO は opt-in のまま。Phase 6 を覆さない）。

## 成功条件

| # | 条件 | 状態の見方 |
|---|------|------------|
| 1 | `configs/asr_diarization.json`（または `ASR_ENABLE_DIARIZATION=1` / `--diarization`）で Zipformer ベンチに配線 | file 経路の `TranscriptSegment.speaker` が非空 |
| 2 | UI が「話者なし」ではなく `spk_0` 等を表示 | `final` イベントに `speaker` / `spk_id` |
| 3 | 多話者 fixture + 参照 RTTM が repo にある | `testdata/fixtures/multi_spk_synth_16k.{wav,rttm}` |
| 4 | `der_eval` を CPU で実行し `benchmark_out/` に JSON を残せる | `python -m asr_sherpa_lfm.der_eval …` |
| 5 | embedding ONNX は **opt-in**（未取得でも fingerprint で動く） | `ASR_FETCH_EMBEDDING=1` で fetch |
| 6 | 既定は diarization **OFF**（`asr_default.json`）— mic_clip / CER ゲートを壊さない | 回帰テスト |
| 7 | MVP 配布は ASR-only のまま動作 | embedding 未同梱でも bench 起動可 |

## スコープ外

- OpenVINO を製品 default-on にすること（Phase 6 打ち切り方針を維持）
- pyannote / suite community-1 の完全互換 DER チューニング
- ライブ UI 専用の独立トグルウィジェット（起動フラグ / 環境変数で十分）
- CC BY-NC の suite `samples/` を配布物へ同梱すること
- 話者名の実名推定・登録話者マッチング

## 配線（製品パス）

```text
configs/asr_diarization.json   enable_diarization=true + embedding パス
        │
        ▼
SimulateStreamingAsr           OnlineSpeakerClusterer（Phase 3）
        │  final に speaker / spk_id を付与
        ▼
benchmark/zipformer_pipeline   TranscriptSegment.speaker ← final
        │
        ▼
EngineHost / suite UI          「spk_N」（話者なし解消）
```

### 有効化方法（いずれか）

1. `ASR_CONFIG=configs/asr_diarization.json`
2. `ASR_ENABLE_DIARIZATION=1`（`asr_diarization.json` を優先ロード）
3. `python benchmark/asr_bench.py --diarization …`
4. harness / der_eval で `--config configs/asr_diarization.json`

既定の `asr_default.json` / `asr_low_mem.json` は `enable_diarization=false`。

### ライブ経路

`ZipformerRealtimePipeline._on_live_event` も `final.speaker` を転写する。マイク実機での DER 記録は必須ではない（ファイル経路を DER の正とする）。

## 多話者 fixture

| ファイル | 内容 |
|----------|------|
| `testdata/fixtures/multi_spk_synth_16k.wav` | 2 話者合成（同一ソースのピッチ差 + 無音ギャップ） |
| `testdata/fixtures/multi_spk_synth_16k.rttm` | 参照 SPEAKER 行 |
| `scripts/make_multispeaker_fixture.py` | 再生成手順 |

公開 JA 対話コーパスが手元に無い場合の **最小自作**。本番 DER チューニングには suite ローカル samples（CC BY-NC・**再配布禁止**）や自前会議録音を推奨。

## DER / vs-suite（CPU）

```powershell
cd D:\DX\asr-sherpa-lfm
# Embedding 任意（無くても fingerprint で評価可）
$env:ASR_FETCH_EMBEDDING = '1'
.\scripts\windows\fetch_models.ps1

C:\py311\python.exe -m pip install -e .\python
C:\py311\python.exe -m asr_sherpa_lfm.der_eval `
  --wav testdata/fixtures/multi_spk_synth_16k.wav `
  --rttm testdata/fixtures/multi_spk_synth_16k.rttm `
  --root . --provider cpu `
  --config configs/asr_diarization.json --regions `
  --json-out benchmark_out/der_multi_spk_synth_cpu.json `
  --hyp-rttm-out benchmark_out/hyp_multi_spk_synth_cpu.rttm
```

同一 WAV での vs-suite 行（suite checkout がある場合）:

```powershell
$env:WHISPER_DIARIZATION_SUITE_ROOT = 'D:\DX\whisper-diarization-suite'
.\scripts\windows\compare_vs_suite.ps1 `
  -Wav .\testdata\fixtures\multi_spk_synth_16k.wav `
  -Config configs\asr_diarization.json `
  -Provider cpu -SkipSuite:$false `
  -OutDir benchmark_out\target_pc_compare_diar_cpu
```

`benchmark_out/` は gitignore（ホスト固有）。結果はローカルに残し、要約は本 ADR / README の Known gaps を更新する。

### 参考（合成 fixture・CPU・2026-10-31 laptop）

`multi_spk_synth_16k` は配線確認用。VAD/ASR が短いピッチ変換区間を取りこぼすと hyp 話者数が 1 になり DER は高くなり得る（品質ゲートではない）。

| 項目 | 値 |
|------|-----|
| embedding_loaded | true（手元に ONNX がある場合） |
| n_ref_turns / n_hyp_turns | 3 / 1（上記 run） |
| DER (all) | ~0.87（合成・非ゲート） |

実会議 WAV + RTTM で再測定すること。

## 配布・ライセンス

| 資産 | 方針 |
|------|------|
| Zipformer + Silero | MVP 必須（既存 fetch） |
| `3dspeaker_*.onnx` | **opt-in**（`ASR_FETCH_EMBEDDING=1`）。未取得時は band-energy fingerprint |
| 3D-Speaker embedding | Apache-2.0 系（`benchmark/licenses/3dspeaker.NOTICE.txt`） |
| suite samples/ | **同梱しない**（CC BY-NC） |

## 回帰

- diarization OFF 既定のまま `mic_clip_5s` / CER ゲートが通ること
- `benchmark/tests/test_zipformer_live_after_file.py` 等の既存ライブ回帰を壊さないこと

## 残課題（意図的）

- 実会議 JA 多話者での DER チューニング（similarity / gap）
- suite community-1 との公式 DER 表の継続更新（laptop 実測）
- C# / native ABI 経路の話者イベント UI 磨き
