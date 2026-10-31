# Phase 10 — community-1 移植と製品既定化

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 移植形態 B（推論コード同梱 + モデル fetch） | **採用**（`asr_sherpa_lfm.community1`） |
| dialogue01 DER &lt; 0.25 | **合格**（batch / online **≈0.110**） |
| 合算 RTF &lt; 1 | **合格**（batch diar ≈0.06・online 合算 ≈0.25） |
| Suite checkout 不要 | **合格**（`models/diarization` + 本リポ） |
| **製品 diar 既定** | **community1**（`configs/asr_diarization.json`） |
| embedding | モデル欠落時フォールバック / `backend=embedding` |

## 検証サマリ（CPU laptop）

| 経路 | DER | hyp | RTF | 備考 |
|------|-----|-----|-----|------|
| vendored community1 **batch** | **0.110** | 2 | diar **0.056–0.063** | Suite 不要 |
| **online E2E**（diar turns 採点） | **0.110** | 2 | 合算 **0.253** | 製品パス |
| suite batch（参照・Phase8） | 0.120 | 2 | 0.074 | 外部 checkout |
| embedding Phase8 E2E | 0.351 | 2 | 合算 ≈0.37 | フォールバック |

採点は suite `eval_diarization` 同様 **diar ターン**（ASR-VAD 区間ではない）。
CC BY-NC suite samples は非同梱。

## 採用形態

| 案 | 判定 |
|----|------|
| A. ONNX を git に vendoring | 不可（巨大バイナリ） |
| **B. 推論コード同梱 + モデル fetch** | **採用・製品既定** |
| C. 移植不可 / embedding 維持 | 却下（基準クリア） |

## 配線

```text
configs/asr_diarization.json
  diarization.backend = "community1"
  similarity_threshold = 0.2
  community1_model_dir = models/diarization
        │
        ▼
SimulateStreamingAsr → Community1OnlineLabeler
  (models missing → OnlineSpeakerClusterer)
        │
        ▼
der_eval --backend community1   # batch diar-only（既定）
         --backend online       # E2E + diar turns
         --backend embedding    # Phase8 クラスタ
         --backend suite        # 外部 checkout（互換）
```

環境変数 `ASR_DIARIZATION_BACKEND=embedding` で強制フォールバック可。

## モデル取得（opt-in）

```powershell
cd D:\DX\asr-sherpa-lfm
$env:ASR_FETCH_COMMUNITY1 = '1'
.\scripts\windows\fetch_models.ps1
pip install -e ".\python[diarization]"
```

ライセンス: [benchmark/licenses/community1.NOTICE.txt](../benchmark/licenses/community1.NOTICE.txt)（CC BY 4.0）。

## 確認

```powershell
$env:PYTHONPATH = 'D:\DX\asr-sherpa-lfm\python'
C:\py311\python.exe -m unittest discover -s python\tests -p "test_*.py"

C:\py311\python.exe -m asr_sherpa_lfm.der_eval --backend community1 `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --regions --json-out benchmark_out\der_dialogue01_community1.json

C:\py311\python.exe -m asr_sherpa_lfm.der_eval --backend online `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --provider cpu --config configs\asr_diarization.json --regions `
  --json-out benchmark_out\der_dialogue01_community1_e2e.json
```

## 残リスク

- community-1 は窓内 **最大 3 話者**
- 初回は `ASR_FETCH_COMMUNITY1=1`（未取得時は embedding フォールバック）
- ライブ表示中は 10 s 窓が揃うまで embedding ラベルになりうる（finalize 後に diar 確定）
- オフライン配布では `models/diarization` を同梱すること
