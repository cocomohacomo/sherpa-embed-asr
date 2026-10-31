# Phase 10 — community-1 移植検証（製品既定は embedding 維持）

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 移植形態 B（推論コード同梱 + モデル fetch） | **実施済み**（`asr_sherpa_lfm.community1`） |
| バッチ DER / diar RTF ゲート | **合格**（dialogue01 DER≈0.11・RTF≈0.06） |
| 製品ライブ / E2E 既定化 | **見送り** |
| **製品 diar 既定** | **embedding（Phase 8）維持** |
| community1 | **opt-in**（`backend=community1` / `--backend community1`） |

**理由:** vendored batch は suite 並みに良いが、simulate-streaming E2E
（ASR 区間へ多数決割当）では dialogue01 **DER≈0.622** となり、
embedding Phase8 **≈0.35** より悪い。合算 RTF はどちらも &lt;1 だが、
ライブ品質ゲートを満たさないため既定変更しない。

長時間の E2E 再計測は打ち切り。確定比較値は上記。

## 検証サマリ

| 経路 | DER | hyp | RTF | 備考 |
|------|-----|-----|-----|------|
| vendored community1 **batch** | **0.110** | 2 | diar **0.056–0.063** | Suite checkout 不要 |
| suite batch（参照・Phase8） | 0.120 | 2 | 0.074 | 外部 checkout |
| embedding Phase8 **E2E** | **0.351** | 2 | 合算 ≈0.37 | **製品既定** |
| community1 **E2E online** | **0.622** | 2 | 合算 ≈0.23 | 既定化不可 |

合成 fixture は配線用（絶対 DER は参考）。CC BY-NC suite samples は非同梱。

## 採用形態

| 案 | 判定 |
|----|------|
| A. ONNX を git に vendoring | 不可（巨大バイナリ） |
| B. 推論コード同梱 + モデル fetch | **コードは採用・既定化は見送り** |
| C. 移植せず embedding のみ | 製品既定としてはこれ |

## 製品配線（現行）

```text
configs/asr_diarization.json
  diarization.backend = "embedding"          # 製品既定
  similarity_threshold = 0.35                # Phase8
  community1_model_dir = models/diarization  # opt-in 用

SimulateStreamingAsr
  OnlineSpeakerClusterer                     # 既定
  Community1OnlineLabeler                    # backend=community1 のときのみ

der_eval --backend embedding     # 既定（製品 E2E）
         --backend community1    # バッチ diar-only（opt-in）
         --backend online        # 設定どおりの E2E（実験用）
         --backend suite         # 外部 suite checkout
```

## opt-in 利用

```powershell
cd D:\DX\asr-sherpa-lfm
$env:ASR_FETCH_COMMUNITY1 = '1'
.\scripts\windows\fetch_models.ps1
pip install -e ".\python[diarization]"

# バッチ品質（Suite 不要）
C:\py311\python.exe -m asr_sherpa_lfm.der_eval --backend community1 `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --regions --json-out benchmark_out\der_dialogue01_community1.json
```

ライセンス: [benchmark/licenses/community1.NOTICE.txt](../benchmark/licenses/community1.NOTICE.txt)
（CC BY 4.0）。ONNX は gitignore。

## 残課題

- ライブ経路で batch 級 DER を出せる割当（遅延ラベル / 切片設計）ができれば
  既定化を再検討
- ユーザー実会議 WAV+RTTM での再計測
- 配布物への community-1 ONNX 同梱は任意（opt-in）
