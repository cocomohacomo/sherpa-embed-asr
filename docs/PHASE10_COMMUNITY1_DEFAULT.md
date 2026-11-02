# Phase 10 — community-1 移植検証（製品既定は embedding 維持）

## 結論（2026-10-31）

| 項目 | 判定 |
|------|------|
| 移植形態 B（推論コード同梱 + モデル fetch） | **実施済み**（`sherpa_embed_asr.community1`） |
| バッチ DER / diar RTF ゲート | **合格**（dialogue01 DER≈0.11・RTF≈0.06） |
| 製品ライブ / E2E 既定化 | **見送り** |
| **製品 diar 既定** | **embedding（Phase 8）維持** |
| community1 | **opt-in**（config / `--backend community1` / `ASR_DIARIZATION_BACKEND`） |

**理由:** community1 の **diar turns 採点**（Shell 667455）は dialogue01
**DER≈0.110・合算 RTF≈0.25** と良いが、これは suite 同様の **diar ターン**
であり、製品トランスクリプトの **ASR/VAD 区間への話者割当** とは別物。
ASR 割当で採点すると community1 online は **DER≈0.35**（667454）〜
**≈0.62**（旧計測）で、embedding Phase8 **≈0.35** を明確に上回らない。
混同して製品既定を変えない。

## 採点の区別（混同禁止）

| 採点 | 何を採るか | dialogue01 DER | 製品ゲート? |
|------|------------|----------------|-------------|
| **asr**（既定） | ASR/VAD 区間へ `label_span` | embedding≈0.35 / c1≈0.35–0.62 | **Yes** |
| **diar_turns** | `Community1OnlineLabeler.turns` | ≈0.110（batch 同等） | **No**（診断用） |
| **batch** | `--backend community1` 全体 diar | ≈0.110 | バッチ品質のみ |

再現（診断・667455 相当）:

```powershell
# 製品ゲートではない。diar turns のみ。
C:\py311\python.exe -m sherpa_embed_asr.der_eval --backend online `
  --hyp-source diar_turns `
  --config configs\asr_diarization.json `
  # … + backend=community1 に一時変更、または ASR_DIARIZATION_BACKEND=community1
```

製品 E2E（既定 `--hyp-source asr`）:

```powershell
C:\py311\python.exe -m sherpa_embed_asr.der_eval --backend embedding `
  --wav ... --reference-json ... --root . --provider cpu `
  --config configs\asr_diarization.json --regions
```

## 検証サマリ（CPU）

| 経路 | DER | hyp | RTF | 備考 |
|------|-----|-----|-----|------|
| vendored community1 **batch** | **0.110** | 2 | diar **0.056–0.063** | Suite 不要 |
| community1 online **diar_turns**（667455） | **0.110** | 2 | 合算 **0.253** | 診断のみ |
| community1 online **asr**（667454） | **≈0.349** | 2 | 合算 ≈0.21 | 製品相当 |
| embedding Phase8 **E2E asr** | **≈0.351** | 2 | 合算 ≈0.37 | **製品既定** |
| community1 E2E asr（旧） | **≈0.622** | 2 | 合算 ≈0.23 | 既定化不可 |

合成 fixture は配線用。CC BY-NC suite samples は非同梱。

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

AsrHarnessConfig / SimulateStreamingAsr
  OnlineSpeakerClusterer                     # 既定
  Community1OnlineLabeler                    # backend=community1 のときのみ
  ASR_DIARIZATION_BACKEND=community1         # resolve() 時の env opt-in

der_eval --backend embedding     # 既定（製品 E2E, hyp-source=asr）
         --backend community1    # バッチ diar-only（opt-in）
         --backend online        # 設定どおりの E2E
         --hyp-source diar_turns # 診断（製品ゲートではない）
         --backend suite         # 外部 suite checkout
```

## opt-in 利用

```powershell
cd D:\DX\sherpa-embed-asr
$env:ASR_FETCH_COMMUNITY1 = '1'
.\scripts\windows\fetch_models.ps1
pip install -e ".\python[diarization]"

# バッチ品質（Suite 不要）
C:\py311\python.exe -m sherpa_embed_asr.der_eval --backend community1 `
  --wav "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\dialogue01_180s.wav" `
  --reference-json "$env:WHISPER_DIARIZATION_SUITE_ROOT\samples\multispk\reference.json" `
  --root . --regions --json-out benchmark_out\der_dialogue01_community1.json

# ライブ経路を community1 にする（製品既定は変更しない）
# configs の diarization.backend、または:
$env:ASR_DIARIZATION_BACKEND = 'community1'
```

ライセンス: [benchmark/licenses/community1.NOTICE.txt](../benchmark/licenses/community1.NOTICE.txt)
（CC BY 4.0）。ONNX は gitignore。

## 残課題

- ASR 区間割当で batch 級 DER を出せる設計ができれば既定化を再検討
- ユーザー実会議 WAV+RTTM での再計測
- 配布物への community-1 ONNX 同梱は任意（opt-in）
