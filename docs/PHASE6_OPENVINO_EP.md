# Phase 6 — Zipformer OpenVINO EP 本番化

## ゴール

Zipformer（JA ReazonSpeech）が **ORT OpenVINO Execution Provider** で実走し、

- ログに `Fallback to cpu` が出ない
- encoder の **dynamic-rank**（`/encoder/Slice_output_0` 等）でコンパイル失敗しない
- mic / 短尺 file で **text + RTF** が取れる

成功時: 条件付き default-on、または明確な **opt-in** 手順 + 本 ADR。  
失敗時: **打ち切り条件**を本ドキュメントに残し、製品既定は CPU のまま。

## 成功条件

| # | 条件 |
|---|------|
| S1 | `SHERPA_ONNX_OPENVINO=1` + `switch_sherpa_ort -Mode OpenVino` 後、`OfflineRecognizer` が `openvino:configs/openvino-cpu.config` で初期化成功 |
| S2 | 同一ランで `Fallback to cpu` / dynamic-rank 例外なし |
| S3 | `mic_clip_5s`（必要なら静的 T へ pad）で非空 text、RTF 記録 |
| S4 | 混在禁止: 同一プロセスで pip OpenVINO 2026.x preload と NuGet OV EP を併用しない（`dll_guard` + 公式手順） |
| S5 | CPU 既定パスの CER/RTF を壊さない（最低 `mic_clip` / 小セット） |

## 打ち切り条件

次のいずれかで **製品 default-on を見送り**、CPU 既定 + OV opt-in を維持する。

| # | 条件 |
|---|------|
| C1 | 静的形状 encoder でも ORT OV EP の session 作成 / 推論が失敗する |
| C2 | 静的 T 固定が VAD 可変長セグメントと両立せず、本番 UX に耐えない（都度 30s pad 等が必須） |
| C3 | pip OpenVINO（診断）と NuGet OV EP の混在ダイアログをランチャーだけで排除できない |
| C4 | CPU 回帰（CER/RTF）がゲート外 |

## 既知の事実（着手時点）

- NuGet `Intel.ML.OnnxRuntime.OpenVino` 1.24.1 + OV リンク sherpa pyd で **EP 選択自体は成功**（`ready.json`: `verified_ov_ep_selected`）
- 動的形状のままの encoder は OV 部分グラフで `/encoder/Slice_output_0` が dynamic rank → CPU プラグインが拒否
- `ov.convert_model(..., input=[("x",[1,3000,80]),("x_lens",[1])])` は **CPU/GPU COMPILE_OK**（先行スパイク、pip OpenVINO Core・別プロセス）
- `pipeline` が `provider.split(":",1)[0]` すると `openvino:config` の設定ファイルが落ちる → **修正済み**（`resolve_provider_string`）

## 公式手順（opt-in・実験用）

```powershell
cd D:\DX\sherpa-embed-asr

# 1) 一度だけ: sherpa を OV ORT にリンク
.\scripts\windows\build_sherpa_openvino.ps1

# 2) site-packages に OV リンク pyd +（可能なら）DLL を注入
#    非 ASCII プロファイルでは DLL は ASCII の third_party からピン留め
C:\py311\python.exe scripts\windows\switch_sherpa_ort.py OpenVino

# 3) 静的 encoder（任意・ORT EP では現状 C1）
C:\py311\python.exe scripts\windows\make_zipformer_encoder_static.py --simplify

# 4) プロセス開始前（pip openvino を import しない）
$env:SHERPA_ONNX_OPENVINO = '1'
$env:SHERPA_EMBED_ASR_ROOT = 'D:\DX\sherpa-embed-asr'
call .\third_party\sherpa_openvino\env.bat

# 5) スパイク（2026-10-31 時点では INIT_FAIL = C1）
C:\py311\python.exe scripts\windows\spike_zipformer_openvino_static.py

# 6) 終了後は必ず CPU に戻す
C:\py311\python.exe scripts\windows\switch_sherpa_ort.py Cpu
Remove-Item Env:SHERPA_ONNX_OPENVINO -ErrorAction SilentlyContinue
```

DLL 隔離 / 混在禁止: [SHERPA_OPENVINO.md](SHERPA_OPENVINO.md)、[WINDOWS.md](WINDOWS.md)。  
Probe: `C:\py311\python.exe scripts\windows\_probe_loaded_dlls.py`

## ADR — 既定ランタイム

| 日付 | 決定 | 理由 |
|------|------|------|
| 2026-10-30 | **CPU 既定**、OV は opt-in | pip OpenVINO 2026.x と NuGet OV EP 2025.4 の混在でエントリポイント欠落ダイアログ |
| 2026-10-31 | **Phase 6 打ち切り（C1 + C2）**。製品 default は CPU 維持。OV は opt-in 実験のみ | 下記結果 |

### 結果（2026-10-31 スパイク）

| 項目 | 値 |
|------|-----|
| 静的 ONNX | `encoder-epoch-99-avg-1.int8.staticT3000.onnx`（入力固定 + 任意 onnxsim） |
| EP 選択（ASCII NuGet pin） | **成功**（非 ASCII `site-packages` 直置きだと Unicode mapping で EP ロード失敗 → `dll_guard` が `third_party/.../lib` を優先） |
| `Fallback to cpu` | EP ロード成功時は出ない（ASCII pin 後） |
| OfflineRecognizer INIT | **FAIL** — OV 部分グラフ境界で `/encoder/Concat_1_output_0` が dynamic rank（onnxsim 後も `value_info` が空） |
| `ov.convert_model` COMPILE_OK | 別プロセス・pip OpenVINO Core では再現済み（IR。sherpa OfflineRecognizer は ONNX 前提のため未配線） |
| 本番 UX | 静的 T=3000 は ≈30s pad が必要 → **C2** |
| CPU 回帰 `mic_clip_5s` | **OK** — transcript `えうん今月`, RTF ≈ 0.17, `fell_back_to_cpu=false` |
| 製品 default | **CPU 維持 + OV opt-in** |
| 打ち切り | **C1**（ORT OV EP session 失敗）+ **C2**（固定 T / pad） |

### 追試（2026-10-31）— Online / streaming Zipformer × OV

Gemini 提案「チャンク固定の Online なら OV が通る」を短時間スパイク。
**Phase 6 本体は Offline のみ**で、Online は未検討だった。

| 項目 | 値 |
|------|-----|
| モデル | `sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23`（公式最小・中国語） |
| encoder 入力 | `x: [N, 39, 80]`（**T=39 固定チャンク**）+ cache 状態 |
| `OnlineRecognizer` + `openvino:configs/openvino-cpu.config` | **INIT_OK**（≈19 s、初回コンパイル込み） |
| 短尺 decode | TEXT 非空、RTF ≈ 0.31（同モデル `provider=cpu` は INIT≈4 s / RTF≈0.09） |
| 対照 Offline staticT3000 | 同一環境で従来どおり **INIT_FAIL** — `/encoder/Concat_1_output_0` dynamic rank（OV EP 実ロードの確認） |
| `Fallback to cpu` | Online 成功ランでは未検出 |
| スパイク | `scripts/windows/spike_online_zipformer_openvino.py` |
| モデル置き場 | `models/_spike_online/`（gitignore 済み） |

**含意:** ORT OV EP 自体は Online Zipformer 経路で動く。製品の JA Offline + VAD
simulate-streaming 既定を Online に切り替える話とは別（言語モデル・API・UX 変更）。
製品 default は引き続き **CPU + OV opt-in**。

### 残課題（打ち切り後）

1. ORT OV EP 向けに Zipformer encoder を **境界 rank 固定の ONNX** へ再エクスポート（または IR を sherpa に載せるフォーク）
2. VAD 可変長と両立する pad / チャンク戦略（固定 T をやめる）
3. 非 ASCII プロファイルでは OV ネイティブを **常に ASCII `third_party` からピン**（site-packages へ DLL コピーしない運用を正式化）
4. （任意）公式に **JA Online Zipformer は現状なし**（JA は Offline + VAD simulate-streaming）。
   製品 Online 移行はモデル有無から別 ADR。OV 高速化だけなら Offline encoder の rank 固定の方が本流

## Phase 6 で入ったもの（インフラは完了）

- `docs/PHASE6_OPENVINO_EP.md`（本ファイル）
- `resolve_provider_string` / `provider_base` — `openvino:config` 切り捨て修正
- `dll_guard` — OV opt-in 時は ASCII NuGet ORT を優先ピン
- `switch_sherpa_ort.py`（+ PS1 ラッパ）— 非 ASCII パスでも切替可能
- `make_zipformer_encoder_static.py` / `spike_zipformer_openvino_static.py`
- `configs/asr_openvino_static.json`
- 既定を CPU に揃えた docs / `asr_default.json` / `asr_low_mem.json`
- （追試）`spike_online_zipformer_openvino.py` — Online×OV INIT 成功ログは上記「追試」節

## 関連ファイル

- `python/sherpa_embed_asr/pipeline/`（旧 `pipeline.py`）
- `python/sherpa_embed_asr/dll_guard.py` / `sherpa_openvino.py`
- `scripts/windows/switch_sherpa_ort.py`
- `scripts/windows/make_zipformer_encoder_static.py`
- `scripts/windows/spike_zipformer_openvino_static.py`
- `scripts/windows/spike_online_zipformer_openvino.py`
- `configs/asr_openvino_static.json`
