# sherpa-onnx + OpenVINO（Windows）

## 問題

- pip の `sherpa-onnx` は **CPU 専用** `onnxruntime.dll` を同梱（例: 1.28.x）
- `pip install onnxruntime-openvino` は **別ツリー**（例: 1.23/1.24）に EP を入れる
- DLL の差し替えは **ABI / バージョン不一致**で不可（本リポでも禁止）
- Windows は同名 DLL をプロセス全体で共有（**先勝ち**）。suite 既知:
  - 古い `MSVCP140.dll`（セキュリティ製品 / wx 同梱）が先だと ORT 初期化失敗
  - pip `onnxruntime` / `openvino` を先に import すると sherpa 同梱 ORT・NuGet OV と衝突
  - pip OpenVINO **2026.x** と NuGet OV EP（**2025.4**）混在 → エントリポイント欠落ダイアログ

そのためベンチに `provider=openvino` を渡しても  
`OpenVINOExecutionProvider is not available … Fallback to cpu!` になるか、
混在時は起動ダイアログで落ちる。

隔離: `sherpa_embed_asr.dll_guard.ensure_native_isolation` が
`sherpa_onnx/lib/onnxruntime.dll` をフルパス先読みする（`ベンチマーク起動.cmd` 経由）。

## 解決（推奨）

Intel の NuGet **`Intel.ML.OnnxRuntime.OpenVino`**（ORT + OV EP + OpenVINO ランタイム）を使い、
sherpa-onnx をその ORT にリンクして再ビルドする。

```powershell
cd D:\DX\sherpa-embed-asr
# 前提: VS 2022 C++ / CMake / git / Python 3.11
.\scripts\windows\build_sherpa_openvino.ps1
```

成功すると:

| 成果物 | 場所 |
|--------|------|
| ORT+OV ネイティブ | `third_party/onnxruntime-openvino-win-x64/lib` |
| sherpa ソース / build | `third_party/sherpa-onnx` |
| マーカー | `third_party/sherpa_openvino/ready.json` |
| 起動用 env | `third_party/sherpa_openvino/env.bat` |

**既定は CPU。** `ready.json` があってもランチャーは OV を自動有効化しない  
（pip OpenVINO 2026.x のプリロードと NuGet OV EP 2025.4 を混在させると  
`onnxruntime_providers_openvino.dll` で「エントリ ポイントが見つかりません」ダイアログになる）。

OV を使うときだけ:

```powershell
$env:SHERPA_ONNX_OPENVINO = '1'
# または: call .\third_party\sherpa_openvino\env.bat
# site-packages 切替: .\scripts\windows\switch_sherpa_ort.ps1 -Mode OpenVino
```

CPU に戻す:

```powershell
.\scripts\windows\switch_sherpa_ort.ps1 -Mode Cpu
# SHERPA_ONNX_OPENVINO は未設定のまま ベンチマーク起動.cmd
```

### 確認

```powershell
$env:SHERPA_ONNX_OPENVINO = '1'
python -m sherpa_embed_asr.harness .\testdata\fixtures\mic_clip_5s.wav `
  --root . --provider 'openvino:configs\openvino-cpu.config'
# metrics の fell_back_to_cpu が false、ログに Fallback to cpu が出ないこと

# GPU (UHD) 例
python -m sherpa_embed_asr.harness .\testdata\fixtures\mic_clip_5s.wav `
  --root . --provider 'openvino:configs\openvino-gpu.config'
```

Zipformer の OV コンパイルは encoder の dynamic rank が本質課題。
静的 T encoder + opt-in 手順は [PHASE6_OPENVINO_EP.md](PHASE6_OPENVINO_EP.md)。

## Python だけの OpenVINO EP

suite 隣接ツール / `host_info` 用:

```powershell
.\scripts\windows\setup_openvino_ort.ps1
```

これは **sherpa の Zipformer セッションには効かない**（別 DLL）。

## 参照

- Upstream: [sherpa-onnx OPENVINO.md](https://github.com/k2-fsa/sherpa-onnx/blob/master/OPENVINO.md)
- ORT EP: [OpenVINO Execution Provider](https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html)
